"""What part of a model each checkpoint tensor belongs to, and how much of each part there is.

Public API, for the plugin and for tools that plan around it (the appliance's fact probe):

    part_of(name, config=None) -> Part
    parts_of(tensors, config=None) -> {Part: (bytes, params)}
    checkpoint_parts(snapshot_dir) -> {Part: (bytes, params)}

The `Part` values are the contract: new ones may be added, existing ones are never renamed or
redefined. The name patterns behind them are private and grow as publishers invent prefixes, so a
caller gets each new one with a plugin bump instead of keeping its own copy.

Parts, and where the plugin keeps them when serving:

- EXPERTS: routed experts only (`.experts.N.` per expert, or fused `.experts.gate_up_proj`);
  never a shared expert, which runs for every token. VRAM, or host memory under expert offload.
- DRAFTER: an MTP head or HY4 Flash's DFly speculator, its experts included. Loaded only when
  speculative decoding uses it.
- VISION: a vision tower and its projector. Not loaded with `language_model_only`.
- AUDIO: an audio tower and its projector, likewise.
- ENGRAM: n-gram embedding tables (Qwen4Exp PLE, HY4 Flash Engram). Host memory, never VRAM. The
  projections and norms around them are OTHER.
- EMBED: the token embedding. Host memory under the plugin (blockq or trellis).
- HEAD: `lm_head`. VRAM. A tied model stores none; its head is the embedding.
- OTHER: everything else. VRAM.

Precedence follows that order, so an MTP head's experts are DRAFTER, not EXPERTS.

`params` counts weights, not stored elements: an EXL3 linear counts in x out at its padded
dimensions (Qwen's 4304-wide vision MLP as 4352) and its auxiliary tensors (suh, svh, mcg, ...)
count nothing; a trellis-coded table counts rows x its row width: the embedding's from its signs,
an n-gram table's from config.json (its rows are narrower than the 256-wide rings that store them,
96 for HY4 Flash, so without a config it counts the ring width, 1.6-2.7x high). Other quantized
formats count stored elements, so counts are exact for unquantized and EXL3 checkpoints only.
Stored is what is counted: a checkpoint carrying a tensor the loader drops (turboderp's Qwen vision
towers keep the dense fused qkv beside the quantized q/k/v) counts it.

Imports neither torch nor vLLM.
"""

from __future__ import annotations

import enum
import math
import re

from . import format


class Part(str, enum.Enum):
    EXPERTS = "experts"
    DRAFTER = "drafter"
    VISION = "vision"
    AUDIO = "audio"
    ENGRAM = "engram"
    EMBED = "embed"
    HEAD = "head"
    OTHER = "other"


#: In precedence order. The prefixes are those seen in published checkpoints:
_RULES = (
    # `mtp.` (Qwen), `model.dfly_layers.` (HY4 Flash)
    (Part.DRAFTER, re.compile(r"^mtp(\.|$)|(^|\.)dfly_layers(\.|$)")),
    # `model.visual.` (Qwen, Inkling), `vit.` (HY4 Flash), `vision_tower.`, `vision_model.`, `vision_encoder.` and
    # the rest of vLLM's `vision*` prefixes, `vit_merger.`, `multi_modal_projector.` (LLaVA lineage),
    # `embed_vision.` (gemma-4); not CogVLM's `vision_expert_*`, decoder weights that run for image tokens
    (Part.VISION, re.compile(
        r"(^|\.)(visual|vit|vit_\w+|vision(?!_expert)\w*|embed_vision|multi_modal_projector|mm_projector)(\.|$)")),
    # `audio_tower.`, `audio_encoder.`, `audio_projector.` and vLLM's other `audio*` prefixes, `embed_audio.`
    # (gemma-4), `whisper_encoder.`, `speech_embeddings.`, `linear_proj_audio.`
    (Part.AUDIO, re.compile(
        r"(^|\.)(audio\w*|embed_audio|whisper_encoder|speech_embeddings|linear_proj_audio)(\.|$)")),
    # `ple.ple_embedding.` (Qwen4Exp, Qwen3.8-Flash-Next), `engram_layer.multi_head_embedding.` (HY4 Flash)
    (Part.ENGRAM, re.compile(r"\.(ple_embedding|multi_head_embedding)\.")),
    # per expert, or fused (`gate_up_proj`, `down_proj`; Inkling's `w1_weight`); `shared_expert(s).` has no dot
    # before `experts`
    (Part.EXPERTS, re.compile(r"\.experts\.(\d+(\.|$)|gate_up_proj|gate_proj|up_proj|down_proj|w\d)")),
    (Part.HEAD, re.compile(r"(^|\.)lm_head(\.|$)")),
    # `embed_tokens.`, and `model.embedding.` (Spark-X2.6)
    (Part.EMBED, re.compile(r"(^|\.)(embed_tokens|embedding)(\.|$)")),
)

#: EXL3 tensors that are part of a quantized module but not its weights
_EXL3_AUX = re.compile(r"\.(suh|svh|su|sv|mcg|mul1|signs)$")


def part_of(name: str, config: dict | None = None) -> Part:
    """The part a tensor belongs to, by name. `config` (config.json) is accepted so architecture can break a tie
    between families that name things alike; no current rule needs it."""
    for part, pattern in _RULES:
        if pattern.search(name):
            return part
    return Part.OTHER


def _table_width(row_words: int, groups: int | None) -> int:
    """Padded row width of a trellis-coded table: groups of 256, each packed as 1 + 16 K words. The group count
    comes from the table's `.signs` when it has one; otherwise the factoring with the fewest groups."""
    for g in [groups] if groups else range(1, row_words + 1):
        words, rest = divmod(row_words, g)
        if not rest and (words - 1) % 16 == 0 and 1 <= (words - 1) // 16 <= format.MAX_BITS:
            return g * 256
    return row_words


def _ngram_width(config: dict | None) -> int | None:
    """An n-gram table's row width (one head's slice of one n-gram order), from config.json."""
    c = (config or {}).get("text_config", config or {})
    try:
        if "engram_n_embed_per_ngram" in c:      # HY4 Flash: the width is per n-gram order
            return c["engram_n_embed_per_ngram"] // c["engram_n_head_per_ngram"]
        if "ple_embed_dim" in c:                 # Qwen4Exp: the width spans every order above unigrams
            return c["ple_embed_dim"] // (c["heads_per_ngram"] * (c["ngram_size"] - 1))
    except (KeyError, TypeError, ZeroDivisionError):
        pass
    return None


def _params(name: str, shape: list[int], tensors: dict, ngram_width: int | None = None) -> int:
    if _EXL3_AUX.search(name):
        return 0
    if name.endswith(".trellis"):
        if len(shape) == 3:
            i, o = format.dims_from_trellis_shape(shape)
            return i * o
        if ngram_width and part_of(name) is Part.ENGRAM:
            return shape[0] * ngram_width
        signs = tensors.get(name[: -len("trellis")] + "signs")
        return shape[0] * _table_width(shape[1], signs[0][0] if signs else None)
    return math.prod(shape)


def parts_of(tensors: dict, config: dict | None = None) -> dict[Part, tuple[int, int]]:
    """{Part: (stored bytes, params)} over a name -> (shape, dtype, bytes) mapping, as `tools._checkpoint`'s
    `local_tensors` and `remote_tensors` produce. Parts with no tensors are absent."""
    out: dict[Part, tuple[int, int]] = {}
    width = _ngram_width(config)
    for name, (shape, _dtype, nbytes) in tensors.items():
        part = part_of(name, config)
        b, p = out.get(part, (0, 0))
        out[part] = (b + nbytes, p + _params(name, shape, tensors, width))
    return out


def checkpoint_parts(snapshot_dir: str) -> dict[Part, tuple[int, int]]:
    """`parts_of` for a checkpoint on disk: its weights and n-gram tables, from the headers alone."""
    from .tools import _checkpoint

    return parts_of(_checkpoint.local_tensors(snapshot_dir), _checkpoint.load_config(snapshot_dir))
