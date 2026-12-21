"""`QuantizationConfig` for EXL3 checkpoints.

An EXL3 model is an ordinary HF repo: standard safetensors, standard
`config.json`, tensor keys matching the original model 1:1, and a
`quantization_config` block whose `quant_method` is `"exl3"`. vLLM's normal
config detection therefore finds us with no loader or config-parser patching --
this is the part of the GGUF plugin that EXL3 simply does not need.

Models quantized since ~v0.0.2 additionally ship `quantization_config.json`,
which carries a per-module `tensor_storage` map (shapes, dtypes, bit width,
codebook). It is not part of the HF config, so vLLM does not read it; we fetch
it ourselves in `maybe_update_config`.

**`tensor_storage` is metadata, not the checkpoint, and the two can disagree.**
`turboderp/Muse-Glimmer-30B-exl3` quantizes its 50-layer vision tower, adapter
and projection -- 303 modules -- and lists none of them, recording only the 416
language-model modules and `lm_head`. So what actually decides whether a module
is quantized is `model.safetensors.index.json`, which names every tensor that
exists; the storage map is consulted for the things only it knows (codebook,
bit widths) and as a fallback for single-file repos that have no index.

Checkpoints with neither fall back to assuming every linear is quantized --
which is what exllamav3's converter did before it recorded anything.
"""

from __future__ import annotations

import json
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any

import torch
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)


from .. import cpu_offload, env, format
from ..format import EXL3FormatError
from ..log import init_logger

logger = init_logger(__name__)

#: A checkpoint small enough to ship as one file has no
#: `model.safetensors.index.json`, so this file's header is the only place its
#: tensor names are written down.
_SINGLE_FILE = "model.safetensors"

#: Safetensors puts its header length in the first 8 bytes. A real header is a
#: few hundred KiB at most; the bound stops a corrupt or truncated file from
#: turning a garbage length into an allocation.
_MAX_HEADER_BYTES = 64 * 1024 * 1024

#: Extra per-tensor codebook selector shipped by each codebook variant. The
#: kernels only read whether the tensor is present, not its value -- the
#: multiplier constants are compiled in (`ext.reconstruct(..., bool mcg, bool
#: mul1)`).
_CODEBOOK_TENSORS = {
    "mul1": "mul1",
    "mcg": "mcg",
    "3inst": None,
}


def _refuse_microbatching() -> None:
    """Microbatch overlap (``--enable-dbo``, ``ubatch_size > 1``) runs two batches' model
    compute on separate streams; exllamav3's spin-waiting kernels deadlock when they overlap
    (`ops._one_stream`, docs/moe.md "Overlapped kernels deadlock"). Refused at load, by name,
    rather than left to the runtime check."""
    from vllm.config import get_current_vllm_config

    try:
        parallel = get_current_vllm_config().parallel_config
    except Exception:
        return
    if getattr(parallel, "use_ubatching", False):
        raise ValueError(
            "EXL3 checkpoints cannot be served with microbatch overlap (--enable-dbo or "
            "--ubatch-size > 1): exllamav3's kernels deadlock when two run at once. Serve "
            "without it.")


class EXL3Config(QuantizationConfig):
    """Config class for EXL3."""

    def __init__(
        self,
        bits: float | None = None,
        head_bits: int | None = None,
        codebook: str | None = None,
        version: str | None = None,
        out_scales: str | None = None,
    ) -> None:
        super().__init__()
        self.bits = bits
        self.head_bits = head_bits
        self.codebook = codebook or "3inst"
        self.version = version
        self.out_scales = out_scales
        # Populated by maybe_update_config when quantization_config.json exists.
        self.tensor_storage: dict[str, Any] | None = None
        # Module keys carrying a block-quantized embedding, from the safetensors
        # index when there is one.
        self._blockq_modules: set[str] = set()
        self._trellis_embed_modules: set[str] = set()
        # The body's layer count, which some MTP drafters add to their checkpoint layer indices
        self._mtp_layer_offset = 0
        self._dense_embed_present: bool = False
        # The tensor names are known and none is an embedding: a speculative drafter that borrows the target's
        self._no_embedding: bool = False
        self._warned_dense_embed: bool = False
        # Modules the *checkpoint* quantizes, from the safetensors index. Takes
        # precedence over tensor_storage, which can omit some (see
        # _load_index_modules). None means "no index was readable".
        self.quantized_modules: set[str] | None = None
        self._ancestors: set[str] | None = None
        # Also from maybe_update_config, which is the only hook that sees
        # hf_config. None means "not yet known".
        self.tie_word_embeddings: bool | None = None
        # Which checkpoint is being served. `revision` is what the metadata
        # lookups below ask the Hub for and is whatever the user gave -- usually
        # an EXL3 bit-rate branch. `commit_hash` is what that actually resolved
        # to, and it is the one the on-load encode cache keys on: a branch gets
        # re-pushed, so `X-exl3@3.00bpw` does not name a particular embedding
        # matrix and a cache entry under it would outlive the tensor it holds.
        self.model_name: str | None = None
        self.revision: str | None = None
        self.commit_hash: str | None = None
        # Phase 0's dequantize-at-load path, kept as a correctness oracle: it
        # is a transcription of exllamav3's own dequantization, so serving the
        # same prompts both ways isolates a kernel bug from a plumbing bug.
        # Costs the entire memory saving, so it is opt-in.
        self.dequantize = env.flag("DEQUANTIZE")
        if self.dequantize:
            self._disable_stale_compile_cache()
        # Escape hatch for the quantized-embedding path; see
        # `embedding_is_quantized`.
        self._dense_embed = env.flag("DENSE_EMBED")
        self._blockq_on_load = env.get("BLOCKQ_ON_LOAD", "1") != "0"
        self._hidden_size: int | None = None
        # Where the token embedding lives in vLLM's module tree. Multimodal
        # wrappers nest it (`model.language_model.embed_tokens`), so this is
        # resolved from the model's own weights mapper in `apply_vllm_mapper`
        # rather than assumed; this is the flat-text-model default.
        self.embed_prefix = "model.embed_tokens"

        if self.codebook not in _CODEBOOK_TENSORS:
            raise EXL3FormatError(
                f"unknown EXL3 codebook {self.codebook!r}; this plugin knows "
                f"{sorted(_CODEBOOK_TENSORS)}"
            )

    def __repr__(self) -> str:
        return (
            f"EXL3Config(bits={self.bits}, head_bits={self.head_bits}, "
            f"codebook={self.codebook!r}, version={self.version!r})"
        )

    @staticmethod
    def _disable_stale_compile_cache() -> None:
        """Stop vLLM reusing a compiled graph traced from the *other* path.

        vLLM's compile-cache key is built from its own config objects and its
        own version. It cannot see out-of-tree plugin code, so switching
        `EXL3_DEQUANTIZE` -- which changes what `apply()` traces to, one
        `F.linear` versus one `exl3_mm` per shard -- reuses the previously
        compiled artifact and dies with a bare `KeyError` on a parameter name
        deep inside an AOT-compiled graph.

        The same hazard applies to *any* edit to this plugin that changes the
        traced structure, so `VLLM_DISABLE_COMPILE_CACHE=1` is worth setting
        while developing on it. Here we only force it for the debug flag, where
        the mismatch is guaranteed rather than merely possible.
        """
        import os as _os

        if _os.environ.get("VLLM_DISABLE_COMPILE_CACHE"):
            return
        _os.environ["VLLM_DISABLE_COMPILE_CACHE"] = "1"
        logger.warning(
            "EXL3_DEQUANTIZE is set, so VLLM_DISABLE_COMPILE_CACHE=1 has "
            "been forced: vLLM's compile cache does not key on plugin code, "
            "and would otherwise reuse a graph traced from the fused path."
        )

    def get_name(self) -> QuantizationMethods:
        return "exl3"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        # exllamav3's kernels are fp16 (exl3_gemm hard-checks A for kHalf), but
        # the model around them does not have to be: `exl3_mm` casts at the
        # kernel boundary, so the residual stream keeps vLLM's chosen dtype.
        #
        # bfloat16 is not a convenience here. The Gemma family is numerically
        # unstable end-to-end in fp16 -- vLLM refuses fp16 for gemma2/gemma3
        # outright, and exllamav3 carries fp32 residuals through gemma4 for the
        # same reason. Running those models at all requires a wider residual.
        return [torch.half, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        # exllamav3 supports down to sm_75, partially tested.
        # ROCm exists, untested.
        return 75

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        # config.json always carries quantization_config, so vLLM never needs a
        # fallback file. quantization_config.json is fetched separately in
        # maybe_update_config because it is supplementary, not authoritative.
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> EXL3Config:
        return cls(
            bits=config.get("bits"),
            head_bits=config.get("head_bits"),
            codebook=config.get("codebook"),
            version=config.get("version"),
            out_scales=config.get("out_scales"),
        )

    def stored_tensor_names(self) -> tuple[str, ...]:
        """Tensor suffixes every EXL3 linear in this checkpoint carries.

        Registering a parameter vLLM will never find in the checkpoint is fatal
        (`default_loader` rejects any unloaded parameter), so this list has to be
        exactly right -- hence keying it off the codebook rather than
        registering the optional tensors speculatively.
        """
        names = ["trellis", "suh", "svh"]
        codebook_tensor = _CODEBOOK_TENSORS[self.codebook]
        if codebook_tensor is not None:
            names.append(codebook_tensor)
        return tuple(names)

    def maybe_update_config(
        self,
        model_name: str,
        hf_config: Any = None,
        revision: str | None = None,
    ) -> None:
        # transformers records the commit it actually resolved the config from,
        # which is the only stable name for what is being served.
        commit_hash = (
            getattr(hf_config, "_commit_hash", None) if hf_config is not None else None
        )
        if revision is None:
            # vLLM does not always pass `revision` here (there is a TODO about
            # it on the base class), and defaulting to "main" is actively wrong:
            # EXL3 repos publish one branch per bit rate, and `main` frequently
            # has no quantization_config.json at all.
            revision = commit_hash
        self.model_name = model_name
        self.revision = revision
        self.commit_hash = commit_hash
        self._load_tensor_storage(model_name, revision)
        if hf_config is not None:
            self.tie_word_embeddings = bool(
                getattr(hf_config, "tie_word_embeddings", False)
            )
            # Needed before any layer exists, to answer whether an on-load
            # encode is even possible for this model -- BLOCKQ_BLOCK has to
            # divide the hidden size, and falling back has to happen at method
            # selection rather than at load.
            text = getattr(hf_config, "text_config", None) or hf_config
            self._hidden_size = getattr(text, "hidden_size", None)
            self._mtp_layer_offset = getattr(text, "num_hidden_layers", None) or 0
            # Read in the process that builds the model, through the pickled config: engram.py patches vLLM's
            # Qwen4Exp only for that architecture (its import costs ~2 s, too much for every model)
            self._architectures = list(getattr(hf_config, "architectures", None) or [])
            # Keyed on the PLE layers, not the architecture name: the released Qwen4 MoE is `Qwen4Moe*` on vLLM's
            # Qwen4Exp classes, and a missed match falls back to a dense table (~38 GiB) that took a 40 GiB host down
            self._uses_ple = bool(getattr(text, "ple_layer_ids", None))
            if self._uses_ple:
                # The n-gram table (18-30 GiB) is fetched here, in the frontend, before the engine's startup
                # watchdog runs; the engine then finds it in the cache
                from .. import engram

                logger.info("EXL3 n-gram table: %s", engram.ngram_source(model_name, revision))
            self._stamp_compile_factors(hf_config)

    def _stamp_compile_factors(self, hf_config: Any) -> None:
        """Put the flags that change the embedding's parameters in vLLM's key.

        `EXL3_BLOCKQ_ON_LOAD` and `EXL3_DENSE_EMBED` each decide whether the
        embedding owns a dense `weight` or `bq_q`/`bq_s`/`bq_r` (and
        `EXL3_EMBED_HOST` whether its table is padded), and an AOT
        graph traced against one set is called with the other on the next
        start: `KeyError: 'weight'`, from inside torch's AOT wrapper. vLLM's
        cache key cannot see either flag -- it hashes `VLLM_*` variables and
        its own configs, and defers quantization to `model_config.quantization`,
        which is just `"exl3"`.

        It does hash `hf_config`, through `to_json_string()`, and this hook is
        handed that same object before any key is computed. An attribute set
        here reaches the key in every worker, because the config is pickled to
        them with it attached. The raw flags go in rather than the resolved
        method: resolving it logs, and a flag that turns out to be a no-op for
        this model costs one recompile, not a wrong graph.

        `EXL3_DEQUANTIZE` disables the cache outright instead, which is fine for
        a debug oracle and not for these two, which are serving switches. See
        `_disable_stale_compile_cache` for the hazard in general.
        """
        hf_config.exl3_compile_factors = {
            "blockq_on_load": self._blockq_on_load,
            "dense_embed": self._dense_embed,
            # A hosted table's rows are padded (`cpu_offload.HOST_ROW_ALIGN`), so a graph traced
            # against the VRAM table fails its input check on the host one: `expected size ...
            # stride 416==390` (MiniCPM5-1B's trellis rows; godel, 2026-11-15)
            "embed_host": cpu_offload.HOST_ROW_ALIGN if cpu_offload.embed_on_host() else 0,
        }

    def _skip_hub_lookup(self, model_name: str, revision: str | None) -> bool:
        """Whether a metadata lookup would have to invent a revision to proceed.

        Substituting `"main"` for an unknown revision is not a harmless default
        here. EXL3 repos publish one branch per bit rate and `main` usually
        carries no weights, so the request 404s -- but the commit was resolved
        before the file was missed, and huggingface_hub records that resolution
        as `refs/main` pointing at a snapshot it never fetched. A dangling ref
        makes `scan_cache_dir` discard the **entire repo**, so `hf cache ls`,
        `hf cache delete` and anything else built on it go blind to every
        revision in it, including complete ones. The checkpoint looks lost and
        is not; `tools/hfcache doctor --fix-refs` clears it.

        Seen twice from different directions: vLLM's chat-template lookup
        falling back to `"main"` (fixed upstream in v0.28.0), and a plain
        `hf download <repo> <branch>` with the `--revision` flag omitted, where
        the branch name is read as a filename and resolved against `main`.
        Both leave the identical artifact, which is what makes it a property of
        requesting `main` rather than of either caller.

        A local directory is exempt: there is no revision to invent and no Hub
        request to make, so the read proceeds normally.
        """
        if os.path.isdir(model_name):
            return False
        return revision is None

    def _load_index_modules(self, model_name: str, revision: str | None) -> None:
        """Modules that actually carry a trellis, from the safetensors index.

        `tensor_storage` is *metadata about* the checkpoint and can disagree
        with it. `turboderp/Muse-Glimmer-30B-exl3` is the case that forced this:
        it quantizes the whole 50-layer vision tower, its adapter and its
        projection -- 303 modules -- and lists none of them, recording only the
        416 language-model modules and `lm_head`. Believing the metadata there
        means handing 303 quantized modules to `UnquantizedLinearMethod`, which
        allocates a dense `weight` the checkpoint does not contain.

        The index is ground truth: it names every tensor that exists. Where the
        two disagree, this wins.
        """
        from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

        if self._skip_hub_lookup(model_name, revision):
            logger.debug(
                "No revision for %s; skipping the safetensors index lookup "
                "rather than querying main. tensor_storage is the fallback.",
                model_name,
            )
            return
        try:
            index = get_hf_file_to_dict(
                "model.safetensors.index.json", model_name, revision
            )
        except Exception:
            index = None
        weight_map = (index or {}).get("weight_map")
        if not weight_map:
            # Single-file checkpoints have no index, so read the one header
            # instead -- it names every tensor exactly as the index would.
            # Without this, a checkpoint that also ships no
            # `quantization_config.json` and no `head_bits` has *no* signal at
            # all and its quantized `lm_head` is invisible.
            names = self._single_file_tensor_names(model_name, revision)
            quantized = format.quantized_module_keys(names)
            blockq = format.blockq_module_keys(names)
            self._trellis_embed_modules = format.trellis_embedding_keys(names)
            if not quantized and not blockq:
                # No header, or a header with no EXL3 storage in it. Neither is
                # licence to declare the checkpoint dense: `tensor_storage` may
                # still describe it, and an *empty* answer here would override
                # it rather than defer to it. The header can only add knowledge.
                return
            self.quantized_modules = quantized
            self._blockq_modules = blockq
            self._no_embedding = not any(".embed_tokens." in f".{n}" for n in names)
            return
        self._no_embedding = not any(".embed_tokens." in f".{n}" for n in weight_map)
        self._trellis_embed_modules = format.trellis_embedding_keys(weight_map)
        self.quantized_modules = format.quantized_module_keys(weight_map)
        self._blockq_modules = format.blockq_module_keys(weight_map)

    @staticmethod
    def _single_file_tensor_names(model_name: str, revision: str | None) -> set[str]:
        """Tensor names from a single-file checkpoint's safetensors header.

        Same question the index answers, asked of the only file there is. A
        checkpoint with one `model.safetensors`, no `quantization_config.json`
        and no `head_bits` in `config.json` declares nothing about its own
        storage, so every module looks unquantized however it is really stored
        -- and for a *tied* model that means the quantized `lm_head` covering
        the embedding is never found. `turboderp/Llama-3.2-1B-Instruct-exl3` is
        exactly that shape: `lm_head.suh/svh/trellis` on disk, declared
        nowhere. vLLM 0.28 hid it, skipping every `lm_head.*` weight on a tied
        model; 0.29 loads them by alias instead and the unclaimed trellis is a
        hard error, which is how this surfaced.

        Reading the header costs no weights either way: locally it is the first
        few KiB of a file already on disk, and remotely `get_safetensors_metadata`
        range-requests it rather than fetching the tensors.
        """
        from vllm.transformers_utils.repo_utils import try_get_local_file

        path = try_get_local_file(
            model=model_name, file_name=_SINGLE_FILE, revision=revision
        )
        if isinstance(path, Path) and path.is_file():
            try:
                with open(path, "rb") as fh:
                    (length,) = struct.unpack("<Q", fh.read(8))
                    if not 0 < length <= _MAX_HEADER_BYTES:
                        logger.debug(
                            "%s: implausible safetensors header length %d; "
                            "not reading it.", model_name, length,
                        )
                        return set()
                    header = json.loads(fh.read(length))
            except Exception:
                logger.debug(
                    "%s: could not read the safetensors header; falling back "
                    "to tensor_storage.", model_name, exc_info=True,
                )
                return set()
            return {key for key in header if key != "__metadata__"}

        # Not on disk yet, so ask the Hub for the header alone. `revision` is
        # never None here: `_skip_hub_lookup` has already returned for that.
        try:
            from huggingface_hub import get_safetensors_metadata

            return set(get_safetensors_metadata(model_name, revision=revision).weight_map)
        except Exception:
            logger.debug(
                "%s@%s: no safetensors header available; falling back to "
                "tensor_storage.", model_name, revision, exc_info=True,
            )
            return set()
        # Whether the dense embedding survives alongside `bq_*`. It does in a
        # sidecar checkpoint, which adds the quantized tensors in their own
        # shard rather than rewriting the one holding the dense matrix, so both
        # encodings are present and `EXL3_DENSE_EMBED` can mean something. Only
        # knowable where an index exists; `None` is "no index, cannot say".
        self._dense_embed_present = any(
            n.endswith(format.EMBED_WEIGHT_SUFFIX)
            or n == format.EMBED_WEIGHT_SUFFIX.lstrip(".")
            for n in weight_map
        )
        self._ancestors = None

    def _load_tensor_storage(self, model_name: str, revision: str | None) -> None:
        from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

        self._load_index_modules(model_name, revision)
        if self._skip_hub_lookup(model_name, revision):
            logger.warning(
                "No revision resolved for %s, so quantization_config.json is "
                "not being fetched -- querying main would leave a dangling ref "
                "that hides the whole repo from the cache tools. Falling back "
                "to whatever the local config provides.",
                model_name,
            )
            extra = None
        else:
            try:
                extra = get_hf_file_to_dict(
                    "quantization_config.json", model_name, revision
                )
            except Exception:
                extra = None
        if extra:
            self.tensor_storage = extra.get("tensor_storage")
            self._ancestors = None
            self.codebook = extra.get("codebook", self.codebook)
            missing = self._modules_missing_from_storage()
            if missing:
                logger.warning(
                    "quantization_config.json for %s@%s omits %d module(s) that "
                    "the checkpoint quantizes anyway (e.g. %s). Trusting the "
                    "safetensors index instead; the storage map is metadata, "
                    "not the checkpoint.",
                    model_name, revision or "<unspecified>", len(missing),
                    ", ".join(sorted(missing)[:2]),
                )
        elif self.quantized_modules is not None:
            # No storage map, but the index still says exactly what is
            # quantized, which is all `is_quantized` needs.
            pass
        else:
            # The fallback is "assume every linear is quantized", which holds
            # for the text-only checkpoints that predate this file but is wrong
            # for anything with an unquantized vision or audio tower. Worth
            # saying out loud rather than failing later on a missing parameter.
            logger.warning(
                "No quantization_config.json for %s@%s; assuming every linear "
                "layer is EXL3-quantized. This is correct for older text-only "
                "checkpoints but will fail on a model with unquantized towers.",
                model_name,
                revision or "<unspecified>",
            )

    def head_is_quantized(self) -> bool:
        """Whether `lm_head` needs the EXL3 method rather than vLLM's default.

        Getting this wrong in either direction is fatal, not degraded:
        registering parameters the checkpoint never fills makes
        `default_loader` reject the model, and failing to register them leaves
        `lm_head.trellis` unclaimed.

        Tied embeddings settle it immediately. vLLM still *constructs* a
        `ParallelLMHead` for a tied model and only then ties it, but it skips
        every `lm_head.*` weight, so any parameter registered here would never
        be loaded.
        """
        if self.tie_word_embeddings:
            return False
        if self.quantized_modules is not None or self.tensor_storage is not None:
            return self._stored_head_key() is not None
        # No storage map (pre-v0.0.2-era repos): `head_bits` in config.json's
        # quantization_config is the remaining signal. Checkpoints that quantize
        # the head always set it; the ones that do not, omit it entirely.
        return self.head_bits is not None

    def _head_storage_exists(self) -> bool:
        """Whether the checkpoint physically stores a quantized `lm_head`.

        Deliberately *not* `head_is_quantized`, which answers a different
        question -- whether vLLM's `lm_head` module should load one -- and is
        false for every tied model precisely because vLLM skips those weights.
        Here the tying is the reason to look.
        """
        if self.quantized_modules is not None or self.tensor_storage is not None:
            return self._stored_head_key() is not None
        return self.head_bits is not None

    def _stored_head_key(self) -> str | None:
        """The output head's key among the checkpoint's EXL3 modules, if it is one.

        `lm_head`, or one wrapper down for a multimodal checkpoint that nests the language model's head
        (turboderp's Mistral-Small-4: `language_model.lm_head`). One level only, so a drafter's head
        (`mtp.layers.N.*`) is never taken for the model's.
        """
        if self.quantized_modules is not None:
            heads = {k for k in self.quantized_modules if k == "lm_head" or re.fullmatch(r"[^.]+\.lm_head", k)}
        else:
            heads = {k for k, v in self.tensor_storage.items()
                     if (k == "lm_head" or re.fullmatch(r"[^.]+\.lm_head", k)) and v and v.get("quant_format") == "exl3"}
        if len(heads) > 1:
            raise format.EXL3FormatError(f"more than one quantized output head in the checkpoint: {sorted(heads)}")
        return next(iter(heads), None)

    def embedding_is_quantized(self) -> bool:
        """Whether the token embedding is served from EXL3 storage.

        True only for a tied model whose checkpoint carries a quantized
        `lm_head`: that tensor *is* the embedding, so it can serve the lookup
        and the dense `embed_tokens.weight` need never be loaded. Untied models
        have no quantized copy of the embedding anywhere and stay dense until
        something produces one (docs/embeddings.md, Phase B).

        Opt out with `EXL3_DENSE_EMBED=1`, which is the first thing to try
        if a model looks numerically wrong: it isolates the embedding from every
        other change, since nothing else about the model differs between the two
        paths.
        """
        if self._dense_embed:
            return False
        return bool(self.tie_word_embeddings) and self._head_storage_exists()

    def _blockq_evidence(self) -> tuple[bool, bool]:
        """Whether `bq_*` are stored, and whether a dense embedding survives too.

        Split out because two callers need the same answer and must not
        disagree: `embedding_is_blockq` decides which method serves the lookup,
        and `get_cache_scale_mapper` decides which of the two encodings to drop
        from the weight stream. Disagreement there is not a wrong answer, it is
        a load failure -- whichever tensors are not dropped arrive at a module
        with nowhere to put them.
        """
        stored = bool(self._blockq_modules) or any(
            entry.get("quant_format") == "exl3_blockq"
            for entry in (self.tensor_storage or {}).values()
        )
        # The index is ground truth where there is one, but sidecar mode is
        # most valuable on single-file checkpoints, which have none. The tool
        # records the fact for that case.
        dense_present = self._dense_embed_present or any(
            entry.get("dense_embedding_retained")
            for entry in (self.tensor_storage or {}).values()
        )
        return stored, dense_present

    def blockq_is_on_load(self) -> bool:
        """Serving a block-quantized embedding the checkpoint does not contain.

        True only in the `EXL3_BLOCKQ_ON_LOAD` case: the method is the same, but
        the three tensors come from encoding the dense embedding as it loads
        rather than from `bq_*` a tool wrote. The distinction decides two
        things -- whether the dense tensor is dropped or routed to the encoder,
        and whether `create_weights` needs a parameter to receive it.
        """
        stored, _ = self._blockq_evidence()
        return not stored and self.embedding_is_blockq()

    def _on_load_is_possible(self) -> bool:
        """Whether `EXL3_BLOCKQ_ON_LOAD` can be honoured for this model.

        On by default, this serves a quantized embedding from a checkpoint that
        ships a dense one, encoding it during weight loading instead of reading `bq_*`
        that a tool wrote. Two things can refuse it, and both have to refuse
        *here* -- picking the method -- rather than at load time, where the
        alternative is a half-built layer and an exception a long way from the
        cause.

        `BLOCKQ_BLOCK` must divide the hidden size: `check_blockq_hidden` is the
        authority, and a model it rejects simply cannot be stored in this
        format. And the hidden size has to be known at all; a config that does
        not report one is not worth guessing about. Either way the answer is the
        dense path, which is what would have happened without the flag.
        """
        if self.embedding_is_quantized():
            # A tied model is already served from its quantized lm_head and
            # never loads the dense embedding, so there is nothing here to
            # save -- and encoding one anyway would store a second copy of the
            # same matrix in a worse format than the trellis it already has.
            logger.info(
                "This model is tied and its embedding is already served from the "
                "quantized lm_head, so there is nothing to encode on load."
            )
            return False
        if self._hidden_size is None:
            logger.warning(
                "This model's config reports no hidden size, so the embedding "
                "cannot be encoded on load. Serving it dense."
            )
            return False
        try:
            format.check_blockq_hidden(self._hidden_size)
        except format.EXL3FormatError as exc:
            logger.warning(
                "This model cannot use the block-quantized embedding format: "
                "%s. Serving the embedding dense.", exc
            )
            return False
        logger.info(
            "Encoding the dense embedding into %d-bit block-scaled storage "
            "during load; no bq_* in the checkpoint. EXL3_BLOCKQ_ON_LOAD=0 "
            "serves it dense.",
            format.BLOCKQ_BITS,
        )
        return True

    def embedding_is_trellis(self) -> bool:
        """Whether the checkpoint stores exllamav3's trellis embedding.

        There is no dense copy and no fallback, so nothing here can be declined:
        `EXL3_DENSE_EMBED` and on-load encoding both have nothing to act on.
        Conversion unties a model that quantizes its embedding, because the
        format has no GEMM path, so a tied config here is a checkpoint this
        method cannot serve correctly.
        """
        if not self._trellis_embed_modules:
            return False
        if self.tie_word_embeddings:
            raise format.EXL3FormatError(
                "this checkpoint stores a trellis-quantized embedding but its "
                "config ties the head to it, and that format cannot serve a head"
            )
        return True

    def embedding_is_blockq(self) -> bool:
        """Whether the checkpoint carries a block-quantized `embed_tokens`.

        This is the *untied* answer to the same problem `embedding_is_quantized`
        solves for tied models, and the two are mutually exclusive: a tied model
        is served from its `lm_head` and needs no new tensors, while an untied
        model has no quantized copy of its embedding until
        `tools/quantize_embedding.py` makes one.

        Both sources are consulted for the same reason `is_quantized` consults
        both: the tensor names are ground truth -- from the safetensors index,
        or from the single file's own header where there is no index -- while
        the storage map is metadata that can disagree with them, and is all
        there is when neither can be read.
        """
        stored, dense_present = self._blockq_evidence()
        if self._trellis_embed_modules:
            return False
        if not stored and self._blockq_on_load and not self._dense_embed:
            return self._on_load_is_possible()
        if stored and self._dense_embed:
            # A sidecar checkpoint keeps both encodings, so the flag can be
            # honoured: serve the dense copy and leave `bq_*` unread. This is
            # the only way to A/B the two on one checkpoint.
            if dense_present:
                logger.info(
                    "EXL3_DENSE_EMBED is set and this checkpoint carries both "
                    "encodings; serving the dense embedding and ignoring bq_*."
                )
                return False
            # Otherwise the dense copy was removed by the rewrite -- that being
            # the point of it -- so honoring the flag would fail later, on a
            # missing `embed_tokens.weight`, far from the cause.
            if not self._warned_dense_embed:
                self._warned_dense_embed = True
                logger.warning(
                    "EXL3_DENSE_EMBED is set, but this checkpoint stores a "
                    "block-quantized embedding and no dense one. Serving it "
                    "quantized; the flag only applies to tied models."
                )
        return stored

    #: exllamav3 splits a vision tower's fused `attn.qkv` (`key_fused_qkv = "qkv"` in its Qwen-VL / GLM-4V architecture
    #: files) and stores `q_proj`/`k_proj`/`v_proj`; vLLM's tower keeps `qkv` and stacks the HF split names `attn.q.`
    _VISION_QKV_SPLIT = re.compile(r"(\bvisual\.blocks\.\d+\.attn\.)([qkv])_proj\.")

    def get_cache_scale_mapper(self):
        """The rules below, plus the vision tower's q/k/v rename (`_VISION_QKV_SPLIT`)."""
        from vllm.model_executor.models.utils import WeightsMapper

        # Regex rules run before vLLM's stacked rules, so `attn.q_proj.trellis` reaches the tower's own
        # `attn.q.` -> (`attn.qkv.`, "q") mapping
        rules = {self._VISION_QKV_SPLIT: r"\1\2."}
        if any(self._VISION_QKV_SPLIT.search(key + ".") for key in self._exl3_modules()):
            # The converter also leaves the dense fused tensors behind; exllamav3 reads them only when no split is
            # stored, so they go unread here too
            rules[re.compile(r"\bvisual\.blocks\.\d+\.attn\.qkv\.(weight|bias)$")] = None
        return self._embedding_leaf_rename(self._embedding_mapper() | WeightsMapper(orig_to_new_regex=rules))

    #: What an EXL3 checkpoint stores under the embedding, routed by the rules above
    _EMBED_LEAVES = ("weight", "bq_src", "bq_q", "bq_s", "bq_r", "et_table", "et_signs")

    def _embedding_leaf_rename(self, mapper):
        """exllamav3 names the embedding `embed_tokens` whatever the model calls it (Spark-X2.6's `model.embedding`,
        `exllamav3/architecture/spark2_5.py`), and the rules above route it by that name. When the model built its
        embedding under another name (`embed_prefix`), the routed tensors are renamed onto it last: suffix rules run
        in order, so these see what the routing produced. A suffix rule the routing already holds for a name is left
        alone, so the dense tensor still reaches `bq_src` and is renamed from there."""
        from vllm.model_executor.models.utils import WeightsMapper

        leaf = self.embed_prefix.rsplit(".", 1)[-1]
        if leaf == "embed_tokens":
            return mapper
        held = mapper.orig_to_new_suffix
        renames = {f".embed_tokens.{name}": f".{leaf}.{name}" for name in self._EMBED_LEAVES
                   if f".embed_tokens.{name}" not in held}
        return mapper | WeightsMapper(orig_to_new_suffix=renames)

    def _embedding_mapper(self):
        """Route a tied model's `lm_head.*` onto the embedding module.

        This hook is named for KV-cache scales, but it is the one place a
        quantization config may rewrite the weight stream, and
        `AutoWeightsLoader` applies it *before* the skip filter
        (`models/utils.py:418` vs `:421`). That ordering is what makes this
        possible at all: a tied model's `lm_head.*` would otherwise be dropped
        or refused, so renaming those tensors first is what gets them to the
        embedding instead of requiring the loader to be patched.

        Who drops what changed under us at vLLM 0.29. Through 0.28 a tied model
        discarded *every* `lm_head.*` weight (`skip_prefixes` for Qwen3-style,
        `skip_substrs` for gemma4-style), so a quantized head this config
        declined to serve simply vanished. 0.29 skips only genuinely aliased
        parameters -- `lm_head.weight` and nothing else -- so unclaimed trellis
        tensors now raise instead. Declining therefore has to be explicit, which
        is what the drop rule below does.

        Declared a `@staticmethod` on the base class but invoked on the
        instance, so overriding it as a normal method is safe and is what lets
        the rename depend on this checkpoint being tied.
        """
        mapper = super().get_cache_scale_mapper()
        tied_head_here = self.embedding_is_quantized()
        blockq_embed = self.embedding_is_blockq()

        import re

        from vllm.model_executor.models.utils import WeightsMapper

        # Nothing else will claim the head's storage if this config is not
        # serving it: from 0.29 the loader no longer discards `lm_head.*` for
        # tied models, so an unread trellis is a hard load error rather than a
        # silent drop. Reached with EXL3_DENSE_EMBED=1 on any tied checkpoint
        # whose head is quantized -- the escape hatch that isolates the
        # embedding from every other change, and which would otherwise be the
        # one thing that cannot be loaded.
        if self._head_storage_exists() and not (
            tied_head_here or self.head_is_quantized()
        ):
            suffixes = "|".join(
                re.escape(suffix.lstrip(".")) for suffix in format.EXL3_SUFFIXES
            )
            mapper = mapper | WeightsMapper(
                orig_to_new_regex={re.compile(rf"lm_head\.({suffixes})$"): None}
            )

        # A sidecar checkpoint ships both encodings, and exactly one of them has
        # a home. When EXL3_DENSE_EMBED turns the block-quantized one off, its
        # tensors still arrive and the embedding module has only a dense
        # `weight` to put them in, so they have to go the same way the dense
        # copy normally does.
        if self.embedding_is_trellis():
            # Renamed because `trellis` on an embedding module is not a name the
            # linear methods should ever see, and both tensors are this method's.
            return mapper | WeightsMapper(
                orig_to_new_suffix={
                    format.EMBED_TRELLIS_SUFFIX: ".embed_tokens.et_table",
                    format.EMBED_SIGNS_SUFFIX: ".embed_tokens.et_signs",
                }
            )

        stored_blockq, dense_present = self._blockq_evidence()
        if stored_blockq and dense_present and not blockq_embed:
            return mapper | WeightsMapper(
                orig_to_new_regex={
                    re.compile(r"\.bq_[qsr]$"): None,
                }
            )

        if not (tied_head_here or blockq_embed):
            return mapper

        # Drop the dense embedding unread -- this is the actual saving, and it
        # has to go because the module no longer has a `weight` to put it in.
        # Matched on the checkpoint's own name: regex rules run before the
        # prefix rules below (`models/utils.py:101` vs `:121`), so this sees
        # `...embed_tokens.weight` and never the renamed `lm_head.*`, which end
        # in `.trellis`/`.suh`/`.svh`.
        #
        # Needed for a block-quantized embedding for exactly the same reason,
        # and not only for a tied head. It was tied-only while the only way to
        # get `bq_*` was a rewrite that deleted the dense tensor, which made the
        # rule unnecessary by construction. A sidecar checkpoint keeps the dense
        # tensor, so the rule now does the work; on a rewritten checkpoint it
        # simply never matches.
        # On-load is the one case where the dense embedding must *arrive*: it is
        # the input to the encode, not redundant storage. Renamed rather than
        # left alone so it lands on a parameter this method owns, instead of the
        # `weight` that `VocabParallelEmbedding` would otherwise expect to find
        # and that the block-quantized layer deliberately does not have.
        if blockq_embed and not stored_blockq:
            return mapper | WeightsMapper(
                orig_to_new_suffix={".embed_tokens.weight": ".embed_tokens.bq_src"}
            )

        rules: dict = {
            "orig_to_new_regex": {re.compile(r"(^|\.)embed_tokens\.weight$"): None}
        }
        if tied_head_here:
            rules["orig_to_new_prefix"] = {"lm_head.": f"{self.embed_prefix}."}
        return mapper | WeightsMapper(**rules)

    def apply_vllm_mapper(self, hf_to_vllm_mapper) -> None:
        """Translate `tensor_storage` keys into vLLM's module naming.

        `tensor_storage` is keyed by checkpoint names, but `get_quant_method`
        is handed vLLM's module prefixes, and multimodal models restructure
        heavily between the two (Gemma 4 moves `model.language_model.layers.N`
        under a different parent entirely). Without this, every language-model
        layer looks unquantized and vLLM allocates dense fp16 weights for the
        whole model -- which on a 12B checkpoint means an out-of-memory error
        rather than anything that points at the real cause.

        vLLM calls this from `SupportsQuant.__new__`, before any layer is
        constructed, and passes the *unstacked* mapper so that constituent
        names like `q_proj` survive instead of being folded into `qkv_proj`.
        """
        if self.tensor_storage is not None:
            self.tensor_storage = hf_to_vllm_mapper.apply_dict(self.tensor_storage)
            self._ancestors = None
        if self.quantized_modules is not None:
            # apply_dict works on a dict, so round-trip through one.
            self.quantized_modules = set(
                hf_to_vllm_mapper.apply_dict(
                    dict.fromkeys(self.quantized_modules, True)
                )
            )
            self._ancestors = None

    def _exl3_modules(self) -> set[str]:
        """Every module known to carry EXL3 storage, index first."""
        if self.quantized_modules is not None:
            return self.quantized_modules
        return {
            key
            for key, entry in (self.tensor_storage or {}).items()
            if entry.get("quant_format") == "exl3"
        }

    def _modules_missing_from_storage(self) -> set[str]:
        """Quantized modules the storage map fails to mention."""
        if self.quantized_modules is None or self.tensor_storage is None:
            return set()
        listed = {
            key
            for key, entry in self.tensor_storage.items()
            if entry.get("quant_format") == "exl3"
        }
        return self.quantized_modules - listed

    def _quantized_ancestors(self) -> set[str]:
        """Every prefix that has at least one EXL3 module beneath it.

        A routed-experts module is named `...mlp.experts` while the checkpoint
        only ever mentions `...mlp.experts.{id}.gate_proj`, so an exact lookup
        finds nothing and the layer looks unquantized. Precomputed once because
        `tensor_storage` runs to ~30k entries on a 256-expert model.
        """
        if self._ancestors is None:
            ancestors: set[str] = set()
            for key in self._exl3_modules():
                parts = key.split(".")
                for i in range(1, len(parts)):
                    ancestors.add(".".join(parts[:i]))
            self._ancestors = ancestors
        return self._ancestors

    @staticmethod
    def _drop_one_component(prefix: str):
        """Variants of `prefix` with any one interior component removed.

        Some models insert a wrapper module the checkpoint has no name for.
        Gemma 4 is the case in point: its MoE block lives at
        `...layers.N.moe.experts`, but the checkpoint says
        `...layers.N.experts.{id}.gate_proj` and the `.moe.` is spliced in by
        the model's own `_weight_iterator` -- which `apply_vllm_mapper` never
        sees, because it is not part of `hf_to_vllm_mapper`.

        Only used as a fallback, and only accepted when the result names a
        known quantized ancestor, so a spurious match is not possible.
        """
        parts = prefix.split(".")
        for i in range(len(parts) - 1):
            yield ".".join(parts[:i] + parts[i + 1 :])

    def is_quantized(self, prefix: str) -> bool:
        """Whether the module at `prefix` has EXL3 storage in the checkpoint."""
        if self.tensor_storage is None and self.quantized_modules is None:
            return True
        candidates = self._unfuse(prefix)
        known = self._exl3_modules()
        if not any(key in known for key in candidates) and self._mtp_layer_offset:
            # Some MTP drafters (Qwen4Exp's) build `mtp.layers.{num_hidden_layers + i}` and rename the checkpoint's
            # `mtp.layers.{i}` to match at load; vLLM shifts its own formats' layer lists the same way in the
            # drafter's `_make_draft_vllm_config`, but nothing there knows about ours
            candidates += [
                re.sub(r"(?<=^mtp\.layers\.)\d+", lambda m: str(int(m.group(0)) - self._mtp_layer_offset), key)
                for key in candidates
                if re.match(r"mtp\.layers\.\d+", key) and int(key.split(".")[2]) >= self._mtp_layer_offset
            ]
        if any(key in known for key in candidates):
            return True
        ancestors = self._quantized_ancestors()
        if any(key in ancestors for key in candidates):
            return True
        return any(
            variant in ancestors
            for key in candidates
            for variant in self._drop_one_component(key)
        )

    def _unfuse(self, prefix: str) -> list[str]:
        """Expand a vLLM merged-module prefix back to its checkpoint keys.

        `...self_attn.qkv_proj` exists only in vLLM; the checkpoint has
        `q_proj`/`k_proj`/`v_proj`. `packed_modules_mapping` is filled in by the
        model class as it initializes.
        """
        if re.search(r"\bvisual\.blocks\.\d+\.attn\.qkv$", prefix):  # see _VISION_QKV_SPLIT
            stem = prefix[: -len("qkv")]
            return [stem + part for part in ("q_proj", "k_proj", "v_proj")]
        for fused, parts in self.packed_modules_mapping.items():
            if prefix.endswith(fused):
                stem = prefix[: -len(fused)]
                return [stem + part for part in parts]
        return [prefix]

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        _refuse_microbatching()
        # Also whenever vLLM's Qwen4Exp n-gram module is loaded, whatever the config calls its PLE layers: the model
        # imports it before any layer asks for a method, and a missed patch means a dense table in host RAM
        if getattr(self, "_uses_ple", False) or "vllm.models.qwen4_exp.common.ngram_embedding" in sys.modules:
            # Before the model reaches its n-gram layer: earlier layers ask for their methods first
            from .. import engram

            engram.patch_qwen4_exp()
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            ParallelLMHead,
            VocabParallelEmbedding,
        )

        from .linear import EXL3LinearMethod
        from .lm_head import EXL3LMHeadMethod

        if isinstance(layer, LinearBase):
            if not self.is_quantized(prefix):
                return UnquantizedLinearMethod()
            return EXL3LinearMethod(self)
        from .embedding import EXL3EmbeddingMethod, EXL3TiedLMHeadMethod

        # ParallelLMHead subclasses VocabParallelEmbedding, so it must be
        # tested first.
        if isinstance(layer, ParallelLMHead):
            if self.embedding_is_quantized():
                # Tied, and served from the quantized lm_head this head's own
                # weights were renamed onto. Owns no storage; see embedding.py.
                return EXL3TiedLMHeadMethod(self)
            return EXL3LMHeadMethod(self) if self.head_is_quantized() else None
        if isinstance(layer, VocabParallelEmbedding):
            # Where the rename in `get_cache_scale_mapper` has to send
            # `lm_head.*`. Taken from the module itself rather than guessed:
            # multimodal wrappers nest the embedding (gemma-4 puts it under
            # `language_model`), and construction runs before any weight is
            # loaded, so this is known in time.
            #
            # Recorded before any branch. It used to be set only on the path
            # below, so a checkpoint taking the blockq branch left it at its
            # `"model.embed_tokens"` default while the rename still fired --
            # routing 755 MiB of trellis to a module path a nested model does
            # not have, dropping it silently, and serving garbage.
            # `or` rather than a plain assignment: llama.py and the families
            # built on it construct their embedding without passing a prefix at
            # all, so this arrives empty and would otherwise overwrite the
            # default with a name that renames `lm_head.*` onto nothing.
            self.embed_prefix = prefix or self.embed_prefix

            if self._no_embedding and not self.embedding_is_quantized():
                # Nothing to serve: a drafter (an EXL3 DFlash head) whose checkpoint has no embedding builds a
                # placeholder that vLLM replaces with the target's after loading. On-load blockq would otherwise
                # be chosen and fail on a dense table that never arrives.
                return None
            if self.embedding_is_trellis():
                from .embedding import EXL3TrellisEmbeddingMethod

                return EXL3TrellisEmbeddingMethod(self)

            blockq_embed = self.embedding_is_blockq()
            # `embedding_is_quantized` answers a question about the *head's*
            # storage -- whether a tied model's `lm_head.*` is being renamed
            # onto this module -- so it is not exclusive with the embedding
            # having block-quantized tensors of its own. A repaired tied
            # checkpoint makes both true, and both are then load-bearing.
            tied_head_here = self.embedding_is_quantized()

            if blockq_embed:
                from .embedding import (
                    EXL3BlockQEmbeddingMethod,
                    EXL3BlockQTiedEmbeddingMethod,
                )

                if tied_head_here:
                    # Tied *and* repaired: this module owns the `bq_*` tensors
                    # for the lookup and receives the head's trellis for the
                    # logits matmul. Each role gets the encoding built for it.
                    return EXL3BlockQTiedEmbeddingMethod(self, self.embed_prefix)
                # Untied. Nothing is renamed onto this module: the tensors are
                # its own, and the head has its own method. The prefix goes with
                # it: `embed_prefix` names the last embedding constructed, and
                # the on-load cache needs the one this method actually serves.
                return EXL3BlockQEmbeddingMethod(self, self.embed_prefix)

            # EXL3 never quantizes the input embedding -- `embed_tokens.weight`
            # is dense in every checkpoint inspected -- but a *tied* model ships
            # a quantized lm_head covering the same matrix, which can serve as
            # the embedding so the dense copy is never loaded at all.
            if not tied_head_here:
                return None
            return EXL3EmbeddingMethod(self)

        from vllm.model_executor.layers.fused_moe import RoutedExperts

        if isinstance(layer, RoutedExperts):
            from .fused_moe import EXL3MoEMethod

            if not self.is_quantized(prefix):
                return None
            return EXL3MoEMethod(self, layer.moe_config)
        return None
