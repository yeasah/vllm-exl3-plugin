"""vllm-omni: serve a pipeline component from its own EXL3 checkpoint.

vllm-omni builds a pipeline's Transformers components (Z-Image's Qwen3 text encoder, and every other pipeline that
goes through `create_transformers_model`) under the *pipeline's* quantization config, `od_config.quantization_config`,
which comes from the command line or is auto-detected from `transformer/config.json` alone. A component's own
`config.json` is never read for it, so an EXL3 text encoder is built dense and its load fails on the first trellis
tensor (`no module or parameter named 'text_encoder.model.layers.0.self_attn.k_proj.suh'`). Upstream main (2026-11-28)
still has no notion of a per-component checkpoint quantization; the vllm-gguf-plugin's diffusion support, the nearest
precedent, quantizes the DiT only.

So when the pipeline has no quantization of its own and a component's checkpoint says `quant_method: exl3`, that
component is built under an `EXL3Config` read from its subfolder, exactly as vLLM would build it for a standalone
model. Anything else gets vllm-omni's behaviour unchanged. The transformer (DiT) is not touched: no EXL3 DiT exists yet.
"""

from __future__ import annotations

import json
import os
import sys
from functools import wraps
from typing import Any


def apply() -> None:
    """Install the patch, if vllm-omni is in this process. Idempotent.

    Only once something has imported `vllm_omni`: the plugin is loaded by every vLLM process in the environment, and
    importing vllm-omni's diffusion stack into a plain `vllm serve` would cost it for nothing. Every place vllm-omni
    loads plugins does so at run time from inside its own package, so it is fully imported by then."""
    if "vllm_omni" not in sys.modules:
        return
    try:
        from vllm_omni.diffusion.models import utils
    except ImportError:
        return
    if getattr(utils, "_exl3_component_quant_patched", False):
        return
    original = utils.recursive_replace_linear

    # `create_transformers_model` resolves this name from the module's globals at call time, so the pipelines that
    # imported `create_transformers_model` by name before this ran still get it
    @wraps(original)
    def recursive_replace_linear(model, od_config):
        if getattr(od_config, "quantization_config", None) is None:
            quant_config = component_quant_config(getattr(model, "config", None), od_config)
            if quant_config is not None:
                return utils.recursive_replace_linear_with_quantization_config(model, quant_config)
        return original(model, od_config)

    utils.recursive_replace_linear = recursive_replace_linear
    utils._exl3_component_quant_patched = True


def component_quant_config(hf_config: Any, od_config: Any):
    """The `EXL3Config` for the pipeline component `hf_config` was read from, or None if it is not EXL3."""
    qc = getattr(hf_config, "quantization_config", None)
    if not isinstance(qc, dict) or qc.get("quant_method") != "exl3":
        return None
    from .log import init_logger
    from .quantization.config import EXL3Config

    name, path = _component_dir(hf_config, od_config)
    config = EXL3Config.from_config(qc)
    # A local directory: `maybe_update_config` reads its index or safetensors header and quantization_config.json
    # from there, as it would a standalone model's
    config.maybe_update_config(path, hf_config=hf_config)
    init_logger(__name__).info("EXL3: vllm-omni component %r built from its own EXL3 checkpoint (%s)", name, path)
    return config


def _component_dir(hf_config: Any, od_config: Any) -> tuple[str, str]:
    """Which pipeline subfolder `hf_config` came from, and its local path.

    The config does not say: `AutoConfig.from_pretrained(root, subfolder=...)` records the root as `_name_or_path`.
    So the components `model_index.json` declares are matched on what identifies a checkpoint here, the
    quantization config and architectures. Only declared components count, so a sibling directory kept for swapping
    (`text_encoder_dense`, `text_encoder_exl3`) is never mistaken for the one being served."""
    root = _local_root(od_config)
    with open(os.path.join(root, "model_index.json")) as f:
        index = json.load(f)
    want = (hf_config.quantization_config, list(getattr(hf_config, "architectures", None) or []))
    matches = []
    for name, spec in sorted(index.items()):
        path = os.path.join(root, name)
        if name.startswith("_") or not isinstance(spec, list) or not os.path.isfile(os.path.join(path, "config.json")):
            continue
        with open(os.path.join(path, "config.json")) as f:
            cfg = json.load(f)
        if (cfg.get("quantization_config"), list(cfg.get("architectures") or [])) == want:
            matches.append((name, path))
    if len(matches) != 1:
        raise ValueError(
            f"EXL3: cannot tell which vllm-omni component this EXL3 config belongs to: model_index.json in {root} "
            f"declares {len(matches)} matching ({', '.join(n for n, _ in matches) or 'none'})")
    return matches[0]


def _local_root(od_config: Any) -> str:
    model = od_config.model
    if os.path.isdir(model):
        return model
    # A hub id: vllm-omni prefetches the component subfolders before building them, so the snapshot is local by now
    from huggingface_hub import snapshot_download

    return snapshot_download(model, revision=getattr(od_config, "revision", None), local_files_only=True)
