"""The vLLM fixes the plugin cannot work without, applied as monkeypatches.

Patch policy (docs/vllm-patches.md): what the plugin needs to load and serve correctly is *vital* and lives here, so
the plugin runs on a stock vLLM of a compatible version; everything else the fork carries (VRAM work, non-essential
fixes, behaviour improvements) is *optimization* and stays in the fork. Each patch here is scoped to EXL3 -- an EXL3
parameter, or a model built under an EXL3 config -- so it leaves every other quantization method and model exactly as
stock vLLM has them, and is harmless where vLLM already does the right thing. All are idempotent: vLLM loads general
plugins once per process, but `register()` may be reached more than once.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import inspect
import sys

import torch


def apply() -> None:
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear, QKVParallelLinear, ReplicatedLinear
    from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

    _embedding_quant_config_default(VocabParallelEmbedding)
    _exl3_vocab_padding(VocabParallelEmbedding)
    from vllm.config import ModelConfig

    _qwen4_tokenizer_mode(ModelConfig)
    _mistral4_config_format(ModelConfig)
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    _exl3_sidecar_safetensors(DefaultModelLoader)
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader

    _drafter_own_quant_config(BaseModelLoader)
    from vllm.model_executor.models import utils as model_utils

    _exl3_draft_quant_names(model_utils)
    _exl3_unset_key_tensors(DefaultModelLoader)
    _fused_shard_loading(MergedColumnParallelLinear, QKVParallelLinear)
    _replicated_linear_loading(ReplicatedLinear)
    try:
        from vllm.model_executor.models.transformers.causal import CausalMixin
    except ImportError:   # a vLLM without the Transformers backend's causal mixin
        CausalMixin = None
    if CausalMixin is not None:
        _transformers_logit_multiplier(CausalMixin)
    try:   # the model maker's out-of-tree plugin (vllm-spark2-5-plugin), when installed
        from vllm_spark2_5_plugin.spark2_5 import Spark2_5ForCausalLM
    except Exception:
        Spark2_5ForCausalLM = None
    if Spark2_5ForCausalLM is not None:
        _spark_exl3_names(Spark2_5ForCausalLM)
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    if hasattr(LogitsProcessor, "_apply_head"):   # vLLM after 0.34: head_dtype honoured in one place
        _exl3_head_dtype(LogitsProcessor)
    try:
        from vllm.lora import model_manager as lora_model_manager
        from vllm.lora.layers import utils as lora_layer_utils
        from vllm.lora.layers.vocab_parallel_embedding import VocabParallelEmbeddingWithLoRA
    except ImportError:   # a vLLM laid out differently: LoRA on EXL3 stays unsupported, nothing else changes
        lora_model_manager = None
    if lora_model_manager is not None:
        _lora_on_exl3(lora_layer_utils, VocabParallelEmbeddingWithLoRA, lora_model_manager)
        from vllm.lora.layers.fused_moe import FusedMoE3DWithLoRA, FusedMoEWithLoRA

        _lora_moe_on_exl3((FusedMoEWithLoRA, FusedMoE3DWithLoRA),
                          (lora_model_manager.LoRAModelManager, lora_model_manager.LRUCacheLoRAModelManager))
    try:   # HY4 Flash (vLLM 0.35; its Engram module is in common/ there, in nvidia/ on the pre-release branch)
        from vllm.models.hy_v4_flash.nvidia.model import HYV4FlashModel
        try:
            from vllm.models.hy_v4_flash.common import engram as hy4_engram_module
        except ImportError:
            from vllm.models.hy_v4_flash.nvidia import engram as hy4_engram_module
    except Exception:
        HYV4FlashModel = None
    if HYV4FlashModel is not None:
        _hy4_flash_engram_names(HYV4FlashModel)

        from . import hy4_engram

        hy4_engram.patch(hy4_engram_module)


def _exl3_sidecar_safetensors(DefaultModelLoader) -> None:
    """An EXL3 checkpoint without an index loads only its model shards, not exllamav3's other safetensors files.

    exllamav3 publishes files beside the weights that are safetensors but not weights: the calibration trace
    (`cal_trace.safetensors`, the 250 x 2048 token ids it quantized with), the n-gram tables
    (`ngram_embedding.safetensors`, which the plugin reads itself) and alternative MTP heads (`mtpN.safetensors`).
    vLLM keeps only the files an index lists, so with an index they are ignored; a quant small enough to be one
    `model.safetensors` has none, and vLLM then loads every `*.safetensors`: turboderp's Qwen3.8-27B SCP_2.20bpw
    failed with "no module or parameter named 'input_ids'". Here, for such a checkpoint, only `model.safetensors`
    and `model-NNNNN-of-NNNNN.safetensors` are weights; if that would leave none, vLLM's list stands.
    """
    original = DefaultModelLoader._prepare_weights
    if getattr(original, "_exl3_patched", False):
        return

    @functools.wraps(original)
    def _prepare_weights(self, *args, **kwargs):
        import json
        import os

        hf_folder, files, use_safetensors, index_file = original(self, *args, **kwargs)
        if not use_safetensors or os.path.isfile(os.path.join(hf_folder, index_file)):
            return hf_folder, files, use_safetensors, index_file
        try:
            with open(os.path.join(hf_folder, "config.json")) as f:
                quant = json.load(f).get("quantization_config") or {}
        except (OSError, ValueError):
            return hf_folder, files, use_safetensors, index_file
        if quant.get("quant_method") != "exl3":
            return hf_folder, files, use_safetensors, index_file
        from .format import WEIGHT_FILE

        weights = [f for f in files if WEIGHT_FILE.fullmatch(os.path.basename(f))]
        return hf_folder, weights or files, use_safetensors, index_file

    _prepare_weights._exl3_patched = True
    DefaultModelLoader._prepare_weights = _prepare_weights


def _exl3_unset_key_tensors(DefaultModelLoader) -> None:
    """An EXL3 checkpoint's `<module>.None` tensors are dropped if constant, refused otherwise.

    exllamav3 1.4.0 exported the per-expert routing scale it folds `interm_div` into under an unset key, so turboderp's
    Mistral-Small-4 carries `layers.N.mlp.None`, 128.0 throughout, and the model's loader fails with a KeyError. The
    plugin measures the same divisor from `suh` and compensates for it itself, so the tensor is dropped and its constant
    recorded for `format.check_interm_divisor` to hold the measurement to. A non-constant one is some other unset-key
    export with no known meaning: refused, not dropped.
    """
    original = DefaultModelLoader.get_all_weights
    if getattr(original, "_exl3_patched", False):
        return

    @functools.wraps(original)
    def get_all_weights(self, model_config, model):
        weights = original(self, model_config, model)
        if model_config.quantization != "exl3":
            yield from weights
            return
        from .format import EXL3FormatError, UNSET_KEY_TENSOR, dropped_unset_key_constants

        for name, tensor in weights:
            if not UNSET_KEY_TENSOR.fullmatch(name):
                yield name, tensor
                continue
            values = tensor.flatten().float().unique()
            if values.numel() != 1:
                raise EXL3FormatError(f"{name}: a tensor exported under an unset module key, and not a constant; "
                                      f"no known exllamav3 export looks like this")
            dropped_unset_key_constants.add(values.item())

    get_all_weights._exl3_patched = True
    DefaultModelLoader.get_all_weights = get_all_weights


def _qwen4_tokenizer_mode(ModelConfig) -> None:
    """An EXL3 Qwen4 checkpoint that cannot supply Qwen's native chat encoder renders with its Jinja template.

    vLLM picks `tokenizer_mode="qwen4"` for every `Qwen4MoeForConditionalGeneration` under `auto`, and that mode refuses
    any tokenizer without Qwen's own `apply_chat_template` -- remote code (`tokenization_qwen4.py`), reached only through
    an `AutoTokenizer` entry in `tokenizer_config.json`'s `auto_map` and only under `trust_remote_code`. turboderp's
    quants ship the compatibility `tokenizer_config.json` (no `auto_map`) with `chat_template.jinja`, so every chat
    request failed. Here such a checkpoint gets `hf`, which renders that template; Qwen notes it can differ from the
    native encoding at the token level. Only `auto` is touched, only under an EXL3 checkpoint, and only where the native
    encoder is unreachable: with remote code trusted and an `auto_map`, vLLM's choice stands.
    """
    original = ModelConfig.__post_init__
    if getattr(original, "_exl3_patched", False):
        return

    @functools.wraps(original)
    def __post_init__(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if self.tokenizer_mode != "qwen4":
            return
        quant = getattr(self.hf_config, "quantization_config", None) or {}
        method = quant.get("quant_method") if isinstance(quant, dict) else getattr(quant, "quant_method", None)
        if method != "exl3":
            return
        from vllm.transformers_utils.config import try_get_tokenizer_config

        tok = try_get_tokenizer_config(self.tokenizer, trust_remote_code=self.trust_remote_code,
                                       revision=self.tokenizer_revision) or {}
        native = self.trust_remote_code and "AutoTokenizer" in (tok.get("auto_map") or {})
        if not native:
            from .log import init_logger

            init_logger(__name__).warning(
                "Qwen4 native chat encoding is unavailable for this EXL3 checkpoint (%s); rendering with its chat "
                "template (tokenizer_mode=hf), which Qwen notes can differ from the native encoding",
                "no AutoTokenizer in its tokenizer_config.json" if self.trust_remote_code
                else "remote code is not trusted")
            self.tokenizer_mode = "hf"

    __post_init__._exl3_patched = True
    ModelConfig.__post_init__ = __post_init__


_mistral4_switched = False


def _mistral4_config_format(ModelConfig) -> None:
    """An EXL3 Mistral-Small-4 is read through its `params.json`, with its EXL3 quantization config carried over.

    `config.json` names `Mistral3ForConditionalGeneration` over a `mistral4` text config, and vLLM has no class for an
    HF-format `mistral4`: transformers maps none to a causal LM, so the inner language model resolves no architecture
    ("No model architectures are specified"). Its Mistral-format path does serve the model -- `params.json` maps to
    `MistralLarge3ForCausalLM`, DeepSeek-V3 underneath, whose checkpoint names are the HF ones these quants carry --
    but vLLM takes that path only for a repo with `consolidated*.safetensors`, and `params.json` still describes the
    publisher's FP8 release. So under `config_format=auto`, for an EXL3 checkpoint with a `mistral4` text config and a
    `params.json`: the Mistral format, the Mistral tokenizer if that is also `auto`, and `config.json`'s EXL3
    `quantization_config` over the FP8 one, merged under whatever `hf_overrides` the user passed.
    """
    original = ModelConfig.__post_init__
    if getattr(original, "_exl3_mistral4_patched", False):
        return

    @functools.wraps(original)
    def __post_init__(self, *args, **kwargs):
        if str(getattr(self.config_format, "value", self.config_format)) == "auto":
            from vllm.transformers_utils.repo_utils import file_or_path_exists, get_hf_file_to_dict

            try:
                cfg = get_hf_file_to_dict("config.json", self.model, self.revision) or {}
            except Exception:
                cfg = {}
            quant = cfg.get("quantization_config") or {}
            if (quant.get("quant_method") == "exl3" and (cfg.get("text_config") or {}).get("model_type") == "mistral4"
                    and file_or_path_exists(self.model, "params.json", self.revision)):
                from .log import init_logger

                init_logger(__name__).info(
                    "EXL3 Mistral-Small-4 checkpoint: reading params.json (config_format=mistral), with config.json's "
                    "EXL3 quantization_config in place of its FP8 one")
                self.config_format = "mistral"
                if str(getattr(self.tokenizer_mode, "value", self.tokenizer_mode)) == "auto":
                    self.tokenizer_mode = "mistral"
                ours = {"quantization_config": quant, "text_config": {"quantization_config": quant}}
                user = self.hf_overrides
                if callable(user):
                    def overrides(config, _user=user):
                        config.update({"quantization_config": quant})
                        config.text_config.update({"quantization_config": quant})
                        return _user(config)
                    self.hf_overrides = overrides
                else:
                    self.hf_overrides = {**ours, **(user or {})}
                global _mistral4_switched
                _mistral4_switched = True
        elif (_mistral4_switched and str(getattr(getattr(self, "runner", None), "value", getattr(self, "runner", None))) == "draft"
                and str(getattr(self.config_format, "value", self.config_format)) == "mistral"):
            # A speculator inherits the target's config_format, which the switch above made `mistral`; an HF-format
            # one (RedHatAI's DFlash and DSpark heads) then fails on a params.json it does not have
            from vllm.transformers_utils.repo_utils import file_or_path_exists

            if not file_or_path_exists(self.model, "params.json", self.revision):
                self.config_format = "auto"
        original(self, *args, **kwargs)

    __post_init__._exl3_mistral4_patched = True
    ModelConfig.__post_init__ = __post_init__


def _drafter_own_quant_config(BaseModelLoader) -> None:
    """A speculative drafter from its own checkpoint is built under its own quantization config, not the target's.

    vLLM derives the drafter's `VllmConfig` from the target's and keeps its `quant_config`, so everything that reads
    the config being built under -- `_embedding_quant_config_default`, `_exl3_vocab_padding`, a model taking
    `quant_config` from `initialize_model` -- answers for the target. An unquantized drafter beside an EXL3 target
    then gets the target's embedding method and fails on a tensor it never had (`no 'bq_q' tensor was loaded`).
    Draft model files that know better call `get_draft_quant_config` for their own layers; this makes the ambient
    config agree with them. Only when either side is EXL3, and never for a drafter read from the target's own
    checkpoint (an MTP head), whose config is the target's by construction.
    """
    original = BaseModelLoader.load_model
    if getattr(original, "_exl3_draft_quant_patched", False):
        return

    @functools.wraps(original)
    def load_model(self, vllm_config, model_config, *args, **kwargs):
        # The speculative config's, not `vllm_config.model_config`: the gemma-4 speculator replaces that with the
        # drafter's own while keeping the target's quant config
        target = getattr(getattr(vllm_config, "speculative_config", None), "target_model_config", None)
        target = target or getattr(vllm_config, "model_config", None)
        if (getattr(model_config, "runner_type", None) == "draft" and target is not None
                and (model_config.model, model_config.revision) != (target.model, target.revision)):
            from vllm.config import VllmConfig

            draft_quant = VllmConfig.get_quantization_config(model_config, vllm_config.load_config)
            if _is_exl3(vllm_config.quant_config) or _is_exl3(draft_quant):
                import copy

                # A shallow copy, assigned after construction: `replace` would rerun post-init, which derives the
                # quant config from the target's model config again
                vllm_config = copy.copy(vllm_config)
                vllm_config.quant_config = draft_quant
                token = _borrowed_tables.set(_absent_tables(model_config))
                try:
                    return original(self, vllm_config, model_config, *args, **kwargs)
                finally:
                    _borrowed_tables.reset(token)
        return original(self, vllm_config, model_config, *args, **kwargs)

    load_model._exl3_draft_quant_patched = True
    BaseModelLoader.load_model = load_model


# The vocabulary tables ("embed", "head") the drafter being built has no tensors for, so vLLM will hand it the target's
_borrowed_tables: contextvars.ContextVar[frozenset[str]] = contextvars.ContextVar("exl3_borrowed_tables",
                                                                                  default=frozenset())


def _absent_tables(model_config) -> frozenset[str]:
    """Which vocabulary tables a drafter's checkpoint lacks, from its tensor names; nothing when they cannot be read."""
    from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

    from .quantization.config import EXL3Config

    try:
        index = get_hf_file_to_dict("model.safetensors.index.json", model_config.model, model_config.revision)
    except Exception:
        index = None
    names = set((index or {}).get("weight_map") or ()) or EXL3Config._single_file_tensor_names(
        model_config.model, model_config.revision)
    if not names:
        return frozenset()
    absent = set()
    if not any(".embed_tokens." in f".{n}" for n in names):
        absent.add("embed")
    if not any(".lm_head." in f".{n}" for n in names):
        absent.add("head")
    return frozenset(absent)


def _exl3_draft_quant_names(model_utils) -> None:
    """Translate an EXL3 drafter's checkpoint names into the module names its draft model builds.

    `map_draft_quant_config` rewrites a drafter's quantization config into runtime names (the model's renames, its
    root prefix, its layer offset) for ModelOpt only. EXL3 decides per module from checkpoint names, so a DFlash
    checkpoint's `layers.0.self_attn.q_proj` and `fc` never match `model.layers.0...` and `model.fc`: every layer
    reads as unquantized and is built dense (Muse-Glimmer-30B-assistant: an OOM; gemma-4-31B's DFlash: `fc.mcg`
    has nowhere to load). Same rewrite as the ModelOpt branch, applied to the EXL3 config's module keys.
    Draft model files import the function by name, so any already imported get the patched one too.
    """
    original = model_utils.map_draft_quant_config
    if getattr(original, "_exl3_patched", False):
        return

    @functools.wraps(original)
    def map_draft_quant_config(quant_config, weight_mapper, prefix, start_layer_id, num_hidden_layers):
        if not _is_exl3(quant_config):
            return original(quant_config, weight_mapper, prefix, start_layer_id, num_hidden_layers)
        import re

        quant_config.apply_vllm_mapper(weight_mapper.get_rename_mapper())
        # Fused modules too: vLLM hands `packed_modules_mapping` only to the config `initialize_model` passes, and a
        # draft model builds its own, so `qkv_proj` cannot unfuse to the checkpoint's `q_proj`. The mapper that loads
        # the drafter's weights says how they stack.
        if not quant_config.packed_modules_mapping:
            packed: dict[str, list[str]] = {}
            for part, (fused, _) in getattr(weight_mapper, "orig_to_new_stacked", {}).items():
                packed.setdefault(fused.lstrip("."), []).append(part.lstrip("."))
            quant_config.packed_modules_mapping = packed
        root = rf"(?:{re.escape(prefix)}\.)?" if prefix else ""
        # Higher layer ids first, so an offset of 1 cannot cascade from 0 -> 1 -> 2
        runtime_names = {
            re.compile(rf"^({root})layers\.{index}(?=\.|$)"): rf"\g<1>layers.{start_layer_id + index}"
            for index in reversed(range(num_hidden_layers))
            if start_layer_id
        }
        if prefix:
            runtime_names[re.compile(rf"^(?!{re.escape(prefix)}(?:\.|$))")] = f"{prefix}."
        if runtime_names:
            quant_config.apply_vllm_mapper(model_utils.WeightsMapper(orig_to_new_regex=runtime_names))

    map_draft_quant_config._exl3_patched = True
    model_utils.map_draft_quant_config = map_draft_quant_config
    for module in list(sys.modules.values()):
        if getattr(module, "map_draft_quant_config", None) is original:
            module.map_draft_quant_config = map_draft_quant_config


def _is_exl3(quant_config) -> bool:
    return quant_config is not None and getattr(quant_config, "get_name", lambda: None)() == "exl3"


def _is_exl3_layer(layer) -> bool:
    """`layer` computes through one of this plugin's quant methods (linear, head, embedding, experts)."""
    method = getattr(layer, "quant_method", None)
    return method is not None and type(method).__module__.partition(".")[0] == __name__.partition(".")[0]


def _exl3_layer_device(layer) -> torch.device:
    """Where an EXL3 layer computes: its first tensor off the CPU, else the current device (all of it offloaded)."""
    for tensor in (*layer.parameters(), *layer.buffers()):
        if tensor.device.type != "cpu":
            return tensor.device
    return torch.device("cuda", torch.cuda.current_device())


def _lora_on_exl3(lora_layer_utils, VocabParallelEmbeddingWithLoRA, lora_model_manager) -> None:
    """vLLM's LoRA wrappers build on an EXL3 layer: they find its device, and the head's dtype, without `.weight`.

    The wrappers compute through the base layer's quant method and add the low-rank delta to its output, which
    composes with EXL3 unchanged; what fails is setup. `_get_lora_device` recognises a layer by the name of its
    weight (`weight`, `qweight`, `weight_packed`, ...) and raises on EXL3's `exl3_trellis_<n>`; the embedding wrapper,
    built for `embed_tokens` whatever an adapter targets, and the head's logits wrapper read `base_layer.weight`
    directly. For those two the layer carries an empty stand-in `weight` for the duration of the call only, so the
    plugin's own "is this layer dense?" checks never see one. The head's dtype is the adapter dtype: the logits
    wrapper stores it and reads it nowhere. Measured on Ornith-1.5-9B with a rank-64 adapter over all 200 dense
    projections: the adapter's per-token logprob shift tracks bf16's (TP=2) at r=0.95 (6.00bpw) / 0.91 (4.00bpw) /
    0.83 (3.00bpw-H5), eager and CUDA graphs alike (`tests/test_lora.py`). EXL3 routed experts are not wrapped at
    all (`_lora_moe_on_exl3`); the refusal here only backs that up.
    """
    original_device = lora_layer_utils._get_lora_device
    if getattr(original_device, "_exl3_patched", False):
        return

    @functools.wraps(original_device)
    def _get_lora_device(base_layer):
        experts = getattr(base_layer, "routed_experts", None)
        if experts is not None and _is_exl3_layer(experts):
            raise NotImplementedError(
                "LoRA on EXL3 routed experts is not supported: vLLM's MoE LoRA needs a modular expert kernel, and "
                "exl3_mgemm is not one. Adapters on the rest of an EXL3 MoE model are; the experts should never "
                "have been wrapped (stock_compat._lora_moe_on_exl3).")
        if experts is None and _is_exl3_layer(base_layer):
            return _exl3_layer_device(base_layer)
        return original_device(base_layer)

    _get_lora_device._exl3_patched = True
    # base_linear and fused_moe import it by name
    for name, module in list(sys.modules.items()):
        if name.startswith("vllm.lora") and getattr(module, "_get_lora_device", None) is original_device:
            module._get_lora_device = _get_lora_device

    def stand_in_weight(layer, dtype):
        """Context: `layer.weight` is an empty tensor on the layer's device, unless it already has a weight."""
        if not _is_exl3_layer(layer) or hasattr(layer, "weight"):
            return contextlib.nullcontext()

        @contextlib.contextmanager
        def scope():
            object.__setattr__(layer, "weight", torch.empty(0, dtype=dtype, device=_exl3_layer_device(layer)))
            try:
                yield
            finally:
                object.__delattr__(layer, "weight")

        return scope()

    original_create = VocabParallelEmbeddingWithLoRA.create_lora_weights

    @functools.wraps(original_create)
    def create_lora_weights(self, max_loras, lora_config, *args, **kwargs):
        with stand_in_weight(self.base_layer, lora_config.lora_dtype):
            return original_create(self, max_loras, lora_config, *args, **kwargs)

    VocabParallelEmbeddingWithLoRA.create_lora_weights = create_lora_weights

    original_logits = lora_model_manager.from_layer_logits_processor

    @functools.wraps(original_logits)
    def from_layer_logits_processor(layer, lm_head, max_loras, lora_config, *args, **kwargs):
        with stand_in_weight(lm_head, lora_config.lora_dtype):
            return original_logits(layer, lm_head, max_loras, lora_config, *args, **kwargs)

    # model_manager imports it by name from vllm.lora.utils
    lora_model_manager.from_layer_logits_processor = from_layer_logits_processor


def _lora_moe_on_exl3(moe_lora_classes, managers) -> None:
    """LoRA on an EXL3 MoE model: everything but the routed experts takes adapters, and an adapter carrying routed-
    expert weights is refused when it is added.

    vLLM wraps every MoE layer whatever the adapter targets, so `--enable-lora` on any EXL3 MoE model failed, though
    most published MoE adapters never touch the routed experts: Qwen3.6-35B-A3B's most downloaded three target
    attention, `linear_attn` and the shared expert, and transformers 5 stores Qwen3.5-family routed experts as fused 3D
    parameters plain `target_modules` cannot reach. The rest of such a model is dense layers the plugin's LoRA
    patch already covers. Routed-expert LoRA itself needs injection between `exl3_mgemm`'s gate/up and its activation
    (docs/lora.md, "MoE"); until then the MoE LoRA classes decline EXL3 experts, which also spares their stacked
    buffers (~5 GB per adapter slot on Ornith-1.5-35B-A3B at rank 64).

    Declining is not enough by itself. vLLM then logs that the module "will be ignored", and its load-time check
    matches an adapter's expert tensors against the *names* of supported modules, not against what was wrapped: such
    an adapter would load and serve without its expert deltas, silently. So `add_adapter` refuses any adapter with
    tensors under an EXL3 MoE layer, found by walking the live model's module names (aliases included). Warmup's
    dummy adapter is built only for wrapped modules, so it never trips this.
    """
    for cls in moe_lora_classes:
        original = cls.__dict__["can_replace_layer"].__func__
        if getattr(original, "_exl3_patched", False):
            continue

        def can_replace_layer(klass, *args, _original=original, **kwargs):
            source = kwargs.get("source_layer", args[0] if args else None)
            if _is_exl3_layer(getattr(source, "routed_experts", None)):
                return False
            return _original(klass, *args, **kwargs)

        functools.update_wrapper(can_replace_layer, original)
        can_replace_layer._exl3_patched = True
        cls.can_replace_layer = classmethod(can_replace_layer)

    def exl3_expert_modules(manager) -> tuple[str, ...]:
        names = getattr(manager, "_exl3_expert_modules", None)
        if names is None:
            names = tuple(name for name, module in manager.model.named_modules(remove_duplicate=False)
                          if _is_exl3_layer(getattr(module, "routed_experts", None)))
            manager._exl3_expert_modules = names
        return names

    for cls in managers:
        original = cls.__dict__.get("add_adapter")
        if original is None or getattr(original, "_exl3_patched", False):
            continue

        @functools.wraps(original)
        def add_adapter(self, adapter, *args, _original=original, **kwargs):
            experts = exl3_expert_modules(self)
            if experts:
                hits = sorted(key for key in getattr(adapter, "loras", {})
                              if any(key == name or key.startswith(name + ".") for name in experts))
                if hits:
                    raise ValueError(
                        f"LoRA adapter {adapter.id} has weights for EXL3 routed experts ({len(hits)} modules, e.g. "
                        f"{hits[0]}), which the EXL3 plugin cannot apply yet; serving it without them would silently "
                        "change what the adapter does. Adapters on attention, linear attention, shared experts and "
                        "dense MLPs of an EXL3 MoE model are supported (docs/lora.md).")
            return _original(self, adapter, *args, **kwargs)

        add_adapter._exl3_patched = True
        cls.add_adapter = add_adapter


def _embedding_quant_config_default(VocabParallelEmbedding) -> None:
    """An embedding built without a `quant_config` takes the EXL3 config it is built under.

    Most model files construct `VocabParallelEmbedding` without passing `quant_config`, so a quantized embedding is
    unreachable on them: a load error for a block-quantized table, and for a tied model a silently dense embedding
    beside a quantized head. `ParallelLMHead` goes through the same `__init__`. A model that preselects
    `quant_method`, or passes its own config, is left alone, as is any model not under an EXL3 config.
    """
    original = VocabParallelEmbedding.__init__
    if getattr(original, "_exl3_patched", False):
        return
    sig = inspect.signature(original)

    @functools.wraps(original)
    def __init__(self, *args, **kwargs):
        bound = sig.bind(self, *args, **kwargs)
        borrowed = _borrowed_tables.get()
        if borrowed and bound.arguments.get("quant_method") is None:
            from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

            if ("head" if isinstance(self, ParallelLMHead) else "embed") in borrowed:
                from .quantization.embedding import BorrowedTableMethod

                bound.arguments["quant_method"] = BorrowedTableMethod()
                return original(*bound.args, **bound.kwargs)
        if bound.arguments.get("quant_config") is None and bound.arguments.get("quant_method") is None:
            from vllm.config import get_current_vllm_config

            try:
                ambient = get_current_vllm_config().quant_config
            except Exception:
                ambient = None
            if _is_exl3(ambient):
                bound.arguments["quant_config"] = ambient
        return original(*bound.args, **bound.kwargs)

    __init__._exl3_patched = True
    VocabParallelEmbedding.__init__ = __init__


def _exl3_vocab_padding(VocabParallelEmbedding) -> None:
    """Under an EXL3 config at TP>1, pad every vocabulary so each rank's equal share is whole Hadamard blocks.

    vLLM pads a vocabulary to 64 and splits the result into equal shards, so a quantized head whose padded width does
    not split into 128-wide blocks per rank was refused at load (MuseGlimmer's 202048 rows are 1578.5 blocks, at any
    degree; Qwen3.5's 248320 at TP=8). Padding to `format.vocab_padding` instead keeps the shards on block boundaries;
    the last rank's slice then runs past the stored head, and `EXL3LMHeadMethod` fills that with zero blocks. Every
    vocabulary built under the config gets the same padding, quantized or not, so a tied embedding and the head it is
    served from always agree on the split. `EXL3LMHeadMethod.create_weights` still checks the shard, so a model whose
    head escapes this (its own `parallel_group`, say) refuses as before rather than cutting a block.
    """
    original = VocabParallelEmbedding.__init__
    if getattr(original, "_exl3_vocab_padded", False):
        return
    sig = inspect.signature(original)

    @functools.wraps(original)
    def __init__(self, *args, **kwargs):
        bound = sig.bind(self, *args, **kwargs)
        bound.apply_defaults()
        args = bound.arguments
        quant_config = args.get("quant_config")
        if not _is_exl3(quant_config):
            from vllm.config import get_current_vllm_config

            try:
                quant_config = get_current_vllm_config().quant_config
            except Exception:
                quant_config = None
        if _is_exl3(quant_config) and not args.get("disable_tp"):
            group = args.get("parallel_group")
            if group is not None:
                tp_size = group.world_size
            else:
                from vllm.distributed import get_tensor_model_parallel_world_size

                tp_size = get_tensor_model_parallel_world_size()
            from . import format

            args["padding_size"] = format.vocab_padding(args["padding_size"], tp_size)
        return original(*bound.args, **bound.kwargs)

    __init__._exl3_vocab_padded = True
    VocabParallelEmbedding.__init__ = __init__


def _fused_shard_loading(MergedColumnParallelLinear, QKVParallelLinear) -> None:
    """A fused QKV or gate_up checkpoint tensor reaches an EXL3 parameter whole, with the shard id it covers.

    The merged and QKV loaders narrow a fused tensor along an output dimension, or hand it whole only to
    `type(param) in (RowvLLMParameter, BasevLLMParameter)` -- never to a subclass. An EXL3 tensor has no output
    dimension in consistent units (trellis tile-granular on dim 1, svh element-granular on dim 0, suh not splittable),
    so the parameter splits it itself (`EXL3Parameter.load_merged_column_weight` / `load_qkv_weight`). Qwen3.5
    checkpoints do not load without this.
    """
    from .quantization.linear import EXL3Parameter

    merged = MergedColumnParallelLinear.weight_loader_v2
    if not getattr(merged, "_exl3_patched", False):
        @functools.wraps(merged)
        def merged_loader(self, param, loaded_weight, loaded_shard_id=None):
            if isinstance(param, EXL3Parameter) and (loaded_shard_id is None or isinstance(loaded_shard_id, tuple)):
                _validate_shard_id(self, loaded_shard_id, param)
                param.load_merged_column_weight(loaded_weight=loaded_weight, shard_id=loaded_shard_id)
                return
            return merged(self, param, loaded_weight, loaded_shard_id)

        merged_loader._exl3_patched = True
        MergedColumnParallelLinear.weight_loader_v2 = merged_loader

    qkv = QKVParallelLinear.weight_loader_v2
    if not getattr(qkv, "_exl3_patched", False):
        @functools.wraps(qkv)
        def qkv_loader(self, param, loaded_weight, loaded_shard_id=None):
            if isinstance(param, EXL3Parameter) and loaded_shard_id is None:
                _validate_shard_id(self, loaded_shard_id, param)
                param.load_qkv_weight(loaded_weight=loaded_weight, shard_id=loaded_shard_id)
                return
            return qkv(self, param, loaded_weight, loaded_shard_id)

        qkv_loader._exl3_patched = True
        QKVParallelLinear.weight_loader_v2 = qkv_loader


def _validate_shard_id(layer, shard_id, param) -> None:
    """vLLM's own shard-id check, as the running version spells it: v0.34 passes the parameter too, v0.32 does not."""
    validate = getattr(layer, "validate_shard_id", None)
    if validate is None:
        return
    if len(inspect.signature(validate).parameters) >= 2:
        validate(shard_id, param)
    else:
        validate(shard_id)


def _replicated_linear_loading(ReplicatedLinear) -> None:
    """An EXL3 parameter in a `ReplicatedLinear` loads through its own row loader, whole.

    `ReplicatedLinear` is the only linear layer with no `weight_loader_v2` branch: its v1 loader shape-checks and
    copies into preallocated data, which an EXL3 parameter does not have (it records what it is handed). Any quantized
    model reaching one -- the Transformers backend builds them -- failed to load. A replicated layer partitions
    nothing, so the tensor is stored whole on every rank.
    """
    from .quantization.linear import EXL3Parameter

    original = ReplicatedLinear.weight_loader
    if getattr(original, "_exl3_patched", False):
        return

    @functools.wraps(original)
    def weight_loader(self, param, loaded_weight: torch.Tensor):
        if isinstance(param, EXL3Parameter):
            if loaded_weight.dim() == 0:   # a scalar off disk, as AutoFP8 stores scales
                loaded_weight = loaded_weight.reshape(1)
            # Whole on every rank. Not through load_row_parallel_weight: the parameter takes tp_size from the TP group
            # whatever its layer does, so at TP=2 rank 1 sliced rows [k, 2k) of a k-row tensor and stored nothing
            # (HY4 Flash's q_a_proj); at TP=1 the two are the same call
            param.store(loaded_weight)
            return
        return original(self, param, loaded_weight)

    weight_loader._exl3_patched = True
    ReplicatedLinear.weight_loader = weight_loader


def _transformers_logit_multiplier(CausalMixin) -> None:
    """A model served through the Transformers backend that spells its logit multiplier `output_multiplier`
    (MuseGlimmer) gets it, applied before the soft cap.

    The backend reads only `logit_scale`, and its LogitsProcessor applies a scale after the cap, where such a model
    needs it before. Without this, every logprob and temperature-dependent choice is off, and greedy output changes
    too: the bench's Muse Transformers-backend entry on v0.34 flipped 28 of 106 argmaxes and its greedy continuation,
    bit-identical with this. The multiplier folds into the cap by the identity LogitsProcessor already expresses,
        tanh(z / (T/m)) * (T/m) * m  ==  T * tanh(z * m / T),
    which reduces to the backend's own behaviour when there is no multiplier. turboderp's Muse checkpoints quantize
    the vision adapter, which the native implementation builds as a plain nn.Linear, so this backend is the only way
    to serve them; only models under an EXL3 config are touched.
    """
    # vLLM 0.35 runs the model's own output head (#61276): a head that is not a pure scale or a pure cap, as Muse's
    # multiplier-then-cap is not, is applied by HF after a plain projection through `logits_processor`. Folding the
    # multiplier into that processor there applies it, and the cap, twice: KL 1.5 on the bench's Muse entry.
    if hasattr(CausalMixin, "_create_output_head"):
        return
    original = CausalMixin.__init__
    if getattr(original, "_exl3_patched", False):
        return

    @functools.wraps(original)
    def __init__(self, *args, **kwargs):
        original(self, *args, **kwargs)
        text_config = getattr(self, "text_config", None)
        processor = getattr(self, "logits_processor", None)
        multiplier = getattr(text_config, "output_multiplier", None)
        if processor is None or multiplier in (None, 1, 1.0) or getattr(text_config, "logit_scale", None) is not None:
            return
        from vllm.config import get_current_vllm_config

        try:
            ambient = get_current_vllm_config().quant_config
        except Exception:
            ambient = None
        if not _is_exl3(ambient):
            return
        from vllm.model_executor.layers.logits_processor import LogitsProcessor

        cap = getattr(text_config, "final_logit_softcapping", None)
        self.logits_processor = LogitsProcessor(
            text_config.vocab_size,
            scale=float(multiplier),
            soft_cap=None if cap is None else float(cap) / float(multiplier),
        )

    __init__._exl3_patched = True
    CausalMixin.__init__ = __init__


def _spark_exl3_names(Spark2_5ForCausalLM) -> None:
    """Spark-X2.6 (`Spark2_5ForCausalLM`, served by its maker's plugin) loads an EXL3 checkpoint under its names.

    exllamav3 stores the fused `q_k_v_proj` as the split `q_proj`, `k_proj`, `v_proj` it quantized
    (`exllamav3/architecture/spark2_5.py`); the plugin's loader maps only `gate_proj`/`up_proj` into `gate_up_proj`, so
    q/k/v found no parameter. Under an EXL3 config the instance's mapper also maps them, by shard id, into the plugin's
    own `QKVParallelLinear`; the class mapper, and so the reference checkpoint, is untouched. exllamav3's other rename,
    `model.embedding` -> `model.embed_tokens`, the EXL3 config undoes for any model (`_embedding_leaf_rename`). The head needs nothing: exllamav3 emits it untied
    (`tie_word_embeddings: false`), so the plugin builds a `ParallelLMHead` under the EXL3 config.
    """
    original = Spark2_5ForCausalLM.__init__
    if getattr(original, "_exl3_patched", False):
        return

    @functools.wraps(original)
    def __init__(self, *args, **kwargs):
        original(self, *args, **kwargs)
        vllm_config = kwargs.get("vllm_config")
        if vllm_config is None or not _is_exl3(getattr(vllm_config, "quant_config", None)):
            return
        from vllm.model_executor.models.utils import WeightsMapper

        self.hf_to_vllm_mapper = type(self).hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_stacked={".q_proj.": (".q_k_v_proj.", "q"), ".k_proj.": (".q_k_v_proj.", "k"),
                                 ".v_proj.": (".q_k_v_proj.", "v")},
        )

    __init__._exl3_patched = True
    Spark2_5ForCausalLM.__init__ = __init__



#: exllamav3's Engram tensors that stack what HY4 Flash's checkpoint keeps per hyper-connection stream or hash head
#: (`exllamav3/modules/ple.py`: alt keys concatenated, `branch_scales` stacked, all in index order), and the
#: per-part name each row block goes back to. Verified against tencent/Hy4-flash on layer 1: every block equals its
#: source tensor after the bf16 -> fp16 cast exllamav3 stores it in.
_HY4_ENGRAM_STACKED = {
    "branch_scales": "unified_per_hc_scales.{i}",
    "key_proj.weight": "key_projs.{i}.weight",
    "key_proj.bias": "key_projs.{i}.bias",
    "norm_key.weight": "norm_key.{i}.weight",
    "norm_query.weight": "norm_query.{i}.weight",
    "head_norm.weight": "lookup_per_head_norms.{i}.weight",
}


def _hy4_engram_unstack(weights, hc_mult: int):
    """The weight stream with each stacked Engram tensor replaced by its parts, under their checkpoint names."""
    for name, value in weights:
        head, sep, leaf = name.partition("engram_layer.")
        part = _HY4_ENGRAM_STACKED.get(leaf) if sep else None
        if part is None:
            yield name, value
            continue
        # head_norm stacks one row per hash head; the rest one row block per stream
        n = value.shape[0] if leaf == "head_norm.weight" else hc_mult
        if value.shape[0] % n:
            raise ValueError(f"EXL3 Engram tensor {name} of shape {tuple(value.shape)} does not split into {n}")
        for i, block in enumerate(value.reshape(n, value.shape[0] // n, *value.shape[1:]).unbind(0)):
            if leaf in ("branch_scales", "norm_key.weight", "norm_query.weight", "head_norm.weight"):
                block = block.reshape(value.shape[1:])
            yield f"{head}engram_layer.{part.format(i=i)}", block


_HY4_EXL3_EXPERT = None


def _hy4_exl3_experts(model, weights, loaded: set):
    """Load EXL3 routed-expert tensors the way HY4 Flash loads its own, and pass every other tensor on.

    HY4 Flash's expert branch matches only unquantized and ModelOpt suffixes (`.weight`, `.weight_packed`, `_scale`,
    `.input_scale`) and builds the target as `weight{suffix}`; an EXL3 expert tensor (`.trellis`, `.suh`, `.svh`,
    `.mcg`, `.mul1`) fell through to "Unknown Flash checkpoint weight". Same mapping, same `weight_loader` call and the
    same part record as that branch, with the EXL3 leaf as the parameter suffix (`EXL3MoEMethod` registers
    `w13_<leaf>` / `w2_<leaf>`)."""
    import re

    global _HY4_EXL3_EXPERT
    if _HY4_EXL3_EXPERT is None:
        _HY4_EXL3_EXPERT = re.compile(r"(.*)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(trellis|suh|svh|mcg|mul1)")
    mapping = {w: (p, e, s) for p, w, e, s in model.get_expert_mapping()}
    parameters = dict(model.named_parameters())
    for name, value in weights:
        m = _HY4_EXL3_EXPERT.fullmatch(name)
        if m is None:
            yield name, value
            continue
        prefix, expert_id, projection, leaf = m.groups()
        param_name, mapped_expert, shard = mapping[f"experts.{expert_id}.{projection}."]
        target = f"{prefix}.{param_name}{leaf}"
        if target not in parameters:
            raise ValueError(f"EXL3 expert tensor {name} has no parameter {target}")
        parameter = parameters[target]
        if parameter.weight_loader(parameter, value, target, shard_id=shard, expert_id=mapped_expert,
                                   return_success=True):
            model._record_part(target, (mapped_expert, shard))
            loaded.add(target)


def _hy4_flash_engram_names(HYV4FlashModel) -> None:
    """HY4 Flash loads an EXL3 checkpoint: exllamav3's Engram tensors and its routed experts.

    vLLM's `FlashEngram.load_weight` accepts the checkpoint's per-stream and per-head tensors and records each part
    it fills; exllamav3 stores them stacked (`_HY4_ENGRAM_STACKED`), which it refuses (`branch_scales`). Splitting
    happens in the weight stream, ahead of the model's own loop, so every part is recorded as from a reference
    checkpoint. Routed-expert tensors go through `_hy4_exl3_experts`. The n-gram table itself
    (`multi_head_embedding`, trellis-coded in an EXL3 checkpoint) is not this.
    """
    original_init = HYV4FlashModel.__init__
    if getattr(original_init, "_exl3_patched", False):
        return
    original_load = HYV4FlashModel.load_weights

    @functools.wraps(original_init)
    def __init__(self, *args, vllm_config=None, **kwargs):
        original_init(self, *args, vllm_config=vllm_config, **kwargs)
        self._exl3_engram_hc = (
            vllm_config.model_config.hf_text_config.hc_mult
            if vllm_config is not None and _is_exl3(getattr(vllm_config, "quant_config", None)) else None
        )
        if self._exl3_engram_hc:
            from . import hy4_engram

            hy4_engram.attach(self, vllm_config)

    @functools.wraps(original_load)
    def load_weights(self, weights):
        hc = getattr(self, "_exl3_engram_hc", None)
        if not hc:
            return original_load(self, weights)
        loaded: set[str] = set()
        # The tables stay on disk (hy4_engram): their parts are filled by staging, not by a checkpoint tensor.
        # Once per model: vLLM calls load_weights again for later shards, and a second record is a duplicate
        if not getattr(self, "_exl3_tables_recorded", False):
            for table in getattr(getattr(self, "engram_hash", None), "exl3_tables", None) or ():
                name = f"layers.{table.layer_id - 1}.engram_layer.multi_head_embedding.embedding.weight"
                self._record_part(name, None)
                loaded.add(name)
            self._exl3_tables_recorded = True
        rest = _hy4_exl3_experts(self, _hy4_engram_unstack(weights, hc), loaded)
        return original_load(self, rest) | loaded

    __init__._exl3_patched = True
    HYV4FlashModel.__init__ = __init__
    HYV4FlashModel.load_weights = load_weights


def _exl3_head_dtype(LogitsProcessor) -> None:
    """An EXL3 head honours a `head_dtype` other than the activations' with exllamav3's fp16 logits, cast late.

    vLLM refuses a head_dtype different from the model dtype for any quantized head, and HY4 Flash's config sets one
    (`enable_lm_head_fp32` surfaces as head_dtype float32). The EXL3 kernel accumulates in fp32 and writes fp16, and
    exllamav3 serves those (its HY4 Flash head is an fp16 `Linear` fed fp16). Fed the bf16 activations, `exl3_mm` casts
    its output to bf16 and three mantissa bits go before any cast to fp32, so the head is fed fp16 here. Through
    `_get_logits` the logits also cross the TP gather in fp16 and are cast once, after it: gathered in fp32 they were
    2 x 472 MiB of warmup's reservation peak on HY4 Flash at TP=2 (2026-11-26). Every other head goes to vLLM's own
    path, check included; `_apply_head`'s other callers still get head_dtype.
    """
    original_apply = LogitsProcessor._apply_head
    if getattr(original_apply, "_exl3_patched", False):
        return
    original_get = LogitsProcessor._get_logits
    from .quantization.lm_head import EXL3LMHeadMethod

    def exl3_cast(self, lm_head, hidden_states):
        head_dtype = getattr(self, "head_dtype", None)
        if (isinstance(getattr(lm_head, "quant_method", None), EXL3LMHeadMethod)
                and head_dtype is not None and head_dtype != hidden_states.dtype):
            return head_dtype
        return None

    def fp16_logits(lm_head, hidden_states, embedding_bias):
        bias = embedding_bias.half() if embedding_bias is not None else None
        return lm_head.quant_method.apply(lm_head, hidden_states.half(), bias=bias)

    @functools.wraps(original_apply)
    def _apply_head(self, lm_head, hidden_states, embedding_bias):
        head_dtype = exl3_cast(self, lm_head, hidden_states)
        if head_dtype is None:
            return original_apply(self, lm_head, hidden_states, embedding_bias)
        return fp16_logits(lm_head, hidden_states, embedding_bias).to(head_dtype)

    @functools.wraps(original_get)
    def _get_logits(self, hidden_states, lm_head, embedding_bias, skip_gather=False):
        head_dtype = exl3_cast(self, lm_head, hidden_states)
        if head_dtype is None:
            return original_get(self, hidden_states, lm_head, embedding_bias, skip_gather)
        logits = fp16_logits(lm_head, hidden_states, embedding_bias)
        if skip_gather:
            return logits.to(head_dtype)
        if lm_head.tp_size > 1:
            logits = self._gather_logits(logits)
        if logits is None:
            return None
        return logits[..., : self.org_vocab_size].to(head_dtype)

    _apply_head._exl3_patched = True
    LogitsProcessor._apply_head = _apply_head
    LogitsProcessor._get_logits = _get_logits
