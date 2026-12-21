"""The vital vLLM fixes as plugin monkeypatches (stock_compat), on stand-ins for the vLLM classes they patch: each
acts for EXL3 only and hands everything else to vLLM's own code, untouched."""
import types

import pytest
import torch

from vllm_exl3_plugin import plugin, stock_compat
from vllm_exl3_plugin.quantization.linear import EXL3Parameter


class _Exl3Config:
    def get_name(self):
        return "exl3"


class _OtherConfig:
    def get_name(self):
        return "fp8"


def _embedding_class():
    class Embedding:
        def __init__(self, num_embeddings, embedding_dim, params_dtype=None, org_num_embeddings=None,
                     padding_size=64, quant_config=None, prefix="", *, disable_tp=False, quant_method=None):
            self.quant_config, self.quant_method = quant_config, quant_method

    stock_compat._embedding_quant_config_default(Embedding)
    return Embedding


@pytest.mark.parametrize("ambient, wanted", [(_Exl3Config(), "exl3"), (_OtherConfig(), None), (None, None)])
def test_embedding_takes_the_ambient_config_only_under_exl3(monkeypatch, ambient, wanted):
    import vllm.config

    monkeypatch.setattr(vllm.config, "get_current_vllm_config", lambda: types.SimpleNamespace(quant_config=ambient))
    e = _embedding_class()(100, 8, prefix="model.embed_tokens")
    assert (e.quant_config.get_name() if e.quant_config else None) == wanted


def test_embedding_keeps_what_the_model_passed(monkeypatch):
    import vllm.config

    monkeypatch.setattr(vllm.config, "get_current_vllm_config", lambda: types.SimpleNamespace(quant_config=_Exl3Config()))
    Embedding = _embedding_class()
    own = _OtherConfig()
    assert Embedding(100, 8, quant_config=own).quant_config is own
    assert Embedding(100, 8, 64, quant_method=object()).quant_config is None, "a preselected method wins"


def _padded_embedding_class():
    class Embedding:
        def __init__(self, num_embeddings, embedding_dim, params_dtype=None, org_num_embeddings=None,
                     padding_size=64, quant_config=None, prefix="", *, disable_tp=False, quant_method=None,
                     parallel_group=None):
            self.padding_size = padding_size

    stock_compat._embedding_quant_config_default(Embedding)
    stock_compat._exl3_vocab_padding(Embedding)
    return Embedding


@pytest.mark.parametrize("ambient, tp_size, kwargs, wanted", [
    (_Exl3Config(), 2, {}, 256),                                   # each rank's share is whole 128-wide blocks
    (_Exl3Config(), 8, {}, 1024),
    (_Exl3Config(), 4, {"padding_size": 96}, 1536),                # a model's own padding is kept, as a factor
    (_Exl3Config(), 1, {}, 64),
    (_Exl3Config(), 2, {"disable_tp": True}, 64),                  # replicated: nothing splits
    (_Exl3Config(), 2, {"parallel_group": types.SimpleNamespace(world_size=4)}, 512),
    (_OtherConfig(), 2, {}, 64),
    (None, 2, {}, 64),
])
def test_vocab_padding_keeps_shards_on_hadamard_blocks_only_under_exl3(monkeypatch, ambient, tp_size, kwargs, wanted):
    import vllm.config
    import vllm.distributed

    monkeypatch.setattr(vllm.config, "get_current_vllm_config", lambda: types.SimpleNamespace(quant_config=ambient))
    monkeypatch.setattr(vllm.distributed, "get_tensor_model_parallel_world_size", lambda: tp_size)
    assert _padded_embedding_class()(202048, 8, **kwargs).padding_size == wanted


def test_vocab_padding_follows_a_config_the_model_passed(monkeypatch):
    import vllm.config
    import vllm.distributed

    monkeypatch.setattr(vllm.config, "get_current_vllm_config", lambda: types.SimpleNamespace(quant_config=None))
    monkeypatch.setattr(vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 2)
    assert _padded_embedding_class()(202048, 8, quant_config=_Exl3Config()).padding_size == 256


def _param():
    # built without __init__, which asks for the TP rank: the patches only test the type
    return EXL3Parameter.__new__(EXL3Parameter)


class _Merged:
    calls: list

    def validate_shard_id(self, shard_id, param):
        pass

    def weight_loader_v2(self, param, loaded_weight, loaded_shard_id=None):
        self.calls.append(("vllm", loaded_shard_id))


class _Qkv(_Merged):
    pass


def test_fused_shards_reach_an_exl3_parameter_whole(monkeypatch):
    stock_compat._fused_shard_loading(_Merged, _Qkv)
    seen = []
    monkeypatch.setattr(EXL3Parameter, "load_merged_column_weight", lambda self, loaded_weight, **kw: seen.append(kw))
    monkeypatch.setattr(EXL3Parameter, "load_qkv_weight", lambda self, loaded_weight, **kw: seen.append(kw))
    m, q = _Merged(), _Qkv()
    m.calls, q.calls = [], []
    t = torch.zeros(4)
    m.weight_loader_v2(_param(), t, (0, 1))
    m.weight_loader_v2(_param(), t, None)
    q.weight_loader_v2(_param(), t, None)
    assert seen == [{"shard_id": (0, 1)}, {"shard_id": None}, {"shard_id": None}]
    m.weight_loader_v2(_param(), t, 1)                       # one shard: vLLM's own path narrows nothing here
    q.weight_loader_v2(_param(), t, "k")
    m.weight_loader_v2(torch.nn.Parameter(t), t, None)       # not EXL3: vLLM's
    assert m.calls == [("vllm", 1), ("vllm", None)] and q.calls == [("vllm", "k")]


def test_replicated_linear_hands_an_exl3_parameter_the_whole_tensor(monkeypatch):
    class Replicated:
        def weight_loader(self, param, loaded_weight):
            self.v1 = loaded_weight

    stock_compat._replicated_linear_loading(Replicated)
    seen = []
    # stored whole: not through load_row_parallel_weight, which slices by tp_rank (test_validate_tp.py, rank 1)
    monkeypatch.setattr(EXL3Parameter, "store", lambda self, loaded_weight, shard_id=0: seen.append(loaded_weight))
    r = Replicated()
    r.weight_loader(_param(), torch.tensor(3.0))
    assert seen[0].shape == (1,), "a scalar off disk is given a dimension"
    plain = torch.ones(2)
    r.weight_loader(torch.nn.Parameter(torch.zeros(2)), plain)
    assert r.v1 is plain


def test_patches_wrap_once():
    class Replicated:
        def weight_loader(self, param, loaded_weight):
            pass

    stock_compat._replicated_linear_loading(Replicated)
    first = Replicated.weight_loader
    stock_compat._replicated_linear_loading(Replicated)
    assert Replicated.weight_loader is first
    Embedding = _padded_embedding_class()
    first = Embedding.__init__
    stock_compat._embedding_quant_config_default(Embedding)
    stock_compat._exl3_vocab_padding(Embedding)
    assert Embedding.__init__ is first


def test_fused_shards_check_the_shard_id_as_the_running_vllm_spells_it(monkeypatch):
    """v0.32's validate_shard_id takes the shard id alone, v0.34's the parameter too; calling the new form on the
    old one broke every fused EXL3 load on the 0.32 fork."""
    class Old(_Merged):
        def validate_shard_id(self, shard_id):
            self.validated = shard_id

    class New(_Merged):
        def validate_shard_id(self, shard_id, param):
            self.validated = (shard_id, type(param).__name__)

    class Qkv(_Merged):
        pass

    monkeypatch.setattr(EXL3Parameter, "load_merged_column_weight", lambda self, loaded_weight, **kw: None)
    for cls, want in ((Old, (0, 1)), (New, ((0, 1), "EXL3Parameter"))):
        stock_compat._fused_shard_loading(cls, Qkv)
        layer = cls()
        layer.calls = []
        layer.weight_loader_v2(_param(), torch.zeros(4), (0, 1))
        assert layer.validated == want


def test_importing_exllamav3_under_the_plugin_leaves_the_allocator_alone(monkeypatch):
    """The lazy `import exllamav3` in the MoE path used to switch on expandable segments mid-process."""
    import importlib
    import sys

    monkeypatch.delenv("EXL3_EXPANDABLE_SEGMENTS", raising=False)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    plugin._leave_allocator_alone()
    import os

    assert os.environ["EXL3_EXPANDABLE_SEGMENTS"] == "0"
    calls = []
    monkeypatch.setattr(torch._C, "_accelerator_setAllocatorSettings", lambda s: calls.append(s), raising=False)
    sys.modules.pop("exllamav3", None)
    importlib.import_module("exllamav3")
    assert calls == [], "exllamav3 changed the allocator settings"
    monkeypatch.setenv("EXL3_EXPANDABLE_SEGMENTS", "1")
    sys.modules.pop("exllamav3", None)
    importlib.import_module("exllamav3")
    assert calls == ["expandable_segments:True"], "the probe must see exllamav3's setter when it is allowed"


def test_transformers_backend_takes_an_output_multiplier_before_the_cap(monkeypatch):
    """MuseGlimmer spells its logit multiplier output_multiplier, which the backend's processor never applies, and
    applies a scale only after the cap; under an EXL3 config it is folded into the cap instead."""
    import vllm.config
    import vllm.model_executor.layers.logits_processor as lp

    class LogitsProcessor:   # vLLM's reads the current config when built; the arithmetic is what is tested
        def __init__(self, vocab_size, scale=1.0, soft_cap=None):
            self.scale, self.soft_cap = scale, soft_cap

    monkeypatch.setattr(lp, "LogitsProcessor", LogitsProcessor)

    class Causal:
        def __init__(self, text_config):
            self.text_config = text_config
            self.logits_processor = LogitsProcessor(text_config.vocab_size, scale=1.0,
                                                    soft_cap=text_config.final_logit_softcapping)

    stock_compat._transformers_logit_multiplier(Causal)
    muse = types.SimpleNamespace(vocab_size=8, output_multiplier=0.5, final_logit_softcapping=30.0)
    monkeypatch.setattr(vllm.config, "get_current_vllm_config", lambda: types.SimpleNamespace(quant_config=_Exl3Config()))
    c = Causal(muse)
    z = torch.linspace(-80, 80, 9)
    want = 30.0 * torch.tanh(z * 0.5 / 30.0)
    got = torch.tanh(z / c.logits_processor.soft_cap) * c.logits_processor.soft_cap * c.logits_processor.scale
    assert torch.allclose(got, want)
    monkeypatch.setattr(vllm.config, "get_current_vllm_config", lambda: types.SimpleNamespace(quant_config=_OtherConfig()))
    assert Causal(muse).logits_processor.scale == 1.0, "only under EXL3"
    plain = types.SimpleNamespace(vocab_size=8, final_logit_softcapping=30.0)
    monkeypatch.setattr(vllm.config, "get_current_vllm_config", lambda: types.SimpleNamespace(quant_config=_Exl3Config()))
    assert Causal(plain).logits_processor.soft_cap == 30.0, "no multiplier, nothing changes"




def _map(mapper, name):
    """(name, shard id), from whichever of WeightsMapper's two spellings the running vLLM has."""
    with_shard = getattr(mapper, "_map_name_with_shard", None)
    return with_shard(name) if with_shard is not None else mapper._map_name(name)


def test_embedding_routes_follow_the_models_module_name():
    """exllamav3 names the embedding `embed_tokens` whatever the model calls it; the config's routes (dense, the
    on-load blockq source, a stored blockq or trellis table) end on the module the model built -- Spark-X2.6's
    `model.embedding` -- and are left alone where the names agree."""
    import types

    from vllm.model_executor.models.utils import WeightsMapper

    from vllm_exl3_plugin.quantization.config import EXL3Config

    def mapped(embed_prefix, routes, name):
        cfg = types.SimpleNamespace(embed_prefix=embed_prefix, _EMBED_LEAVES=EXL3Config._EMBED_LEAVES)
        m = EXL3Config._embedding_leaf_rename(cfg, WeightsMapper(orig_to_new_suffix=routes))
        return _map(m, name)[0]

    onload = {".embed_tokens.weight": ".embed_tokens.bq_src"}
    assert mapped("model.embedding", onload, "model.embed_tokens.weight") == "model.embedding.bq_src"
    assert mapped("model.embedding", {}, "model.embed_tokens.weight") == "model.embedding.weight"
    assert mapped("model.embedding", {}, "model.embed_tokens.bq_q") == "model.embedding.bq_q"
    assert mapped("model.embedding", {}, "model.layers.0.mlp.up_proj.trellis") == "model.layers.0.mlp.up_proj.trellis"
    assert mapped("model.embed_tokens", onload, "model.embed_tokens.weight") == "model.embed_tokens.bq_src"


def test_spark_exl3_names_map_split_qkv_onto_the_fused_projection():
    """Spark-X2.6 under its maker's plugin: an EXL3 checkpoint's split q/k/v land on the fused `q_k_v_proj` by shard
    id; the reference checkpoint's names, and any model not under an EXL3 config, are left as the plugin maps them."""
    import types

    from vllm.model_executor.models.utils import WeightsMapper

    class Spark:
        hf_to_vllm_mapper = WeightsMapper(orig_to_new_stacked={".gate_proj": (".gate_up_proj", 0)})

        def __init__(self, *, vllm_config, prefix=""):
            pass

    stock_compat._spark_exl3_names(Spark)
    exl3 = types.SimpleNamespace(get_name=lambda: "exl3")
    m = Spark(vllm_config=types.SimpleNamespace(quant_config=exl3)).hf_to_vllm_mapper
    assert _map(m, "model.layers.3.self_attn.k_proj.trellis") == ("model.layers.3.self_attn.q_k_v_proj.trellis", "k")
    assert _map(m, "model.layers.3.self_attn.q_k_v_proj.weight") == ("model.layers.3.self_attn.q_k_v_proj.weight", None)
    assert _map(m, "model.layers.3.mlp.gate_proj.trellis")[1] == 0
    plain = Spark(vllm_config=types.SimpleNamespace(quant_config=None))
    assert plain.hf_to_vllm_mapper is Spark.hf_to_vllm_mapper


def _loader_over(folder, files):
    """A stand-in for DefaultModelLoader whose _prepare_weights returns `files` (vLLM's glob) from `folder`."""
    class Loader:
        def _prepare_weights(self, *args, **kwargs):
            return str(folder), [str(folder / f) for f in files], True, "model.safetensors.index.json"
    stock_compat._exl3_sidecar_safetensors(Loader)
    return Loader()


def _checkpoint(folder, quant_method, index):
    import json

    (folder / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": quant_method}}))
    if index:
        (folder / "model.safetensors.index.json").write_text("{}")


def test_an_index_less_exl3_checkpoint_loads_only_its_model_shards(tmp_path):
    # turboderp's Qwen3.8-27B SCP_2.20bpw: one model.safetensors and the calibration trace, no index; vLLM loaded both
    _checkpoint(tmp_path, "exl3", index=False)
    files = ["model.safetensors", "cal_trace.safetensors", "ngram_embedding.safetensors", "mtp3.safetensors"]
    _, got, _, _ = _loader_over(tmp_path, files)._prepare_weights()
    assert [p.rsplit("/", 1)[1] for p in got] == ["model.safetensors"]
    shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "cal_trace.safetensors"]
    _, got, _, _ = _loader_over(tmp_path, shards)._prepare_weights()
    assert [p.rsplit("/", 1)[1] for p in got] == shards[:2]


@pytest.mark.parametrize("quant_method,index,files", [
    ("exl3", True, ["model.safetensors", "cal_trace.safetensors"]),   # an index decides, as vLLM already makes it
    ("fp8", False, ["model.safetensors", "cal_trace.safetensors"]),   # not EXL3: untouched
    ("exl3", False, ["weights.safetensors"]),                         # nothing named like shards: vLLM's list stands
])
def test_the_sidecar_filter_leaves_everything_else_alone(tmp_path, quant_method, index, files):
    _checkpoint(tmp_path, quant_method, index)
    _, got, _, _ = _loader_over(tmp_path, files)._prepare_weights()
    assert [p.rsplit("/", 1)[1] for p in got] == files


def _weights_over(tensors, quantization="exl3"):
    """A stand-in for DefaultModelLoader whose get_all_weights yields `tensors` for a model of `quantization`."""
    class Loader:
        def get_all_weights(self, model_config, model):
            yield from tensors.items()
    stock_compat._exl3_unset_key_tensors(Loader)
    return list(Loader().get_all_weights(types.SimpleNamespace(quantization=quantization), None))


@pytest.fixture
def no_dropped_constants(monkeypatch):
    from vllm_exl3_plugin import format
    monkeypatch.setattr(format, "dropped_unset_key_constants", set())
    return format


def test_a_constant_unset_key_tensor_is_dropped_and_its_constant_kept(no_dropped_constants):
    # turboderp's Mistral-Small-4 (exllamav3 1.4.0): interm_div's routing-side scale under `mlp.None`
    got = _weights_over({"language_model.model.layers.0.mlp.None": torch.full((128,), 128.0, dtype=torch.bfloat16),
                         "language_model.model.layers.0.mlp.gate.weight": torch.zeros(128, 8)})
    assert [n for n, _ in got] == ["language_model.model.layers.0.mlp.gate.weight"]
    assert no_dropped_constants.dropped_unset_key_constants == {128.0}
    no_dropped_constants.check_interm_divisor(128.0)


def test_a_dropped_constant_the_measurement_disagrees_with_refuses_the_load(no_dropped_constants):
    _weights_over({"layers.0.mlp.None": torch.full((128,), 128.0)})
    with pytest.raises(no_dropped_constants.EXL3FormatError, match="must agree"):
        no_dropped_constants.check_interm_divisor(64.0)


def test_a_varying_unset_key_tensor_is_refused_not_dropped(no_dropped_constants):
    with pytest.raises(no_dropped_constants.EXL3FormatError, match="not a constant"):
        _weights_over({"layers.0.mlp.None": torch.arange(128.0)})


def test_unset_key_tensors_of_other_quantizations_pass_through(no_dropped_constants):
    got = _weights_over({"layers.0.mlp.None": torch.arange(4.0)}, quantization="fp8")
    assert [n for n, _ in got] == ["layers.0.mlp.None"]
    no_dropped_constants.check_interm_divisor(1.0)   # nothing dropped, nothing to hold it to


@pytest.mark.parametrize("modules,tied,quantized", [
    ({"lm_head"}, False, True),
    ({"language_model.lm_head"}, False, True),             # Mistral-Small-4: nested under the multimodal wrapper
    ({"mtp.layers.0.lm_head", "model.norm"}, False, False),  # a drafter's head is not the model's
    ({"language_model.lm_head"}, True, False),             # tied: vLLM skips lm_head.*, the embedding serves it
])
def test_the_output_head_is_found_flat_or_one_wrapper_down(modules, tied, quantized):
    from vllm_exl3_plugin.quantization.config import EXL3Config

    cfg = object.__new__(EXL3Config)
    cfg.quantized_modules, cfg.tensor_storage, cfg.tie_word_embeddings, cfg.head_bits = modules, None, tied, None
    assert cfg.head_is_quantized() is quantized
    assert cfg._head_storage_exists() is ("lm_head" in modules or "language_model.lm_head" in modules)


def _model_config_over(monkeypatch, config_json, params_json=True):
    """A stand-in ModelConfig whose original __post_init__ records what it was handed, over a checkpoint whose
    config.json is `config_json` and which does (or does not) ship params.json."""
    from vllm.transformers_utils import repo_utils

    monkeypatch.setattr(repo_utils, "get_hf_file_to_dict", lambda name, model, revision: config_json)
    monkeypatch.setattr(repo_utils, "file_or_path_exists", lambda model, name, revision: params_json)

    class ModelConfig:
        def __init__(self, **kw):
            self.model, self.revision = "m", None
            self.config_format, self.tokenizer_mode, self.hf_overrides = "auto", "auto", {}
            self.__dict__.update(kw)
            self.__post_init__()

        def __post_init__(self):
            self.seen = (self.config_format, self.tokenizer_mode, self.hf_overrides)
    stock_compat._mistral4_config_format(ModelConfig)
    return ModelConfig


_MS4 = {"quantization_config": {"quant_method": "exl3", "bits": 3.03}, "text_config": {"model_type": "mistral4"}}


def test_an_exl3_mistral4_reads_params_json_with_its_exl3_quant_config(monkeypatch):
    fmt, tok, over = _model_config_over(monkeypatch, _MS4)().seen
    assert (fmt, tok) == ("mistral", "mistral")
    assert over["quantization_config"]["quant_method"] == "exl3"
    assert over["text_config"]["quantization_config"]["quant_method"] == "exl3"


def test_the_users_choices_and_overrides_stand(monkeypatch):
    cfg = _model_config_over(monkeypatch, _MS4)(tokenizer_mode="hf", hf_overrides={"max_position_embeddings": 4096})
    fmt, tok, over = cfg.seen
    assert (fmt, tok) == ("mistral", "hf")
    assert over["max_position_embeddings"] == 4096 and over["quantization_config"]["quant_method"] == "exl3"
    assert _model_config_over(monkeypatch, _MS4)(config_format="hf").seen[0] == "hf"   # an explicit format is kept


@pytest.mark.parametrize("config_json,params_json", [
    ({**_MS4, "quantization_config": {"quant_method": "fp8"}}, True),   # not EXL3
    ({**_MS4, "text_config": {"model_type": "mistral"}}, True),         # Mistral-Small-3.x: vLLM serves it as is
    (_MS4, False),                                                     # no params.json to read
])
def test_other_checkpoints_keep_vllms_detection(monkeypatch, config_json, params_json):
    assert _model_config_over(monkeypatch, config_json, params_json)().seen == ("auto", "auto", {})


def test_an_hf_format_drafter_beside_a_switched_target_keeps_its_own_format(monkeypatch):
    """The draft ModelConfig inherits the target's config_format; RedHatAI's DFlash and DSpark heads have no
    params.json, so the `mistral` the switch gave the target must not reach them."""
    monkeypatch.setattr(stock_compat, "_mistral4_switched", False)
    ModelConfig = _model_config_over(monkeypatch, _MS4)
    ModelConfig()   # the target, switched
    from vllm.transformers_utils import repo_utils

    monkeypatch.setattr(repo_utils, "get_hf_file_to_dict", lambda name, model, revision: {"architectures": ["DFlash"]})
    monkeypatch.setattr(repo_utils, "file_or_path_exists", lambda model, name, revision: False)
    assert ModelConfig(runner="draft", config_format="mistral").seen[0] == "auto"
    assert ModelConfig(config_format="mistral").seen[0] == "mistral", "only a drafter"


def test_a_drafter_keeps_mistral_format_unless_the_switch_fired(monkeypatch):
    monkeypatch.setattr(stock_compat, "_mistral4_switched", False)
    ModelConfig = _model_config_over(monkeypatch, {"architectures": ["DFlash"]}, params_json=False)
    assert ModelConfig(runner="draft", config_format="mistral").seen[0] == "mistral"
