"""A speculative drafter is built under its own quantization config, named the way its draft model names modules.

Three failures from the 2026-12-21 spec sweep, each pinned here on stand-ins:

  - An unquantized drafter beside an EXL3 target took the target's embedding method (`no 'bq_q' tensor was loaded`),
    because the drafter's `VllmConfig` keeps the target's `quant_config` and the ambient embedding default reads it.
  - An EXL3 drafter's checkpoint names (`layers.0...`, `fc`, `encoder.fc`) never matched its runtime names
    (`model.layers.0...`, `model.fc`), so it was built dense: an OOM on Muse-Glimmer-30B-assistant.
  - An EXL3 drafter that borrows the target's embedding has none in its checkpoint, so on-load blockq must not be
    chosen for its placeholder.
"""
import json
import struct
import types
from unittest import mock

import pytest

from vllm_exl3_plugin import stock_compat
from vllm_exl3_plugin.quantization.config import EXL3Config


class _Exl3Config:
    def get_name(self):
        return "exl3"


class _OtherConfig:
    def get_name(self):
        return "fp8"


# --- the drafter's own config


def _loader(monkeypatch, draft_quant):
    """A stand-in loader recording the quant config it was handed, with the drafter's own config `draft_quant`."""
    from vllm.config import VllmConfig

    monkeypatch.setattr(VllmConfig, "get_quantization_config", staticmethod(lambda model_config, load_config: draft_quant))

    class Loader:
        def load_model(self, vllm_config, model_config):
            return vllm_config.quant_config

    stock_compat._drafter_own_quant_config(Loader)
    return Loader()


def _configs(target_quant, *, draft_model="drafter", draft_revision="main", runner_type="draft"):
    target = types.SimpleNamespace(model="target", revision="main", runner_type="generate")
    draft = types.SimpleNamespace(model=draft_model, revision=draft_revision, runner_type=runner_type)
    return types.SimpleNamespace(model_config=target, quant_config=target_quant, load_config=None), draft


@pytest.mark.parametrize("target_quant, draft_quant", [
    (_Exl3Config(), None),             # unquantized drafter, EXL3 target: the sweep's seven
    (_Exl3Config(), _Exl3Config()),    # EXL3 drafter: its own config, not the target's
    (_OtherConfig(), _Exl3Config()),   # EXL3 drafter beside another quantization
])
def test_a_drafter_from_its_own_checkpoint_is_built_under_its_own_config(monkeypatch, target_quant, draft_quant):
    vllm_config, draft = _configs(target_quant)
    assert _loader(monkeypatch, draft_quant).load_model(vllm_config, draft) is draft_quant
    assert vllm_config.quant_config is target_quant, "the target's config object is left alone"


@pytest.mark.parametrize("kwargs", [
    {"draft_model": "target"},           # an MTP head: the target's own checkpoint
    {"runner_type": "generate"},         # not a drafter
])
def test_the_targets_own_checkpoint_keeps_the_targets_config(monkeypatch, kwargs):
    target_quant = _Exl3Config()
    vllm_config, draft = _configs(target_quant, **kwargs)
    assert _loader(monkeypatch, None).load_model(vllm_config, draft) is target_quant


def test_the_target_is_the_speculative_configs_not_the_draft_vllm_configs(monkeypatch):
    """The gemma-4 speculator builds its draft VllmConfig over the drafter's own model config, keeping the target's
    quant config: a comparison with `vllm_config.model_config` would call the drafter the target."""
    vllm_config, draft = _configs(_Exl3Config())
    vllm_config.speculative_config = types.SimpleNamespace(target_model_config=vllm_config.model_config)
    vllm_config.model_config = draft
    assert _loader(monkeypatch, None).load_model(vllm_config, draft) is None


def test_another_revision_of_the_target_is_another_checkpoint(monkeypatch):
    vllm_config, draft = _configs(_Exl3Config(), draft_model="target", draft_revision="2.00bpw")
    assert _loader(monkeypatch, None).load_model(vllm_config, draft) is None


def test_other_quantizations_keep_vllms_behaviour(monkeypatch):
    target_quant = _OtherConfig()
    vllm_config, draft = _configs(target_quant)
    assert _loader(monkeypatch, _OtherConfig()).load_model(vllm_config, draft) is target_quant


# --- checkpoint names to runtime names


def _patched_map():
    """The patch over a stand-in `models.utils`, so the real one is left alone."""
    from vllm.model_executor.models.utils import WeightsMapper

    calls = []
    utils = types.SimpleNamespace(WeightsMapper=WeightsMapper,
                                  map_draft_quant_config=lambda *args: calls.append(args))
    stock_compat._exl3_draft_quant_names(utils)
    return utils.map_draft_quant_config, calls


def _dflash_mapper():
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Model

    return DFlashQwen3Model.hf_to_vllm_mapper


def _exl3(modules):
    cfg = EXL3Config(bits=4.0, head_bits=6)
    cfg.quantized_modules = set(modules)
    return cfg


def test_an_exl3_drafters_checkpoint_names_reach_its_runtime_names():
    """turboderp's Muse-Glimmer-30B-assistant: `encoder.fc`, unprefixed layers; the head builds `model.fc`."""
    map_draft, _ = _patched_map()
    cfg = _exl3({f"layers.0.self_attn.{p}_proj" for p in "qkvo"}
                | {f"layers.0.mlp.{p}_proj" for p in ("gate", "up", "down")} | {"encoder.fc"})
    map_draft(cfg, _dflash_mapper(), "model", 0, 1)
    assert cfg.is_quantized("model.layers.0.mlp.down_proj")
    assert cfg.is_quantized("model.fc")
    # Fused, as the draft model builds them: its own config never gets `packed_modules_mapping` from vLLM
    assert cfg.is_quantized("model.layers.0.self_attn.qkv_proj")
    assert cfg.is_quantized("model.layers.0.mlp.gate_up_proj")


def test_layer_ids_are_offset_without_cascading():
    map_draft, _ = _patched_map()
    cfg = _exl3({"layers.0.self_attn.q_proj", "layers.1.self_attn.q_proj", "fc"})
    map_draft(cfg, _dflash_mapper(), "model", 1, 2)
    assert cfg.quantized_modules == {"model.layers.1.self_attn.q_proj", "model.layers.2.self_attn.q_proj", "model.fc"}


def test_other_quantizations_go_to_vllms_mapping():
    map_draft, calls = _patched_map()
    other = _OtherConfig()
    map_draft(other, None, "model", 0, 1)
    assert calls == [(other, None, "model", 0, 1)]


# --- a drafter with no embedding of its own


def _single_file(tmp_path, names):
    header, offset = {}, 0
    for name in names:
        header[name] = {"dtype": "F16", "shape": [2], "data_offsets": [offset, offset + 4]}
        offset += 4
    blob = json.dumps(header).encode()
    (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", len(blob)) + blob + b"\0" * offset)


def _config_over(tmp_path, names):
    cfg = EXL3Config(bits=4.0, head_bits=6)
    cfg.tie_word_embeddings = False
    cfg._hidden_size = 4096
    _single_file(tmp_path, names)
    with mock.patch("vllm.transformers_utils.repo_utils.get_hf_file_to_dict", return_value=None):
        cfg._load_index_modules(str(tmp_path), None)
    return cfg


_DFLASH = ["layers.0.self_attn.q_proj.trellis", "layers.0.self_attn.q_proj.suh", "fc.trellis", "fc.suh", "norm.weight"]


def test_a_drafter_with_no_embedding_builds_an_unquantized_placeholder(tmp_path):
    from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

    cfg = _config_over(tmp_path, _DFLASH)
    assert cfg.get_quant_method(mock.Mock(spec=VocabParallelEmbedding), "model.embed_tokens") is None


def test_a_dense_embedding_is_still_encoded_on_load(tmp_path):
    """The control: the same checkpoint with its own dense table still takes on-load blockq."""
    from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

    from vllm_exl3_plugin.quantization.embedding import EXL3BlockQEmbeddingMethod

    cfg = _config_over(tmp_path, _DFLASH + ["embed_tokens.weight"])
    method = cfg.get_quant_method(mock.Mock(spec=VocabParallelEmbedding), "model.embed_tokens")
    assert isinstance(method, EXL3BlockQEmbeddingMethod)


# --- tables the drafter borrows from the target


def test_the_tables_a_drafter_lacks_are_read_from_its_tensor_names(tmp_path):
    with mock.patch("vllm.transformers_utils.repo_utils.get_hf_file_to_dict", return_value=None):
        _single_file(tmp_path, _DFLASH)
        model = types.SimpleNamespace(model=str(tmp_path), revision=None)
        assert stock_compat._absent_tables(model) == {"embed", "head"}
        _single_file(tmp_path, _DFLASH + ["model.embed_tokens.weight", "lm_head.weight"])
        assert stock_compat._absent_tables(model) == frozenset()
        _single_file(tmp_path, [])
        assert stock_compat._absent_tables(model) == frozenset(), "unreadable names claim nothing"


def _tables(monkeypatch):
    """Stand-in embedding and head classes under the patched constructor."""
    from vllm.model_executor.layers import vocab_parallel_embedding

    class Embedding:
        def __init__(self, num_embeddings, embedding_dim, params_dtype=None, org_num_embeddings=None,
                     padding_size=64, quant_config=None, prefix="", *, disable_tp=False, quant_method=None):
            self.quant_config, self.quant_method = quant_config, quant_method

    class Head(Embedding):
        pass

    monkeypatch.setattr(vocab_parallel_embedding, "ParallelLMHead", Head)
    stock_compat._embedding_quant_config_default(Embedding)
    return Embedding, Head


@pytest.mark.parametrize("borrowed, embed_borrowed, head_borrowed", [
    ({"embed", "head"}, True, True),
    ({"head"}, False, True),
    (set(), False, False),
])
def test_only_a_table_the_drafter_lacks_gets_the_placeholder(monkeypatch, borrowed, embed_borrowed, head_borrowed):
    import vllm.config

    from vllm_exl3_plugin.quantization.embedding import BorrowedTableMethod

    monkeypatch.setattr(vllm.config, "get_current_vllm_config", lambda: types.SimpleNamespace(quant_config=None))
    Embedding, Head = _tables(monkeypatch)
    token = stock_compat._borrowed_tables.set(frozenset(borrowed))
    try:
        embed, head = Embedding(100, 8), Head(100, 8, quant_config=_Exl3Config())
    finally:
        stock_compat._borrowed_tables.reset(token)
    assert isinstance(embed.quant_method, BorrowedTableMethod) == embed_borrowed
    assert isinstance(head.quant_method, BorrowedTableMethod) == head_borrowed


def test_a_borrowed_table_allocates_nothing_and_refuses_to_compute():
    import torch

    from vllm_exl3_plugin.quantization.embedding import BorrowedTableMethod

    layer, method = torch.nn.Module(), BorrowedTableMethod()
    method.create_weights(layer, 5120, [248320], 5120, 248320, torch.bfloat16)
    assert layer.weight.numel() == 0
    with pytest.raises(RuntimeError, match="never shared"):
        method.embedding(layer, torch.zeros(1, dtype=torch.long))
    with pytest.raises(RuntimeError, match="never shared"):
        method.apply(layer, torch.zeros(1, 5120))


def test_a_head_tied_to_a_real_embedding_is_not_borrowed():
    """Gemma-4's assistant ships its embedding and ties the head to it at init."""
    import torch
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    from vllm_exl3_plugin.quantization.embedding import BorrowedTableMethod

    head, embed = torch.nn.Module(), torch.nn.Module()
    head.quant_method = BorrowedTableMethod()
    head.quant_method.create_weights(head, 8, [100], 8, 100, torch.float32)
    embed.quant_method = UnquantizedEmbeddingMethod()
    embed.weight = torch.nn.Parameter(torch.randn(100, 8), requires_grad=False)
    head.quant_method.tie_weights(head, embed)
    assert isinstance(head.quant_method, UnquantizedEmbeddingMethod) and head.weight is embed.weight
