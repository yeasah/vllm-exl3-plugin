"""omni: find the vllm-omni pipeline component an EXL3 text-encoder config came from."""
import json
import os
from types import SimpleNamespace

import pytest

from vllm_exl3_plugin import omni

EXL3 = {"quant_method": "exl3", "bits": 4.0, "head_bits": 6}
ARCH = ["Qwen3ForCausalLM"]


def _component(root, name, quant=EXL3, arch=ARCH):
    os.makedirs(root / name)
    cfg = {"architectures": arch}
    if quant is not None:
        cfg["quantization_config"] = quant
    (root / name / "config.json").write_text(json.dumps(cfg))


def _pipeline(root, components):
    index = {"_class_name": "ZImagePipeline", **{c: ["transformers", "Qwen3Model"] for c in components}}
    (root / "model_index.json").write_text(json.dumps(index))


def _hf(quant=EXL3, arch=ARCH):
    return SimpleNamespace(quantization_config=quant, architectures=arch)


def test_swap_siblings_are_ignored(tmp_path):
    # The serving layout: text_encoder a symlink to one of two undeclared siblings with the same config
    _component(tmp_path, "text_encoder_exl3")
    _component(tmp_path, "text_encoder_dense", quant=None)
    os.symlink("text_encoder_exl3", tmp_path / "text_encoder")
    _pipeline(tmp_path, ["text_encoder"])
    od = SimpleNamespace(model=str(tmp_path), revision=None)
    assert omni._component_dir(_hf(), od) == ("text_encoder", str(tmp_path / "text_encoder"))


def test_ambiguous_components_are_refused(tmp_path):
    _component(tmp_path, "text_encoder")
    _component(tmp_path, "text_encoder_2")
    _pipeline(tmp_path, ["text_encoder", "text_encoder_2"])
    with pytest.raises(ValueError, match="2 matching"):
        omni._component_dir(_hf(), SimpleNamespace(model=str(tmp_path), revision=None))


def test_no_match_is_refused(tmp_path):
    _component(tmp_path, "text_encoder", arch=["Qwen2ForCausalLM"])
    _pipeline(tmp_path, ["text_encoder"])
    with pytest.raises(ValueError, match="0 matching"):
        omni._component_dir(_hf(), SimpleNamespace(model=str(tmp_path), revision=None))


@pytest.mark.parametrize("quant", [None, {"quant_method": "fp8"}])
def test_non_exl3_components_are_left_to_vllm_omni(quant):
    assert omni.component_quant_config(_hf(quant=quant), SimpleNamespace(model="/nonexistent")) is None
