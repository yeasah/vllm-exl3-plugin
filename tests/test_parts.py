import pytest

from vllm_exl3_plugin import format
from vllm_exl3_plugin.parts import Part, part_of, parts_of

P = Part


@pytest.mark.parametrize("name, part", [
    # routed experts, per expert and fused; never shared ones, never a router's bias
    ("model.layers.3.mlp.experts.7.down_proj.trellis", P.EXPERTS),
    ("model.language_model.layers.3.mlp.experts.gate_up_proj", P.EXPERTS),
    ("model.language_model.layers.3.experts.down_proj", P.EXPERTS),                 # gemma-4
    ("model.llm.layers.3.mlp.experts.w1_weight", P.EXPERTS),                        # Inkling
    ("model.layers.3.mlp.shared_experts.up_proj.trellis", P.OTHER),
    ("model.layers.3.mlp.shared_expert.up_proj.weight", P.OTHER),
    ("model.layers.3.mlp.experts.e_score_correction_bias", P.OTHER),
    # drafters, experts and all
    ("mtp.layers.0.mlp.experts.3.gate_proj.trellis", P.DRAFTER),
    ("model.dfly_layers.0.self_attn.q_b_proj.trellis", P.DRAFTER),
    ("model.dfly_layers.mtp_fusion.eh_proj.trellis", P.DRAFTER),
    ("model.layers.0.mtp_fusion.weight", P.OTHER),
    # vision
    ("vit.layers.0.self_attn.q_proj.trellis", P.VISION),
    ("model.visual.blocks.0.attn.qkv.weight", P.VISION),
    ("model.vision_tower.encoder.layers.0.mlp.fc1.weight", P.VISION),
    ("model.embed_vision.embedding_projection.weight", P.VISION),
    ("model.vision_projection.trellis", P.VISION),
    ("model.layers.0.mlp.vitals.weight", P.OTHER),
    ("model.multi_modal_projector.linear_1.weight", P.VISION),
    ("vision_model.encoder.layers.0.self_attn.q_proj.weight", P.VISION),
    ("model.layers.0.mlp.vision_expert_query_key_value.weight", P.OTHER),          # CogVLM: decoder weights
    # audio
    ("model.audio_tower.layers.0.self_attn.q_proj.weight", P.AUDIO),
    ("model.embed_audio.embedding_projection.weight", P.AUDIO),
    ("model.embed_tokens_extend.audio_embed.audio_projection.speech.0.weight", P.AUDIO),
    ("whisper_encoder.layers.0.fc1.weight", P.AUDIO),
    # n-gram tables, not the projections around them
    ("model.layers.1.engram_layer.multi_head_embedding.embedding.trellis", P.ENGRAM),
    ("model.layers.1.engram_layer.multi_head_embedding.embedding.weight", P.ENGRAM),
    ("model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_7.weight", P.ENGRAM),
    ("model.layers.1.engram_layer.key_proj.weight", P.OTHER),
    ("model.language_model.layers.2.ple.value_proj.weight", P.OTHER),
    # embedding and head kept apart
    ("model.embed_tokens.trellis", P.EMBED),
    ("model.language_model.embed_tokens.weight", P.EMBED),
    ("model.embedding.weight", P.EMBED),                                            # Spark-X2.6
    ("lm_head.trellis", P.HEAD),
    ("lm_head.weight", P.HEAD),
    ("model.layers.0.self_attn.o_proj.trellis", P.OTHER),
    # module keys, without a tensor suffix
    ("lm_head", P.HEAD),
    ("model.vision_projection", P.VISION),
    ("mtp", P.DRAFTER),
])
def test_part_of(name, part):
    assert part_of(name) is part


def test_part_values_are_the_contract():
    assert {p.value for p in Part} == {"experts", "drafter", "vision", "audio", "engram", "embed", "head", "other"}


def test_params_count_weights_not_stored_elements():
    i, o = 2048, 768
    t = {
        "model.layers.0.mlp.experts.0.up_proj.trellis": (list(format.trellis_shape(i, o, 3)), "I16", 1),
        "model.layers.0.mlp.experts.0.up_proj.suh": ([i], "F16", 1),
        "model.layers.0.mlp.experts.0.up_proj.svh": ([o], "F16", 1),
        "model.layers.0.mlp.experts.0.up_proj.mcg": ([], "I32", 1),
        # HY4 Flash's embedding: 12 groups of 256 at K=6, widths from its signs
        "model.embed_tokens.trellis": ([120832, 12 * (1 + 16 * 6)], "I16", 1),
        "model.embed_tokens.signs": ([12, 256], "F16", 1),
        # its n-gram table has no signs: one group at K=3
        "model.layers.1.engram_layer.multi_head_embedding.embedding.trellis": ([1000, 49], "I16", 1),
        "model.norm.weight": ([3072], "BF16", 1),
    }
    r = parts_of(t)
    assert r[P.EXPERTS] == (4, i * o)
    assert r[P.EMBED] == (2, 120832 * 3072)
    assert r[P.ENGRAM] == (1, 1000 * 256)
    assert r[P.OTHER] == (1, 3072)
    assert P.HEAD not in r
    # with config.json, the n-gram table counts its true width
    hy4 = {"text_config": {"engram_n_embed_per_ngram": 768, "engram_n_head_per_ngram": 8}}
    assert parts_of(t, hy4)[P.ENGRAM] == (1, 1000 * 96)
    qwen = {"text_config": {"ple_embed_dim": 2560, "heads_per_ngram": 8, "ngram_size": 3}}
    assert parts_of(t, qwen)[P.ENGRAM] == (1, 1000 * 160)
