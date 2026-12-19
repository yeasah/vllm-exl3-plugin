"""The installed pre-flight tools, on synthetic checkpoints: headers only, no GPU, no downloads."""

import json
import os
import struct
import tempfile
import unittest
from unittest import mock

from vllm_exl3_plugin import format
from vllm_exl3_plugin.tools import _checkpoint, checkpoint_survey, memprof, tp_preflight


def write_safetensors(path: str, tensors: dict[str, tuple[list[int], str]]) -> None:
    """A safetensors file whose header describes `tensors` (name -> (shape, dtype)), with zeroed data."""
    header, offset = {}, 0
    for name, (shape, dtype) in tensors.items():
        n = _checkpoint.DTYPE_BYTES[dtype]
        for s in shape:
            n *= s
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + n]}
        offset += n
    raw = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw + bytes(offset))


def trellis(in_f: int, out_f: int, bits: int = 4) -> tuple[list[int], str]:
    return list(format.trellis_shape(in_f, out_f, bits)), "I16"


class CheckpointTest(unittest.TestCase):
    def test_resolve_picks_the_snapshot_with_weights(self):
        with tempfile.TemporaryDirectory() as cache:
            snaps = os.path.join(cache, "models--org--m", "snapshots")
            for rev, files in (("a", ["config.json"]), ("b", ["model.safetensors"])):
                os.makedirs(os.path.join(snaps, rev))
                for f in files:
                    open(os.path.join(snaps, rev, f), "w").close()
            with mock.patch.object(_checkpoint, "hub_cache", return_value=cache):
                self.assertEqual(_checkpoint.resolve("org/m"), os.path.join(snaps, "b"))
                with self.assertRaises(_checkpoint.SnapshotNotFound):
                    _checkpoint.resolve("org/absent")

    def test_resolve_honours_a_revision(self):
        # Two bit-rate branches cached, as EXL3 repos publish them; by weight count alone the 3-shard one wins
        with tempfile.TemporaryDirectory() as cache:
            repo = os.path.join(cache, "models--org--m")
            for branch, commit, shards in (("3.00bpw", "aaa111", 3), ("4.00bpw", "abb222", 1)):
                os.makedirs(os.path.join(repo, "snapshots", commit))
                for i in range(shards):
                    open(os.path.join(repo, "snapshots", commit, f"m{i}.safetensors"), "w").close()
                os.makedirs(os.path.join(repo, "refs"), exist_ok=True)
                with open(os.path.join(repo, "refs", branch), "w") as f:
                    f.write(commit)
            snap = lambda c: os.path.join(repo, "snapshots", c)  # noqa: E731
            with mock.patch.object(_checkpoint, "hub_cache", return_value=cache):
                self.assertEqual(_checkpoint.resolve("org/m"), snap("aaa111"))
                self.assertEqual(_checkpoint.resolve("org/m", "4.00bpw"), snap("abb222"))
                self.assertEqual(_checkpoint.resolve("org/m", "abb"), snap("abb222"))
                for bad in ("5.00bpw", "a"):                                  # unknown; ambiguous prefix
                    with self.assertRaises(_checkpoint.SnapshotNotFound):
                        _checkpoint.resolve("org/m", bad)
                with self.assertRaises(ValueError):
                    _checkpoint.resolve(cache, "4.00bpw")

    def test_local_tensors_counts_the_model_and_its_ngram_tables_only(self):
        # turboderp ships a calibration trace (cal_trace.safetensors) and alternative MTP heads beside the weights
        for indexed in (False, True):
            with self.subTest(indexed=indexed), tempfile.TemporaryDirectory() as d:
                write_safetensors(os.path.join(d, "model.safetensors"), {"a.weight": ([4, 8], "BF16")})
                write_safetensors(os.path.join(d, "ngram_embedding.safetensors"), {"t.shard_0.trellis": ([2, 9], "I16")})
                write_safetensors(os.path.join(d, "cal_trace.safetensors"), {"input_ids": ([250, 2048], "I64")})
                write_safetensors(os.path.join(d, "mtp3.safetensors"), {"mtp.fc.weight": ([4, 4], "BF16")})
                if indexed:
                    with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
                        json.dump({"weight_map": {"a.weight": "model.safetensors"}}, f)
                self.assertEqual(sorted(_checkpoint.local_tensors(d)), ["a.weight", "t.shard_0.trellis"])

    def test_checkpoint_files(self):
        names = ["cal_trace.safetensors", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
                 "mtp2.safetensors", "ngram_embedding.safetensors"]
        self.assertEqual(format.checkpoint_files(names),
                         ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
                          "ngram_embedding.safetensors"])
        self.assertEqual(format.checkpoint_files(names, indexed={"model-00001-of-00002.safetensors"}),
                         ["model-00001-of-00002.safetensors", "ngram_embedding.safetensors"])
        # nothing named like weights and no index: keep what is there rather than guess
        self.assertEqual(format.checkpoint_files(["weights.safetensors"]), ["weights.safetensors"])

    def test_local_tensors_reads_shapes_and_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            write_safetensors(os.path.join(d, "model.safetensors"),
                              {"a.weight": ([4, 8], "BF16"), "b.trellis": trellis(256, 128)})
            t = _checkpoint.local_tensors(d)
            self.assertEqual(t["a.weight"], ([4, 8], "BF16", 64))
            self.assertEqual(t["b.trellis"][0], list(format.trellis_shape(256, 128, 4)))


class SurveyTest(unittest.TestCase):
    def test_buckets_and_unrecognized(self):
        tensors = {
            "model.layers.0.mlp.down_proj.trellis": ([16, 8, 64], "I16", 1 << 20),
            "model.layers.0.input_layernorm.weight": ([1024], "BF16", 2048),
            "model.embed_tokens.weight": ([1000, 1024], "BF16", 2048000),
            "model.layers.0.mystery.blob": ([4096, 1024], "BF16", 8 << 20),
        }
        r = checkpoint_survey.summarize(tensors, {"tie_word_embeddings": False})
        self.assertEqual(r["buckets"]["exl3"]["modules"], 1)
        self.assertEqual(r["buckets"]["small"]["modules"], 1)
        self.assertEqual(r["buckets"]["unrecognized"]["modules"], 1)
        self.assertFalse(r["clean"])
        self.assertGreater(r["embedding"]["recoverable"], 0)
        json.dumps(r)                   # --json must not trip on sets or tuples-as-keys


class PreflightTest(unittest.TestCase):
    def shapes(self, **dims):
        return {name: list(format.trellis_shape(i, o, 4)) for name, (i, o) in dims.items()}

    def test_even_split_verdicts(self):
        shapes = self.shapes(**{
            "model.layers.0.self_attn.q_proj": (1024, 2048),
            "model.layers.1.self_attn.q_proj": (1024, 2048),
            "model.layers.0.self_attn.k_proj": (1024, 512),       # 512 / 8 = 64: cuts a block
        })
        r = tp_preflight.preflight(shapes, (2, 4, 8))
        self.assertEqual(r["tensors"], 3)
        self.assertEqual(len(r["shapes"]), 2)                     # layer indices collapse
        self.assertTrue(r["degrees"][4]["usable"])
        self.assertEqual(r["degrees"][8]["blocked"], 1)

    def verdict(self, module, width, tp, config=None, row=True):
        dims = (width, 2048) if row else (2048, width)
        r = tp_preflight.preflight(self.shapes(**{module: dims}), (tp,), config)
        return r["shapes"][0]["verdicts"][tp], r["degrees"][tp]

    def test_routed_experts_split_unevenly_by_stored_width(self):
        # Qwen4Exp at TP=2, run on hardware: 640 = 5 blocks, dealt 3 + 2
        v, d = self.verdict("model.layers.0.mlp.experts.3.down_proj", 640, 2)
        self.assertEqual((v, d["usable"], d["busiest"]), ("uneven", True, 1.2))
        # Laguna at TP=8: 4 blocks cannot feed 8 ranks
        self.assertEqual(self.verdict("model.layers.0.mlp.experts.3.down_proj", 512, 8)[0], "no")

    def test_dense_mlp_is_judged_at_vllms_width(self):
        # gemma-4-26B: stores 2176 (17 blocks, which would deal 9 + 8), but vLLM builds the layer 2112 wide,
        # which is not whole blocks, so the load refuses it at any degree
        gemma = {"text_config": {"intermediate_size": 2112, "hidden_activation": "gelu_pytorch_tanh"}}
        v, d = self.verdict("model.language_model.layers.0.mlp.down_proj", 2176, 2, gemma)
        self.assertEqual(v, "no")
        self.assertFalse(d["usable"])
        # whole blocks at vLLM's width: uneven under a channel-pairwise activation
        glm = {"intermediate_size": 13696, "hidden_act": "silu"}
        self.assertEqual(self.verdict("model.layers.0.mlp.down_proj", 13696, 2, glm)[0], "uneven")

    def test_dense_mlp_uneven_split_waits_on_the_activation(self):
        width = 640
        v, d = self.verdict("model.layers.0.mlp.gate_proj", width, 2, {"hidden_act": "relu2"}, row=False)
        self.assertEqual(v, "uneven?")
        self.assertTrue(d["provisional"])
        sparse = {"hidden_activation": "gelu_pytorch_tanh", "activation_sparsity_pattern": [0.95, 0.0]}
        self.assertEqual(self.verdict("model.layers.0.mlp.gate_proj", width, 2, sparse, row=False)[0], "no")

    def test_vocab_is_judged_at_the_plugins_padded_width(self):
        # the plugin pads a vocabulary to whole blocks per rank (docs/tensor-parallel.md), so a head always splits:
        # Qwen3's 1187 blocks, MuseGlimmer's 1578.5 (stored 1579) at any degree, Qwen3.5 at TP=8
        self.assertEqual(self.verdict("lm_head", 151936, 2, row=False)[0], "ok")
        for tp in (2, 4, 8):
            self.assertEqual(self.verdict("lm_head", 202112, tp, {"vocab_size": 202048}, row=False)[0], "ok")
        self.assertEqual(self.verdict("lm_head", 248320, 8, row=False)[0], "ok")

    def test_kv_heads_replicate_past_their_count(self):
        # MiniCPM5: 2 KV heads of 128; at TP=4 each rank holds one whole head
        kv2 = {"num_key_value_heads": 2}
        self.assertEqual(self.verdict("model.layers.0.self_attn.k_proj", 256, 4, kv2, row=False)[0], "ok")
        self.assertEqual(self.verdict("model.layers.0.self_attn.k_proj", 256, 3, kv2, row=False)[0], "no")
        self.assertEqual(self.verdict("model.layers.0.self_attn.k_proj", 256, 4, row=False)[0], "no")

    def test_embedding_tables_are_listed_not_judged(self):
        shapes = {"model.embed_tokens.trellis": [248320, 520],
                  **self.shapes(**{"model.layers.0.self_attn.q_proj": (1024, 2048)})}
        r = tp_preflight.preflight(shapes, (2,))
        self.assertEqual(r["tables"], ["model.embed_tokens.trellis"])
        self.assertTrue(r["degrees"][2]["usable"])

    def test_unclassified_and_fused_are_not_judged(self):
        shapes = self.shapes(**{
            "model.layers.0.linear_attn.in_proj_qkv": (1024, 3072),
            "model.layers.0.odd.thing": (1024, 1024),
        })
        r = tp_preflight.preflight(shapes, (2,))
        self.assertEqual({row["axis"] for row in r["shapes"]}, {"fused", "unclassified"})
        self.assertEqual(r["fused"], 1)


    def test_vision_towers_are_replicated_not_judged(self):
        # HY4 Flash: `vit.` attention 1152 wide, 576 a rank at TP=2; the same width in the decoder still blocks
        r = tp_preflight.preflight(self.shapes(**{"vit.layers.0.self_attn.q_proj": (1152, 1152)}), (2,))
        self.assertEqual(r["shapes"][0]["axis"], "replicated")
        self.assertTrue(r["degrees"][2]["usable"])
        self.assertEqual(self.verdict("model.layers.0.self_attn.q_proj", 1152, 2, row=False)[0], "no")


class MemprofTest(unittest.TestCase):
    def test_peak_composition_on_the_chosen_device(self):
        frames = [{"filename": "??", "line": 0, "name": "gather"},
                  {"filename": "/x/torch/_ops.py", "line": 1, "name": "op"}]
        site = lambda f: frames + [{"filename": f"/src/pkg/{f}.py", "line": 1, "name": f}]  # noqa: E731
        trace = [{"action": "alloc", "addr": 1, "size": 100, "frames": site("weights")},
                 {"action": "alloc", "addr": 2, "size": 50, "frames": site("prefill")},
                 {"action": "free_completed", "addr": 2, "size": 50},
                 {"action": "alloc", "addr": 3, "size": 10, "frames": site("decode")}]
        r = memprof.analyze({"device_traces": [[], trace]}, device=1)
        self.assertEqual(r["peak"], 150)
        self.assertEqual(list(r["at_peak"]), ["pkg/weights.py:1 weights", "pkg/prefill.py:1 prefill"])
        with self.assertRaises(ValueError):
            memprof.analyze({"device_traces": [trace]}, device=1)


if __name__ == "__main__":
    unittest.main()
