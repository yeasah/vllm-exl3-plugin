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

    def test_unclassified_and_fused_are_not_judged(self):
        shapes = self.shapes(**{
            "model.layers.0.linear_attn.in_proj_qkv": (1024, 3072),
            "model.layers.0.odd.thing": (1024, 1024),
        })
        r = tp_preflight.preflight(shapes, (2,))
        self.assertEqual({row["axis"] for row in r["shapes"]}, {"fused", "unclassified"})
        self.assertEqual(r["fused"], 1)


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
