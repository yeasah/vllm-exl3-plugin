"""Correctness oracles against exllamav3 itself.

Requires a CUDA device and an installed exllamav3. Everything here is skipped
otherwise, so `python -m unittest discover -s tests` still works on a machine
with neither.

The checkpoint tests need `turboderp/Llama-3.2-1B-Instruct-exl3`; set
`EXL3_TEST_MODEL` / `EXL3_TEST_REVISION` to point at something else.
"""

from __future__ import annotations

import os
import unittest

try:
    import torch

    HAVE_CUDA = torch.cuda.is_available()
except ImportError:  # pragma: no cover
    torch = None
    HAVE_CUDA = False

try:
    import exllamav3_ext  # noqa: F401

    HAVE_EXT = True
except ImportError:  # pragma: no cover
    HAVE_EXT = False

MODEL = os.environ.get("EXL3_TEST_MODEL", "turboderp/Llama-3.2-1B-Instruct-exl3")
REVISION = os.environ.get("EXL3_TEST_REVISION", "3.0bpw")

requires_gpu = unittest.skipUnless(
    HAVE_CUDA and HAVE_EXT, "needs CUDA and exllamav3's compiled extension"
)


def _load_layer(key: str, device="cuda:0"):
    """Pull one quantized linear's tensors straight out of the checkpoint."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    path = snapshot_download(MODEL, revision=REVISION)
    tensors = {}
    for name in sorted(os.listdir(path)):
        if not name.endswith(".safetensors"):
            continue
        with safe_open(os.path.join(path, name), framework="pt", device=device) as f:
            for k in f.keys():
                if k.startswith(key + "."):
                    tensors[k[len(key) + 1 :]] = f.get_tensor(k)
    if "trellis" not in tensors:
        raise unittest.SkipTest(f"{key} not found in {MODEL}@{REVISION}")
    return tensors


@requires_gpu
class TestHadamard(unittest.TestCase):
    def test_matches_exllamav3(self):
        """Our Sylvester construction must be exllamav3's matrix, not merely *a*
        Hadamard matrix -- the checkpoint was quantized with theirs."""
        from exllamav3.util.hadamard import get_hadamard

        from vllm_exl3_plugin.ops import _hadamard

        import math

        for n in (16, 32, 64, 128):
            with self.subTest(n=n):
                theirs = get_hadamard(n).cuda().float()  # entries are +/-1
                ours = _hadamard(n, torch.device("cuda:0"), torch.float32)
                # Compare the sign pattern exactly -- that is the part that has
                # to agree with the quantizer. Rescaling by sqrt(n) to undo the
                # normalization is not an exact round trip in fp32, so testing
                # the scale separately keeps this an equality check.
                torch.testing.assert_close(torch.sign(ours), theirs, rtol=0, atol=0)
                self.assertTrue(
                    torch.all(ours.abs() == torch.full_like(ours, 1 / math.sqrt(n)))
                )


@requires_gpu
class TestDequantOracle(unittest.TestCase):
    """`ops.dense_weight` must reproduce exllamav3's own dequantization."""

    KEYS = [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.mlp.down_proj",
    ]

    def _linear(self, t, in_features, out_features):
        from exllamav3.modules.quant.exl3 import LinearEXL3

        return LinearEXL3(
            config=None,
            in_features=in_features,
            out_features=out_features,
            suh=t["suh"],
            svh=t["svh"],
            trellis=t["trellis"],
            mcg=t.get("mcg"),
            mul1=t.get("mul1"),
            bias=t.get("bias"),
        )

    def test_matches_get_weight_tensor(self):
        from vllm_exl3_plugin import format, ops

        for key in self.KEYS:
            with self.subTest(key):
                t = _load_layer(key)
                in_f, out_f = format.dims_from_trellis_shape(t["trellis"].shape)
                bits = format.bits_from_trellis_shape(t["trellis"].shape)

                ours = ops.dense_weight(
                    t["trellis"],
                    t["suh"],
                    t["svh"],
                    bits,
                    "mcg" in t,
                    "mul1" in t,
                )
                theirs = self._linear(t, in_f, out_f).get_weight_tensor()

                self.assertEqual(tuple(ours.shape), (out_f, in_f))
                torch.testing.assert_close(ours, theirs.t(), rtol=0, atol=0)

    def test_matches_forward(self):
        """The stronger check: our dense weight against the real fused kernel.

        `get_weight_tensor` and `forward` are separate code paths in exllamav3;
        agreeing with the one that actually runs during inference is what
        matters. fp16 accumulation order differs, so this is a tolerance check,
        not equality.
        """
        from vllm_exl3_plugin import format, ops

        for key in self.KEYS:
            with self.subTest(key):
                t = _load_layer(key)
                in_f, out_f = format.dims_from_trellis_shape(t["trellis"].shape)
                bits = format.bits_from_trellis_shape(t["trellis"].shape)

                torch.manual_seed(0)
                x = torch.randn((4, in_f), dtype=torch.half, device="cuda:0")

                linear = self._linear(t, in_f, out_f)
                theirs = linear.forward(x, {})

                w = ops.dense_weight(
                    t["trellis"], t["suh"], t["svh"], bits, "mcg" in t, "mul1" in t
                )
                ours = torch.nn.functional.linear(x, w)

                torch.testing.assert_close(ours, theirs, rtol=2e-2, atol=2e-2)



@requires_gpu
class TestFusedKernel(unittest.TestCase):
    """`exl3_mm` must agree with the dequantized reference.

    This is the Phase 1 correctness claim: the fused kernel never materializes
    a weight, so its only check is that it produces what multiplying by the
    dequantized weight would have. `dense_weight` is itself pinned bit-exact
    against exllamav3 by TestDequantOracle, which makes it a valid reference.

    The batch sizes straddle every dispatch boundary the kernel has: a GEMV
    path for small m, the autotuned cooperative GEMM above it, and
    `RECONSTRUCT_THRESHOLD` at 144, above which `exl3_mm` stops calling the
    fused kernel at all and multiplies against a decoded weight instead. So
    145 and 512 are covering a different code path from the rest, not just a
    larger batch on the same one.
    """

    BATCHES = (1, 2, 4, 17, 144, 145, 512)

    CASES = [
        # (repo, revision, key) -- covers the default codebook and mcg
        (
            "turboderp/Llama-3.2-1B-Instruct-exl3",
            "3.0bpw",
            "model.layers.0.self_attn.q_proj",
        ),
        (
            "turboderp/MiniCPM5-1B-exl3",
            "3.00bpw",
            "model.layers.0.mlp.down_proj",
        ),
    ]

    def test_matches_dense_reference(self):
        from tests.remote_tensors import fetch_module_tensors
        from vllm_exl3_plugin import format, ops

        for repo, revision, key in self.CASES:
            try:
                t = fetch_module_tensors(repo, revision, key)
            except OSError as e:
                self.skipTest(f"could not fetch {repo}@{revision}: {e}")

            in_f, _ = format.dims_from_trellis_shape(t["trellis"].shape)
            bits = format.bits_from_trellis_shape(t["trellis"].shape)
            mcg, mul1 = "mcg" in t, "mul1" in t
            weight = ops.dense_weight(
                t["trellis"], t["suh"], t["svh"], bits, mcg, mul1
            )

            for m in self.BATCHES:
                with self.subTest(key=key, m=m):
                    torch.manual_seed(0)
                    x = torch.randn(
                        (m, in_f), dtype=torch.half, device="cuda:0"
                    ) * 0.1
                    ref = torch.nn.functional.linear(x, weight)
                    got = ops.exl3_mm(
                        x, t["trellis"], t["suh"], t["svh"], mcg, mul1
                    )
                    self.assertEqual(got.shape, ref.shape)
                    # fp16 accumulation in a different order, not a different
                    # computation: differences are last-bit noise.
                    torch.testing.assert_close(got, ref, rtol=2e-2, atol=5e-3)

    def test_preserves_leading_dims(self):
        """vLLM hands linears 2D activations, but the op should not assume it."""
        from tests.remote_tensors import fetch_module_tensors
        from vllm_exl3_plugin import format, ops

        repo, revision, key = self.CASES[0]
        try:
            t = fetch_module_tensors(repo, revision, key)
        except OSError as e:
            self.skipTest(f"could not fetch {repo}@{revision}: {e}")
        in_f, out_f = format.dims_from_trellis_shape(t["trellis"].shape)

        x = torch.randn((3, 5, in_f), dtype=torch.half, device="cuda:0") * 0.1
        y = ops.exl3_mm(x, t["trellis"], t["suh"], t["svh"], "mcg" in t, "mul1" in t)
        self.assertEqual(tuple(y.shape), (3, 5, out_f))
        flat = ops.exl3_mm(
            x.reshape(15, in_f), t["trellis"], t["suh"], t["svh"],
            "mcg" in t, "mul1" in t,
        )
        torch.testing.assert_close(y.reshape(15, out_f), flat, rtol=0, atol=0)

    def test_empty_batch(self):
        """Zero-token forwards happen; the kernel must not be launched."""
        from tests.remote_tensors import fetch_module_tensors
        from vllm_exl3_plugin import format, ops

        repo, revision, key = self.CASES[0]
        try:
            t = fetch_module_tensors(repo, revision, key)
        except OSError as e:
            self.skipTest(f"could not fetch {repo}@{revision}: {e}")
        in_f, out_f = format.dims_from_trellis_shape(t["trellis"].shape)

        x = torch.empty((0, in_f), dtype=torch.half, device="cuda:0")
        y = ops.exl3_mm(x, t["trellis"], t["suh"], t["svh"], "mcg" in t, "mul1" in t)
        self.assertEqual(tuple(y.shape), (0, out_f))


@requires_gpu
class TestEmbedRows(unittest.TestCase):
    """`embed_rows` must return exactly what indexing the dense weight would.

    This is the Phase 4 correctness claim, and it is an equality claim rather
    than a tolerance one: gathering a row decodes a strict subset of the tensor
    (the row's own 128-block), but every arithmetic step it performs is the same
    step `dense_weight` performs on the same values, so the results should agree
    bit for bit. A tolerance here would hide exactly the bug this is for --
    picking up the wrong block, or applying `had_right` across a block boundary.
    """

    CASES = [
        # An lm_head, which is what Phase A actually serves an embedding from,
        # plus an ordinary linear to show nothing about this is head-specific.
        ("turboderp/Llama-3.2-1B-Instruct-exl3", "3.0bpw", "lm_head"),
        (
            "turboderp/Llama-3.2-1B-Instruct-exl3",
            "3.0bpw",
            "model.layers.0.self_attn.q_proj",
        ),
    ]

    def test_matches_dense_reference(self):
        from tests.remote_tensors import fetch_module_tensors
        from vllm_exl3_plugin import format, ops

        for repo, revision, key in self.CASES:
            with self.subTest(key=key):
                try:
                    t = fetch_module_tensors(repo, revision, key)
                except OSError as e:
                    self.skipTest(f"could not fetch {repo}@{revision}: {e}")
                bits = format.bits_from_trellis_shape(t["trellis"].shape)
                _, out_f = format.dims_from_trellis_shape(t["trellis"].shape)
                mcg, mul1 = "mcg" in t, "mul1" in t

                dense = ops.dense_weight(
                    t["trellis"], t["suh"], t["svh"], bits, mcg, mul1
                )
                # Block boundaries either side, a within-block run, duplicates
                # (which must dedupe to one decode without changing the answer),
                # and the last row -- the one a padded vocabulary gets wrong.
                ids = torch.tensor(
                    [0, 1, 127, 128, 129, 255, 256, 7, 7, 128, out_f - 1],
                    device="cuda:0",
                )
                got = ops.embed_rows(
                    t["trellis"], t["suh"], t["svh"], bits, mcg, mul1, ids
                )
                torch.testing.assert_close(got, dense[ids], rtol=0, atol=0)

    def test_single_row_and_empty(self):
        """The decode path (one token) and zero-token forwards both happen."""
        from tests.remote_tensors import fetch_module_tensors
        from vllm_exl3_plugin import format, ops

        repo, revision, key = self.CASES[0]
        try:
            t = fetch_module_tensors(repo, revision, key)
        except OSError as e:
            self.skipTest(f"could not fetch {repo}@{revision}: {e}")
        bits = format.bits_from_trellis_shape(t["trellis"].shape)
        in_f, _ = format.dims_from_trellis_shape(t["trellis"].shape)
        mcg, mul1 = "mcg" in t, "mul1" in t
        dense = ops.dense_weight(t["trellis"], t["suh"], t["svh"], bits, mcg, mul1)

        one = torch.tensor([9707], device="cuda:0")
        got = ops.embed_rows(t["trellis"], t["suh"], t["svh"], bits, mcg, mul1, one)
        torch.testing.assert_close(got, dense[one], rtol=0, atol=0)

        empty = torch.empty((0,), dtype=torch.long, device="cuda:0")
        got = ops.embed_rows(t["trellis"], t["suh"], t["svh"], bits, mcg, mul1, empty)
        self.assertEqual(tuple(got.shape), (0, in_f))

    def test_chunking_is_transparent(self):
        """Block decoding is chunked to bound the intermediate.

        The default chunking must be bit-exact against the dense reference --
        that is the claim the serving path relies on. Other chunk sizes are
        equal only to within fp16 rounding, and deliberately so: `had_right` is
        a batched matmul whose batch count *is* the chunk size, and cuBLAS picks
        accumulation order by shape, so a different chunking occasionally rounds
        an fp32 intermediate across an fp16 boundary (measured: 14 elements in
        8.2M, ~1 ulp). Asserting equality there would be asserting something
        about cuBLAS, not about this code.
        """
        from tests.remote_tensors import fetch_module_tensors
        from vllm_exl3_plugin import format, ops

        repo, revision, key = self.CASES[0]
        try:
            t = fetch_module_tensors(repo, revision, key)
        except OSError as e:
            self.skipTest(f"could not fetch {repo}@{revision}: {e}")
        bits = format.bits_from_trellis_shape(t["trellis"].shape)
        _, out_f = format.dims_from_trellis_shape(t["trellis"].shape)
        mcg, mul1 = "mcg" in t, "mul1" in t

        torch.manual_seed(0)
        ids = torch.randint(0, out_f, (4000,), device="cuda:0")
        dense = ops.dense_weight(t["trellis"], t["suh"], t["svh"], bits, mcg, mul1)
        ref = dense[ids]

        # The default, which is what actually serves: bit-exact.
        got = ops.embed_rows(t["trellis"], t["suh"], t["svh"], bits, mcg, mul1, ids)
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

        original = ops._EMBED_BLOCK_CHUNK
        try:
            for chunk in (1, 7, 33, 100000):
                ops._EMBED_BLOCK_CHUNK = chunk
                got = ops.embed_rows(
                    t["trellis"], t["suh"], t["svh"], bits, mcg, mul1, ids
                )
                torch.testing.assert_close(
                    got, ref, rtol=1e-3, atol=1e-4, msg=f"{chunk=}"
                )
        finally:
            ops._EMBED_BLOCK_CHUNK = original

    def _tensors(self):
        from tests.remote_tensors import fetch_module_tensors
        from vllm_exl3_plugin import format

        repo, revision, key = self.CASES[0]
        try:
            t = fetch_module_tensors(repo, revision, key)
        except OSError as e:
            self.skipTest(f"could not fetch {repo}@{revision}: {e}")
        return (t, format.bits_from_trellis_shape(t["trellis"].shape),
                "mcg" in t, "mul1" in t)

    def test_decodes_only_the_needed_blocks(self):
        """Above `_EMBED_STATIC_MAX`, cost tracks distinct 128-blocks rather than
        batch size, in whole chunks: every chunk decodes the same number of blocks
        (the last padded), so the peak is fixed whatever a batch touches -- vLLM
        profiles with one repeated dummy token, and must still see it. Asserted
        through `reconstruct`, since a version that decoded the whole tensor would
        still return the right rows.

        The batch has to clear the threshold deliberately. Below it the
        capture-safe path runs instead and does *not* deduplicate -- that is the
        trade documented on `_embed_rows_static`, and the next test pins it.
        """
        from unittest import mock

        from vllm_exl3_plugin import format, ops

        t, bits, mcg, mul1 = self._tensors()

        n = ops._EMBED_STATIC_MAX + 300
        ids = torch.cat(
            [
                torch.arange(0, 128, device="cuda:0").repeat(n // 128),
                torch.full((n - 128 * (n // 128),), 5000, device="cuda:0"),
            ]
        )
        self.assertGreater(ids.shape[0], ops._EMBED_STATIC_MAX)

        real = ops.reconstruct
        seen = []

        def spy(trellis, *a, **kw):
            seen.append(trellis.shape)
            return real(trellis, *a, **kw)

        tiles_per_block = format.HAD_BLOCK // format.TILE
        k = t["trellis"].shape[0] * format.TILE
        step = 4   # a byte budget that fits four blocks
        with mock.patch.object(ops, "reconstruct", spy), \
                mock.patch.object(ops, "_EMBED_CHUNK_BYTES", step * k * format.HAD_BLOCK * 4):
            ops.embed_rows(t["trellis"], t["suh"], t["svh"], bits, mcg, mul1, ids)

        self.assertEqual(len(seen), 1, "2 blocks fits one chunk, so one decode")
        tiles = seen[0][1]
        self.assertEqual(tiles, step * tiles_per_block,
                         f"decoded {tiles} tiles for 2 distinct blocks: a whole chunk of {step}")
        self.assertLess(tiles, t["trellis"].shape[1] / 10)

    def test_static_path_trades_dedup_for_a_fixed_kernel_sequence(self):
        """Below the threshold, one block is decoded per token.

        This is the cost of being capturable, and it is worth pinning so the
        trade stays visible. What must *not* regress is the property the whole
        gather exists for: still a small subset of the tensor, not all of it.
        """
        from unittest import mock

        from vllm_exl3_plugin import format, ops

        t, bits, mcg, mul1 = self._tensors()

        # 12 tokens, 2 distinct blocks. The deduplicating path would decode 2.
        ids = torch.cat(
            [
                torch.arange(0, 8, device="cuda:0"),
                torch.full((4,), 5000, device="cuda:0"),
            ]
        )
        self.assertLessEqual(ids.shape[0], ops._EMBED_STATIC_MAX)

        real = ops.reconstruct
        seen = []

        def spy(trellis, *a, **kw):
            seen.append(trellis.shape)
            return real(trellis, *a, **kw)

        with mock.patch.object(ops, "reconstruct", spy):
            ops.embed_rows(t["trellis"], t["suh"], t["svh"], bits, mcg, mul1, ids)

        self.assertEqual(len(seen), 1)
        tiles = seen[0][1]
        self.assertEqual(
            tiles,
            ids.shape[0] * (format.HAD_BLOCK // format.TILE),
            "static path decodes one block per token",
        )
        self.assertLess(tiles, t["trellis"].shape[1] / 10)

    def test_survives_cuda_graph_capture_and_replay(self):
        """The property the static path exists for.

        A captured graph replays a fixed kernel sequence against fixed buffers.
        If any index came from reading the token values back to the host, replay
        would gather the *capture-time* rows and be silently wrong -- so this
        captures on one set of ids and replays on a different set, and demands
        the second set's rows.

        The deduplicating path cannot pass this: `torch.unique` synchronizes,
        which invalidates the capture outright (`cudaErrorStreamCaptureInvalidated`).
        """
        from vllm_exl3_plugin import ops

        t, bits, mcg, mul1 = self._tensors()
        dense = ops.dense_weight(t["trellis"], t["suh"], t["svh"], bits, mcg, mul1)

        capture_ids = torch.tensor([0, 1, 127, 128, 900], device="cuda:0")
        replay_ids = torch.tensor([5000, 63, 4096, 7, 129], device="cuda:0")
        static_ids = capture_ids.clone()

        def call():
            return ops.embed_rows(
                t["trellis"], t["suh"], t["svh"], bits, mcg, mul1, static_ids
            )

        # Warm up on a side stream: capture refuses to record lazy
        # initialization, and the allocator needs to have settled.
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                call()
        torch.cuda.current_stream().wait_stream(side)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = call()

        # Capture records kernels without running them, so `out` holds nothing
        # until the graph is replayed at least once.
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, dense[capture_ids], rtol=0, atol=0)

        static_ids.copy_(replay_ids)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, dense[replay_ids], rtol=0, atol=0)


@requires_gpu
class TestReconstructScratchPool(unittest.TestCase):
    """Reusing the reconstruct scratch must not change the answer.

    The decoded weight tile and the rotated activations were allocated per call,
    which measured 46 MiB of the 107 MiB transient peak in a 30K prefill -- and
    that peak is charged to nobody, because it happens after the memory
    profiler's window closes. Pooling them is only safe because both are fully
    overwritten before they are read, so the test that matters is that a second
    call through a dirty buffer produces what a first call through a fresh one
    does.
    """

    def _fetch(self):
        from tests.remote_tensors import fetch_module_tensors

        repo, revision, key = (
            "turboderp/Llama-3.2-1B-Instruct-exl3",
            "3.0bpw",
            "model.layers.0.self_attn.q_proj",
        )
        try:
            return fetch_module_tensors(repo, revision, key)
        except OSError as e:
            self.skipTest(f"could not fetch {repo}@{revision}: {e}")

    def test_pooled_matches_unpooled_and_reuses(self):
        from unittest import mock

        from vllm_exl3_plugin import format, ops

        t = self._fetch()
        in_f, out_f = format.dims_from_trellis_shape(t["trellis"].shape)
        mcg, mul1 = "mcg" in t, "mul1" in t

        budget = ops.RECONSTRUCT_TILE_MB
        pool = ops.SCRATCH_POOL
        self.addCleanup(setattr, ops, "RECONSTRUCT_TILE_MB", budget)
        self.addCleanup(setattr, ops, "SCRATCH_POOL", pool)
        # Force tiling, so the pooled `w` is actually exercised.
        ops.RECONSTRUCT_TILE_MB = in_f * out_f // 4 >> 19

        torch.manual_seed(0)
        # Comfortably past RECONSTRUCT_THRESHOLD, so the reconstruct path runs.
        xs = [
            torch.randn((512, in_f), dtype=torch.half, device="cuda:0") * 0.1
            for _ in range(3)
        ]

        ops.SCRATCH_POOL = 0
        ops._SCRATCH.clear()
        unpooled = [
            ops.exl3_mm(x, t["trellis"], t["suh"], t["svh"], mcg, mul1) for x in xs
        ]

        ops.SCRATCH_POOL = 1
        ops._SCRATCH.clear()
        allocations = []
        real_empty = torch.empty

        def counting_empty(*a, **kw):
            out = real_empty(*a, **kw)
            if kw.get("device") is not None and out.is_cuda:
                allocations.append(out.numel() * out.element_size())
            return out

        with mock.patch.object(torch, "empty", counting_empty):
            pooled = [
                ops.exl3_mm(x, t["trellis"], t["suh"], t["svh"], mcg, mul1) for x in xs
            ]

        for i, (got, want) in enumerate(zip(pooled, unpooled)):
            with self.subTest(call=i):
                # Same arithmetic, same order: this one is exact.
                torch.testing.assert_close(got, want, rtol=0, atol=0)

        # The first call fills the pool; later ones must not grow it, which is
        # the whole point. Two slots, so two buffers, and never a third.
        self.assertEqual(
            len(ops._SCRATCH), 2, f"expected two pooled slots, got {list(ops._SCRATCH)}"
        )
        self.assertLessEqual(
            len(allocations),
            len(xs) + 2,
            "pooling did not stop the per-call scratch allocations",
        )

    def test_one_buffer_per_slot_across_streams(self):
        """A slot used on one stream and then another keeps one buffer, not one per stream.

        vLLM 0.35 profiles on the default stream and warms up and serves on its own; keyed by stream, every slot
        was duplicated and the profile's copies stayed live for good (0.85 GiB on gemma-4-26B-A4B 2.54bpw).
        """
        if not torch.cuda.is_available():
            self.skipTest("needs CUDA")
        from vllm_exl3_plugin import ops

        dev = torch.device("cuda", 0)
        saved = ops.SCRATCH_POOL
        ops.SCRATCH_POOL = 1
        ops._SCRATCH.clear()
        try:
            ops._scratch("probe", (1024, 256), torch.float, dev)
            side = torch.cuda.Stream(dev)
            side.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(side):
                ops._scratch("probe", (1024, 256), torch.float, dev)
            torch.cuda.current_stream(dev).wait_stream(side)
            self.assertEqual(len(ops._SCRATCH), 1, f"one slot became {list(ops._SCRATCH)}")
        finally:
            ops._SCRATCH.clear()
            ops.SCRATCH_POOL = saved

    def test_growth_releases_first_and_keeps_headroom(self):
        """Growing a slot frees the old buffer before allocating, and leaves room for small wobbles.

        The grouped MoE's slot count wobbles with routing: gemma-4-26B-A4B asked for 768 MiB beside a held 765 at
        each serving prefill and ran out of memory. A growth must never need old + new at once, and a request a
        little past the high-water mark must not grow again.
        """
        if not torch.cuda.is_available():
            self.skipTest("needs CUDA")
        from vllm_exl3_plugin import ops

        dev = torch.device("cuda", 0)
        saved = ops.SCRATCH_POOL
        ops.SCRATCH_POOL = 1
        ops._SCRATCH.clear()
        mib = 1 << 20
        try:
            ops._scratch("probe", (64 * mib,), torch.uint8, dev)
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            base = torch.cuda.memory_allocated(dev) - 64 * mib
            ops._scratch("probe", (65 * mib,), torch.uint8, dev)     # a small growth
            torch.cuda.synchronize(dev)
            grown = ops._SCRATCH[("probe", dev)].numel()
            self.assertGreaterEqual(grown, 72 * mib, "growth took no headroom")
            self.assertLess(torch.cuda.max_memory_allocated(dev) - base, 64 * mib + grown,
                            "the old buffer was still held when the new one was allocated")
            ops._scratch("probe", (70 * mib,), torch.uint8, dev)     # inside the headroom: no regrowth
            self.assertEqual(ops._SCRATCH[("probe", dev)].numel(), grown)
        finally:
            ops._SCRATCH.clear()
            ops.SCRATCH_POOL = saved


@requires_gpu
class TestTiledReconstruct(unittest.TestCase):
    """Decoding the weight in column tiles must not change the answer.

    Above `RECONSTRUCT_THRESHOLD` the multiply runs against a dense weight,
    which on a 27B MLP is 5120x17408 fp16 = 170 MiB held live -- measured
    larger than every other dynamic allocation in a prefill step combined.
    `reconstruct_slice` bounds that by decoding one tile at a time, and the
    only thing that has to hold is that the result is unchanged.

    The default budget is far too generous to tile a 1B model's weights, so it
    is forced down here. Without that this test would pass while decoding whole
    every time, which is exactly the failure it exists to catch -- so the tile
    count is asserted rather than assumed.
    """

    def test_tiling_does_not_change_the_result(self):
        from unittest import mock

        from tests.remote_tensors import fetch_module_tensors
        from vllm_exl3_plugin import format, ops

        repo, revision, key = (
            "turboderp/Llama-3.2-1B-Instruct-exl3",
            "3.0bpw",
            "model.layers.0.self_attn.q_proj",
        )
        try:
            t = fetch_module_tensors(repo, revision, key)
        except OSError as e:
            self.skipTest(f"could not fetch {repo}@{revision}: {e}")

        in_f, out_f = format.dims_from_trellis_shape(t["trellis"].shape)
        bits = format.bits_from_trellis_shape(t["trellis"].shape)
        mcg, mul1 = "mcg" in t, "mul1" in t
        weight = ops.dense_weight(t["trellis"], t["suh"], t["svh"], bits, mcg, mul1)

        # Comfortably past RECONSTRUCT_THRESHOLD, so the reconstruct path runs.
        torch.manual_seed(0)
        x = torch.randn((512, in_f), dtype=torch.half, device="cuda:0") * 0.1
        ref = torch.nn.functional.linear(x, weight)

        budget = ops.RECONSTRUCT_TILE_MB
        self.addCleanup(setattr, ops, "RECONSTRUCT_TILE_MB", budget)

        # A budget of `mb` MiB holds `mb << 19` fp16 weights, i.e. that many
        # bytes over a k-row column, so these are chosen to land on 2 and 4
        # tiles for this shape.
        for mb, tiles in ((in_f * out_f // 2 >> 19, 2), (in_f * out_f // 4 >> 19, 4)):
            with self.subTest(tile_mb=mb):
                ops.RECONSTRUCT_TILE_MB = mb
                self.assertEqual(ops._reconstruct_tile_n(in_f, out_f), out_f // tiles)

                calls = []
                real = ops.ext().reconstruct_slice

                def spy(*a, **kw):
                    calls.append(a[-1])
                    return real(*a, **kw)

                with mock.patch.object(ops.ext(), "reconstruct_slice", spy):
                    got = ops.exl3_mm(x, t["trellis"], t["suh"], t["svh"], mcg, mul1)

                self.assertEqual(len(calls), tiles, "tiling did not actually fire")
                self.assertEqual(
                    calls, [i * (out_f // tiles) for i in range(tiles)]
                )
                # Same computation, blocked differently: last-bit noise only.
                torch.testing.assert_close(got, ref, rtol=2e-2, atol=5e-3)

    def test_budget_bounds_the_scratch(self):
        """The point of the exercise: peak scratch tracks the budget.

        Asserted against `torch.cuda.max_memory_allocated`, since a version
        that silently decoded whole would still return the right numbers.

        Measured with the scratch pool off, because the pool exists precisely to
        stop that scratch being allocated per call: with it on, the second
        configuration reuses the first's buffer and the measured peak falls by
        more than the tiling explains. That is the pool working, and it is
        covered by `TestReconstructScratchPool`; what is under test here is the
        budget's bound on the size of the buffer, pooled or not.
        """
        from tests.remote_tensors import fetch_module_tensors
        from vllm_exl3_plugin import format, ops

        repo, revision, key = (
            "turboderp/Llama-3.2-1B-Instruct-exl3",
            "3.0bpw",
            "model.layers.0.mlp.up_proj",
        )
        try:
            t = fetch_module_tensors(repo, revision, key)
        except OSError as e:
            self.skipTest(f"could not fetch {repo}@{revision}: {e}")

        in_f, out_f = format.dims_from_trellis_shape(t["trellis"].shape)
        mcg, mul1 = "mcg" in t, "mul1" in t
        torch.manual_seed(0)
        x = torch.randn((512, in_f), dtype=torch.half, device="cuda:0") * 0.1

        budget = ops.RECONSTRUCT_TILE_MB
        pool = ops.SCRATCH_POOL
        self.addCleanup(setattr, ops, "RECONSTRUCT_TILE_MB", budget)
        self.addCleanup(setattr, ops, "SCRATCH_POOL", pool)
        ops.SCRATCH_POOL = 0

        peaks = {}
        for mb in (0, in_f * out_f // 4 >> 19):
            ops.RECONSTRUCT_TILE_MB = mb
            ops.exl3_mm(x, t["trellis"], t["suh"], t["svh"], mcg, mul1)  # warm
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            ops.exl3_mm(x, t["trellis"], t["suh"], t["svh"], mcg, mul1)
            torch.cuda.synchronize()
            peaks[mb] = torch.cuda.max_memory_allocated() - before

        whole, quartered = peaks[0], peaks[in_f * out_f // 4 >> 19]
        # Three of the four tiles' worth of dense weight should be gone; allow
        # slack for the output and the Hadamard scratch, which do not change.
        saved = in_f * out_f * 2 * 3 // 4
        self.assertLess(
            whole - quartered,
            saved * 11 // 10,
            f"scratch fell by more than the weight tiling can explain: {peaks}",
        )
        self.assertGreater(
            whole - quartered,
            saved * 9 // 10,
            f"tiling did not bound the scratch: {peaks}",
        )


if __name__ == "__main__":
    unittest.main()
