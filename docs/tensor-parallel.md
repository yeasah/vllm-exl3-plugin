# Tensor parallelism

*Originally "Phase 2 — tensor parallelism". The Hadamard-block-128 sharding rule,
what each TP degree admits, and what has actually run on hardware.*

Goal from the feasibility report: **resolve the Hadamard-block-128 sharding
question, then add tensor parallelism.**

**Status: validated at TP=2** (three models, eager and with CUDA graphs), **at
TP=4** (one MoE model, Qwen3.5-35B-A3B), **and at TP=8** (one dense model,
both eager and CUDA graphs). All reproduce TP=1 **token for token**; the
autotune cache survives eight worker processes writing it concurrently from
empty (not just two); vocab-parallel quantized `lm_head` now works; and the
live alignment guard correctly refuses a real illegal split. TP=3, 5, 6, 7
remain unexercised, TP=8 has only been checked on one checkpoint shape, and
**`exl3_mgemm` has a severe (100-1000x) performance bug, profiled with `nsys`
down to the exact two kernel instantiations, on one MoE checkpoint at TP=4
(Laguna-XS-2.1) -- but not on another with an identical expert/layer/shard-width
profile (Qwen3.5-35B-A3B, also TP=4, also validated above).** So it isn't
simply "TP=4" or "128-wide shards"; something checkpoint-specific selects a
pathological kernel variant. See "MoE under tensor parallelism" below. It's a
kernel performance problem, not a correctness one. See "What is validated" for
the exact boundary.

## The rule

exllamav3's `LinearEXL3.tp_import_split` is the authority, and `tp.py` is a
transcription of it:

| | output (column) split | input (row) split |
|---|---|---|
| `trellis` | dim 1, at `first // 16` | dim 0, at `first // 16` |
| `suh` | replicated | dim 0, at `first` |
| `svh` | dim 0, at `first` | replicated |
| `bias` | dim 0, at `first` | rank 0 only |
| `mcg` / `mul1` | replicated | replicated |

Two granularities are in play, and conflating them is how this goes silently
wrong. **Storage is tile-granular**: the trellis indexes 16x16 tiles, so any
multiple of 16 slices cleanly and nothing complains. **Correctness is
Hadamard-block granular**: the regularization is block-diagonal in blocks of
128, so only a multiple of 128 leaves every block inside one rank.

`format.shard_bounds` enforces 128. `tests/test_tp.py` does not merely assert
that — it forces a 64-wide split (tile-aligned, sub-block) and shows the result
is wrong by more than 10%, three orders of magnitude beyond fp16 noise. Without
that test the guard would look like caution rather than a constraint.

This bites at real TP degrees. Llama-3.2-1B has 8 KV heads of dim 64, so
`k_proj` and `v_proj` produce 512 channels: fine at TP=2 and TP=4, **invalid at
TP=8**, where each rank would get 64.

## MoE under tensor parallelism

Routed experts shard on the **intermediate** dimension: gate/up take a column
(output) split, down takes a row (input) split, and each rank's partial sums are
combined by the all-reduce vLLM already performs. `EXL3MoEMethod` reports no
`moe_kernel`, so `MoERunner._fused_output_is_reduced` is False and the runner
reduces the combined output for us.

The dimension being cut is the **stored** intermediate, not the model's.
exllamav3 pads before quantizing — gemma-4-26B stores 768 where the config says
704 — so shard boundaries come from the tensor in hand rather than from vLLM's
`intermediate_size_per_partition`, and `_tp_shard` reads that width from
whichever sub-tensor carries it (trellis dim 1 or 0, `svh`, `suh`).

That padding also decides which degrees are legal, and the answer differs per
checkpoint because the stored widths do. `exl3-tp-preflight` computes it
from safetensors headers and config.json alone — no GPU, no weights — so it can
be run before renting anything. It judges each width where the plugin does, by
the same `format` rules (`split_kind`, `check_vocab_split`): routed experts at
their stored width, dense MLPs and the vocabulary at vLLM's, and KV projections
as whole heads once the degree reaches the KV head count (vLLM replicates them):

| checkpoint | TP=2 | TP=4 | TP=8 | first blocker |
|---|---|---|---|---|
| Llama-3.2-1B | ok | **no** | no | `lm_head` 128256 (odd multiple of 128 at tp4) |
| Laguna-XS-2.1 | ok | ok | **no** | expert intermediate 512 = 4 blocks, for 8 ranks |
| Qwen3.5-35B-A3B | ok | ok | **no** | expert intermediate 512, and `lm_head` 248320 |
| gemma-4-26B-A4B | **no** | no | no | dense `mlp` 2112 to vLLM (stored 2176), not whole blocks |

`format.shard_bounds` enforces the 128-wide Hadamard rule, so an illegal degree
raises at load rather than silently computing the wrong thing.

`--remote` answers the same question for a checkpoint that is not downloaded,
through `HfApi.get_safetensors_metadata` — the Hub's supported call for reading
tensor metadata without fetching weights, so vetting a candidate costs kilobytes
instead of the gigabytes a download would. Verified to agree with the local path
on the same checkpoint.

### What blocks high TP degrees

TP=8 needs every split dimension divisible by 1024, and the recurring blockers
are structural rather than unlucky:

- **fine-grained MoE expert intermediates** (512 in both Laguna and Qwen3.5) —
  small *by design*, so a fine-grained MoE essentially cannot reach TP=8 on the
  intermediate axis at all;
- **narrow KV projections** (`k_proj`/`v_proj` at 512 or 256);
- **vocabulary size** — 128256, 130560 and 248320 all fail; 100352 and 262144
  pass. Whether a vocab cooperates is close to arbitrary, and a power-of-two
  vocab is the reliable case.

For MoE specifically, the right axis at high degree is **expert parallelism**,
which gives each rank whole experts, cuts no tensor, and sidesteps the Hadamard
constraint entirely. That is currently refused (`exl3_mgemm` will not combine
expert-range filtering with the fused weighted reduction), so scaling MoE wide
is a kernel feature gap, not a hardware-coverage gap.

A dense model can reach TP=8: `gemma-4-31B-it-exl3` @3.00bpw clears every
dimension, including its 262144 vocab.

**gemma-4-26B cannot be tensor-parallel at any degree.** Its routed experts
split fine at TP=2 (768 -> 384), but the *dense* MLP in the same model is 2112
wide to vLLM, which builds the layer from `config.json`; exllamav3 stored it
padded to 2176. An uneven split by whole blocks (`tp-uneven-blocks`) would deal
the stored seventeen blocks 9 + 8, but vLLM's width is not whole blocks at all,
so no split of it is exact. That is not visible from the expert dimensions or
from model size, which is exactly why the preflight exists. An earlier version of
this table claimed gemma was usable at TP=2 on the strength of its expert width
alone; it is not.

Expert parallelism is still refused: `exl3_mgemm` can filter an expert range,
but not in combination with the multi-token weighted reduction this method uses.

### Open problem: `exl3_mgemm` is catastrophically slow at TP=4's narrowest legal shard width

Attempted on the 8x RTX 3090 box, `tools/tp_compare.py capture --tp 4 --eager`
against `Laguna-XS-2.1-exl3`. Preflight says TP=4 is legal (every dimension
divides at that degree), and TP=1 captures of the same checkpoint complete in
about a minute. This did not finish in over an hour, twice, and was killed
both times before a profiler pinned it down.

What was ruled out, in order:

- **Not a deadlock.** All four worker processes stayed pinned at 100% GPU
  utilization continuously (sampled repeatedly, including two `/proc/PID/io`
  reads 608s apart), and their CPU time climbed in lockstep with wall clock.
  Something was genuinely, continuously executing.
- **Not a compile stall.** No `nvcc`/`ninja`/`cicc`/compiler subprocess existed
  anywhere on the box at any point checked. A red herring surfaced during
  manual inspection -- an open fd to `flashinfer_jit.log` on all four hot
  workers -- but that file's mtime predated this run by hours (FlashInfer's
  *sampling*-kernel JIT from session start, unrelated and already complete).
- **Not evidenced by host-side I/O as an autotune-cache write storm:** a
  windowed `/proc/PID/io` diff (not the noisy whole-process-lifetime average,
  which is dominated by an earlier phase and had wrongly suggested a 32-byte
  write pattern) showed only ~4 read and ~4 write syscalls/sec -- ordinary
  low-rate inter-process signaling, not a tight loop. This didn't rule
  anything *in* either: GPU device ioctls are invisible to `/proc/PID/io`
  entirely.
- **Not exllamav3's own autotuner.** Rebuilt with `CACHEDEBUG` enabled
  (confirmed loaded and working), which prints every cache lookup/store. Zero
  such lines appeared despite 5+ minutes of continuous 100% GPU utilization
  across all four ranks -- the compute wasn't going through that code path at
  all.
- **Not Triton's autotuner either.** Reran with `TRITON_PRINT_AUTOTUNING=1`
  (vLLM's own MoE routing/permutation machinery is Triton-based). Also zero
  output.
- **Not cache-size-dependent.** One retry used `EXLLAMAV3_TUNE_CACHE` pointed
  at a completely empty directory, isolating whether a large accumulated cache
  (222 records, from every other run this session) was itself the problem.
  Same symptom from a cold start.

**Root-caused with `nsys` (Nsight Systems).** `ptrace` is refused outright in
this container, but `nsys profile --trace=cuda,osrt,nvtx
--trace-fork-before-exec=true` needs no elevated capability for CUDA-API-level
tracing and worked immediately (`ncu`'s hardware performance counters would
likely fail -- `cap_perfmon`/`cap_sys_admin` are absent from the container's
capability set -- but weren't needed). A 420-second bounded capture
(`nsys stats --report cuda_gpu_kern_sum,cuda_api_sum`) settled it in one shot:

| kernel | launches (in 420s) | avg latency | max latency | % of GPU time |
|---|---|---|---|---|
| `exl3_mgemm_kernel<3,0,2,16,16,128,6,5>` | 541 | **1.39s** | 3.83s | 60.9% |
| `exl3_mgemm_kernel<3,0,2,16,32,128,4,3>` | 492 | **0.98s** | 3.18s | 39.0% |
| `ncclDevKernel_AllReduce_Sum_bf16` | 16 | 43ms | 190ms | 0.1% |

Everything else -- NCCL's all-reduce, every other CUDA kernel in the trace --
sums to under 0.1% of GPU time and looks completely ordinary. The two
`exl3_mgemm_kernel` instantiations *are* the entire cost, and neither is stuck
in a loop or a benchmark sweep: each is one single kernel launch taking
**900ms to nearly 4 seconds to return**. Elsewhere in this document the same
kernel family sustains 93-132 tok/s, i.e. single-digit-millisecond launches --
this is a 100-1000x slowdown per call, on real work, not an autotune search.

`exl3_mgemm` dispatches via `cudaLaunchCooperativeKernel` (12 calls avg 11.6ms
in the API summary -- that's launch overhead, not execution; the actual
1-4s/call is the kernel body itself, captured in `cudaEventSynchronize`'s
73.1% of total API time). Cooperative kernels require every thread block to be
co-resident on the GPU simultaneously by construction, which made "the
per-rank shard is exactly 128, the minimum legal Hadamard block" the obvious
first theory for a grid that can't actually fit and serializes internally
instead of failing loudly.

**That theory doesn't survive contact with the other data point.**
Qwen3.5-35B-A3B -- validated token-identical at this same TP=4, above -- has
an *identical* expert profile: 256 experts, top-8 routing, 512-wide expert
intermediate (so also 128-wide per rank at TP=4), 40 layers. Same shard width,
same expert count, same layer count, no slowdown. So this isn't a function of
TP degree or shard width alone; something specific to Laguna's checkpoint --
most likely its actual per-tensor quantization parameters (bit width / K),
which select a *different* low-level kernel template than Qwen3.5's tensors
do, per the specific instantiations named above -- routes into a pathological
variant that Qwen3.5 never touches. This has not been checked against the
kernel source. Next step, if picked back up, is comparing the two checkpoints'
actual per-tensor K values against which `exl3_mgemm_kernel` template each one
dispatches to, and reading that template's grid-size computation directly --
the profiling narrowed this to two exact kernel instantiations; closing it
needs source-level attention, not further black-box measurement.

### Verified on real multi-GPU hardware

2x RTX 5060 Ti (sm_120), vLLM 0.26.0, both execution modes:

| model | TP | eager | graphs | outcome |
|---|---|---|---|---|
| Laguna-XS-2.1 | 1 | 16.2 tok/s | 132.5 tok/s | ok |
| Laguna-XS-2.1 | **2** | 15.1 tok/s | **131.5 tok/s** | **ok** |
| Qwen3.5-35B-A3B | 1 | 12.2 tok/s | 93.4 tok/s | ok |
| Qwen3.5-35B-A3B | 2 | — | — | blocked at load, see below |

Weights split correctly: **4.4 GiB per worker against 8.54 GiB at TP=1.**
Throughput is flat, which is the expected shape — decode is latency-bound and TP
adds an all-reduce, so what TP buys here is memory headroom, not speed.

**Token-for-token equality does not hold, and cannot for this checkpoint.** The
Phase 2 standard was established on dense models; Laguna at 2bpw diverges from
its own TP=1 run at token 16 of 48. The sweep supplied its own control, though:

    tp1 eager vs tp1 graphs   diverges at token 26/48  (laguna, no sharding at all)
    tp1 eager vs tp1 graphs   diverges at token 43/48  (qwen,   no sharding at all)
    tp1 vs tp2, same mode     diverges at token 16/48  (laguna)

Merely changing execution mode at TP=1 diverges comparably, so greedy divergence
here is a property of a 2bpw model's numerical fragility rather than evidence
about sharding. Together with the offline test below matching to 2e-2, that reads
as correct — but it is **weaker evidence than the dense Phase 2 result**, because
the strongest available check simply does not apply to this checkpoint.

**Qwen3.5 was blocked at TP>1** by a known gap, not a bug: its `in_proj_qkv`
arrived as the shard tuple `(0, 1, 2)` inside one stored tensor, and
`EXL3Parameter._load_fused` could not compose that split with a tensor-parallel
one. It failed at load with exactly that message, and `exl3-tp-preflight`
predicted it -- it previously cleared Qwen for TP=2 because every dimension
divides, which was a blind spot, since the obstacle was vLLM's packing, not the
checkpoint's shapes.

**This is now fixed and verified on real hardware.** `_load_fused` composing
its split with `format.fused_shard_bounds` closed the gap (offline only, at the
time); on an 8x RTX 3090 box, `Qwen3.5-35B-A3B-exl3` @3.00bpw now loads and runs
correctly at both TP=2 and TP=4, token-identical to TP=1 on both prompts tried
-- see "What is validated" above for the full result. `exl3-tp-preflight`'s
warning about this path being hardware-unverified is accordingly stale for this
specific case and should be softened once a broader set of fused-shard
checkpoints has been run this way, not just Qwen3.5.

### Measuring this properly: `tools/tp_compare.py`

First-divergence-token is a bad instrument. It conflates numerical error with
model confidence, and after the first difference the two runs are on *different
contexts*, so everything downstream compares prompts rather than arithmetic.

`tools/tp_compare.py` teacher-forces instead: both configurations score the same
fixed token sequence via `prompt_logprobs`, giving a per-position comparison at
identical contexts, reported as KL plus argmax disagreement. Comparing a capture
against itself is exactly zero, which is the sanity check that the metric is
measuring what it claims.

The point is the **noise floor**. Capture eager against CUDA graphs at TP=1 —
same weights, no sharding, no collectives — and whatever differs is that
checkpoint's irreducible kernel-ordering noise. For Laguna-XS at 2bpw:

| TP=1 eager vs TP=1 graphs | argmax disagreements | KL max / mean |
|---|---|---|
| factual prompt | 2/47 | 7.0e-2 / 1.3e-2 |
| open-ended prompt | 9/91 | 5.5e-1 / 2.5e-2 |

Nine argmax flips in 91 positions from an execution-mode change alone. Against
that floor, a generation diverging at token 16 under TP=2 says nothing, and
**token-identical output was never achievable for this checkpoint under any
configuration change** — which is why the dense Phase 2 standard could not be
met here and why chasing it with a higher-bpw checkpoint is a quality question
rather than a correctness one.

**Still not covered by any of this:** a TP=2 capture to compare against the
floor above — the box was released before `tp_compare.py` existed, and it has
not been rerun since. TP=4 *was* attempted on the 8x RTX 3090 box, via
`tp_compare.py`, and several worker processes did write the autotune cache
concurrently elsewhere in that session (see "The autotune cache survives eight
concurrent workers" above, using a dense model) — but the TP=4 attempt on this
specific checkpoint never finished; see "Open problem" above. So this
checkpoint's TP-vs-floor comparison remains open at every degree above 1.

### The offline simulation

`tests/test_tp.py` also simulates every rank sequentially on one device and sums,
establishing that the split reconstructs the unsharded result at TP=2 and TP=4.
That remains the check that runs without hardware.

## Why a row split can be summed

With `H` the blockwise Hadamard, a layer computes

    y = H_n( H_k(x * suh) @ W ) * svh

`H_k` is block diagonal, so splitting `k` on a block boundary gives
`H_k(x*suh) = [H_k(x1*suh1) | H_k(x2*suh2)]`, and the product against the
row-split `W` becomes `h1 @ W1 + h2 @ W2`. Both `H_n` and the `svh` scaling are
linear, so they distribute over that sum: each rank can apply them locally and
the partials add. That is why `svh` stays replicated, and why vLLM's ordinary
all-reduce is the correct combiner rather than something bespoke.

## What is proven

`tests/test_tp.py` simulates ranks sequentially on one device and combines them
the way vLLM would — concatenation for a column split, summation for a row
split — then compares against unsharded execution of the same layer:

- **Column split** at TP=2 and TP=4 matches to ~4e-4 relative. Not bit-exact,
  which was mildly surprising: each output channel is computed by exactly one
  rank from identical inputs, but a narrower `n` makes the kernel autotuner pick
  a different tile shape, changing the fp16 accumulation order over `k`.
- **Row split** at TP=2 and TP=4 matches after summation.
- **A sub-block split corrupts**, as above.
- `shard_bounds` rejects sub-128 splits, and splits that are whole blocks but
  not equal ones unless the caller allows dealing them out unevenly (MLP
  intermediates only, `tp-uneven-blocks`).

## What is validated

Two rented boxes, and which one a result came from matters — they differ in
architecture, vLLM version and checkpoint:

- **Box A**, items 1-4: 2x RTX 3060 (sm_86), torch 2.11.0+cu130, **vLLM 0.26.0 —
  the release, not main** — exllamav3 v1.3.0 from the pinned submodule,
  `Llama-3.2-1B-Instruct-exl3` @ 3.0bpw unless noted.
- **Box B**, items 5-9: 8x RTX 3090 (sm_86), vLLM 0.27.1.dev0+g4bdc8a788 (main),
  checkpoints as noted per item.

1. **TP=2 is token-identical to TP=1**, on three models chosen to exercise
   different paths, compared on token ids rather than text. Not "close" --
   identical. Since the row-parallel split reaches the same answer by a
   different summation order, exact agreement is stronger than it had to be.

   | model | what it adds |
   |---|---|
   | `Llama-3.2-1B-Instruct-exl3` @3.0bpw | baseline; tied head |
   | `Llama-3.2-1B-Instruct-exl3` @3.5bpw | **mixed bit widths inside a merged QKV** (q=4, k=5, v=5) sharded per output partition |
   | `MiniCPM5-1B-exl3` @3.00bpw | **untied, EXL3-quantized `lm_head`** at 6 bits, plus the `mcg` codebook |

   Also identical with **CUDA graphs enabled** rather than eager: each worker
   captures its own 35 graph shapes independently, so cooperative-kernel capture
   is fine in a multi-process TP group.
2. **vLLM's loader drives the slicing correctly.** This was the part the offline
   proof could not reach: the tests showed *"given correctly sliced tensors the
   math is right"*, not *"we produce correctly sliced tensors"*. It needed no
   changes -- `tp_rank * shard_size` with the `tp_rank // num_heads` adjustment
   for replicated KV heads was right as written.
3. **The autotune cache survives concurrent workers.** Two ranks benchmark and
   write `~/.cache/exllamav3/autotune/coop_autotune_v1.bin` at once. Afterwards
   the file is structurally intact (valid magic, 16-byte header + exactly 56
   32-byte records, no torn write), and a second TP=2 run reading that
   cold-written cache produces identical output again -- so the entries the race
   produced select correct kernels. This was the open question flagged in Phase 1.
4. **The plugin works against a vLLM release.** Everything to date was developed
   against main; 0.26.0 needed no changes. That matters for packaging, which can
   pin a release rather than chase main.
5. **TP=8 is token-identical to TP=1**, on an 8x RTX 3090 box (sm_86), vLLM
   0.27.1.dev0+g4bdc8a788 (main), `gemma-4-31b-it-exl3` @3.00bpw -- the dense
   model `exl3-tp-preflight` identifies as clearing every TP=8 split
   boundary, including its 262144 vocab (see "What blocks high TP degrees"
   above). Same method as the TP=2 result: greedy decode, compared on token ids
   and per-token logprobs rather than text, against a TP=1 run of the same
   checkpoint. Both prompts matched exactly, down to the same -0.0006 logprob
   at the same position. Eager only; one checkpoint; one degree. `linear.py`'s
   runtime warning reflects exactly this boundary.
6. **The autotune cache survives eight concurrent workers writing it from
   empty**, not just two. Same 8x RTX 3090 box: the cache was cleared, then
   `gemma-4-31b-it-exl3` @3.00bpw run fresh at TP=8 so all eight ranks raced to
   populate it simultaneously rather than mostly hitting existing entries.
   Afterward: valid magic, 16-byte header, exactly 64 32-byte records, zero
   remainder -- no torn write -- and output was still token-identical to the
   TP=1 baseline, so the race didn't just produce a well-formed file, it
   produced *correct* entries.
7. **Qwen3.5-35B-A3B is token-identical to TP=1 at both TP=2 and TP=4**, on
   the same 8x RTX 3090 box, and this is the first time this has run on real
   hardware at all -- the fused-shard TP composition (`EXL3Parameter._load_fused`
   composing with `format.fused_shard_bounds`, see below) was previously only
   unit-tested. Same method as the dense results: greedy decode, token ids and
   per-token logprobs against a TP=1 run of the same checkpoint. Both prompts
   matched exactly at both degrees; the largest logprob difference at any
   position was noise-level (e.g. a soft-confidence token moving from -0.4179
   to -0.4566 without changing which token was chosen), consistent with the
   tile-shape-dependent fp16 accumulation noise already characterized for
   dense models, not a sharding bug. `exl3-tp-preflight` correctly rejects
   TP=8 for this checkpoint (narrow expert dimensions and vocabulary), which was
   not attempted.
8. **TP=8 with CUDA graphs is also token-identical**, same checkpoint
   (`gemma-4-31b-it-exl3` @3.00bpw), same box. Both capture passes (51
   PIECEWISE shapes, then 35 FULL shapes) completed cleanly per worker, and
   generation matched both the TP=1 baseline and the earlier TP=8-eager result
   exactly -- same token ids, same -0.0006 logprob quirk at the same position.
   Closes the "TP=2 result covered both execution modes, TP=8 only had eager"
   gap for this checkpoint.
9. **The alignment guard refuses a live illegal split**, not just in
   `tests/test_tp.py`. `Llama-3.2-1B-Instruct-exl3` @3.0bpw at TP=8 -- its
   known-illegal case, 512 KV channels giving 64 per rank -- raised
   `EXL3FormatError` on every affected rank at weight-creation time, with the
   exact diagnostic (`"tensor-parallel shard would be 64 channels wide, which
   is not a multiple of the EXL3 Hadamard block size (128)... would silently
   produce wrong results"`), before any real compute. `format.check_tp_split`
   works identically live to how the unit tests already proved it works
   offline.

## What is still NOT validated

1. **TP=3, TP=5, TP=6, TP=7 for any checkpoint**, and **TP=8 for any MoE
   checkpoint** (all three on hand are structurally blocked at TP=8 by narrow
   expert/KV/vocab dimensions -- see "What blocks high TP degrees"). The
   arithmetic is proven for any degree in `tests/test_tp.py`; only TP=2, TP=4
   and TP=8 have actually run, and **TP=4 has only ever run on MoE
   checkpoints** (Qwen3.5-35B-A3B and Laguna-XS-2.1) -- no dense checkpoint has
   been tried at TP=4 at all.
2. **`exl3_mgemm` has a profiled, checkpoint-specific, 100-1000x performance
   bug at TP=4.** See "MoE under tensor parallelism" above -- not a
   correctness gap (Laguna-XS-2.1 simply never finished, twice, in any
   reasonable time), and not reproduced by Qwen3.5-35B-A3B despite an
   identical expert/layer/shard-width profile, so it isn't a function of TP
   degree or shard width alone.
3. **TP=8 on any checkpoint shape other than `gemma-4-31b-it-exl3`.** Both
   execution modes are now covered for that one checkpoint (see "What is
   validated" #5 and #8); no other checkpoint on hand clears TP=8 preflight
   (`gemma-4-12B`, `Qwen3.5-9B`, `Qwen3.6-27B` are each blocked by 1-8 tensors)
   -- closing this needs a checkpoint not yet downloaded. Since the preflight
   learned KV head replication and uneven MLP splits (2026-12-01), LFM3-1.7B
   clears TP=8 evenly and GLM-4.1V-9B and Muse-Glimmer-30B-assistant clear it
   with an uneven dense MLP; none of the three has been run.
4. **Expert parallelism**, which remains refused at the kernel level
   regardless of TP degree (see "What blocks high TP degrees") -- a
   development gap, not something more hardware time closes.

## Custom all-reduce and expandable segments

exllamav3 switches PyTorch to `expandable_segments` when it is imported (upstream default since
2026-09-06, turboderp `ef0d3d4`), through the allocator API rather than `PYTORCH_CUDA_ALLOC_CONF`.
The plugin imports it into every vLLM worker, so every worker runs on expandable segments while
vLLM, which reads only the environment variable, believes it runs on the classic allocator.

The combination fails on any box whose GPUs can access each other's memory directly (where vLLM
enables custom all-reduce): capturing CUDA graphs calls the legacy `cudaIpcGetMemHandle` on the
graph buffers (`csrc/custom_all_reduce.cuh:164`), which cannot export the virtual-memory
allocations expandable segments make. Seen 2026-10-23 on a 2x48 GB cloud box at TP=2
(`Cuda error ... custom_all_reduce.cuh:164 'invalid argument'`); checked on one 5060 Ti:
`cudaIpcGetMemHandle` on a torch allocation returns 0 under the classic allocator and 1 (invalid
argument) under expandable segments, while torch's own `_share_cuda_` works under both (it uses a
newer export path). Never seen locally: the 5060 Tis have no peer access, so vLLM never enables
custom all-reduce here, and the FP8 27B traces run eager.

Either half avoids it: `EXL3_EXPANDABLE_SEGMENTS=0` (classic allocator; custom all-reduce works)
or `--disable-custom-all-reduce` (expandable kept; NCCL all-reduce). The quantization pipeline
uses the first, for generation speed. For serving, the choice is open: TODO `allocator-policy`.

## Vocab-parallel `lm_head`

Implemented during the same session, since the box was the only place it could
be validated. A quantized head shards exactly like any other output split --
trellis and `svh` sliced, `suh` replicated -- but it has to compose that with
*two* other vocabulary paddings, so the boundaries come from vLLM's own
`shard_indices` rather than being recomputed:

- `padded_org_vocab_start/end_index` cut the stored tensor, because the
  checkpoint covers the padded vocabulary;
- `org_vocab_start/end_index` give how many rows of that slice are *real*
  vocabulary, which is what `apply()` trims to before zero-padding out to
  `num_embeddings_per_partition`.

At TP=1 these collapse to the previous behaviour, which is why the existing
TP=1 test still passes unchanged. `MiniCPM5-1B` (vocab 130560, so 65280 per rank
-- a clean 510 Hadamard blocks) is token-identical at TP=2.

**A vocabulary that does not split into whole blocks** (2026-12-19). vLLM
splits a padded vocabulary into equal shards it indexes itself, so a rank's
share has to be whole 128-wide blocks, and the plugin used to refuse whenever it
was not: every Qwen3 checkpoint at TP=2 (151936 = 1187 blocks), Qwen3.5/3.8 at
TP=8 (248320 = 1940), and MuseGlimmer at any degree (202048 = 1578.5). Under an
EXL3 config the plugin now raises vLLM's vocabulary padding from 64 to
`lcm(64, 128 x tp)` (`format.vocab_padding`, applied by
`stock_compat._exl3_vocab_padding` to every `VocabParallelEmbedding`, so a tied
embedding and its head always agree). That can carry the last rank's slice past
the stored head (Muse at TP=2: 202240 padded, 202112 stored, 128 short); the
head's loader zero-fills the missing trellis tiles and `svh`. `svh` is the last
factor in `y = H(H(x*suh) @ W) * svh`, so those outputs are exactly zero
whatever the trellis decodes to (`tests/test_tp.py`, `TestPaddedVocabShard`,
fails with a nonzero fill), and they lie past the real vocabulary, which
`apply()` already trims to. Cost: under 128 x tp extra rows. The rejected
alternative, an uneven split at block boundaries, would fight vLLM's equal-shard
indexing in the embedding, the logits gather and the vocab-parallel argmax.
`check_vocab_split` stays in `EXL3LMHeadMethod.create_weights` as the guard for
a head that escapes the padding.

Checked on yeasah/Muse-Glimmer-30B-exl3 3.00bpw-H5 at TP=2, teacher-forced on
the bench prompts against TP=1: KL mean 0.8-1.1e-3 (max 0.019), 1-3 argmax
flips in 168 positions, eager and CUDA graphs alike -- the same as TP=1 eager
against TP=1 graphs (KL mean 0.7-1.1e-3, max 0.012). Rank 1, whose slice holds
the filled blocks, supplies 16 of those top-1 tokens and 26 of 256 greedy ones,
so the comparison does reach the padded shard. Greedy continuations diverge
where the floor's do (at token 77 of one prompt in both), or not at all.

Also checked: the bench `tp` tier's three Qwen3-0.6B entries (eager, graphs, mixed
widths), previously `known_broken` on the refusal, against their TP=1
baselines: KL mean 1.0-1.7e-3, max 0.016, 0-3 argmax flips in 61, greedy the
same -- the eager-vs-graphs floor. Every other `tp` entry, where the new
padding equals the old width, was bit-identical to its baseline (LFM3 blockq
graphs aside: its known run-to-run flip, and an environment drift since the
bless).

## Finishing this

TP=2, TP=4, TP=8 (both execution modes), the autotune-cache question (now
stress-tested at eight concurrent writers, not just two), the quantized
`lm_head`, and the live alignment guard are all done. MoE at TP>1 is no longer
categorically unvalidated -- Qwen3.5-35B-A3B works, verified, at TP=2 and
TP=4. What remains: TP=3, 5, 6, 7 (a box with those card counts would close
the range), a second checkpoint at TP=8 (needs a download -- nothing else on
hand clears preflight), expert parallelism (a kernel development gap, not a
hardware one), and the `exl3_mgemm` performance bug above -- `nsys` narrowed
it to two exact kernel instantiations and ruled out both autotuners, but
closing it needs someone reading `exl3_mgemm`'s source against Laguna's and
Qwen3.5's actual per-tensor quantization parameters, not more GPU time. The
sharding arithmetic itself has not needed revisiting and should not.

One environment note worth keeping, because it cost more than the test did. The
rented box advertised CUDA 12.9 but carried torch built against 13.0, and
building exllamav3 needed three fixes:

- point `CUDA_HOME` at the pip `nvidia/cu13` toolkit rather than
  `/usr/local/cuda`, which was 12.9;
- set `NVCC_PREPEND_FLAGS=-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK`, because that
  one prefix mixes nvcc 13.3, CCCL 13.3 and CUDA *runtime* headers 13.0 from
  three independently versioned pip packages, and CCCL refuses the skew;
- add `lib64 -> lib` and `libcudart.so -> libcudart.so.13` symlinks, since the
  pip layout provides neither name the linker looks for.

The resulting build was checked numerically — all 27 GPU tests, including the
bit-exact oracle against exllamav3's own dequantization — before any TP result
was trusted, since a toolchain skew that silently miscompiles is exactly the
failure this project cannot afford.
