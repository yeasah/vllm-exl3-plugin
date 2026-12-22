# Where the bytes went: VRAM accounting on a card with none spare

How vLLM's memory budget is computed, which consumers it cannot see, and why
`gpu_memory_utilization` stops being a safe knob above ~0.85 on this box. Measured
2026-09-11 on the 16 GiB dev card (RTX 5070 Ti, 16303 MiB board) against
`turboderp/Qwen3.8-27B-exl3@3.00bpw`, `max_num_batched_tokens=512`,
`max_num_seqs=1`, `max_model_len=-1` (auto-fit from a declared 262144).

**Updated 2026-09-12.** The ~0.85 ceiling in that sentence *was* TurboQuant's prefill
transient. With it gone, 0.975 serves the full declared 262144 on the same model and card
("The payoff" below). What is still not safe is that 0.975 has to be found by hand, and
that a cold torch.compile cache moves the answer by 35K tokens.

The short version: **the budget's model of "everything that is not KV cache" is
backend-independent, and the truth is not.** All three attention backends report
`consumed memory (weights + non-torch) = 10.46 GiB`, byte-identical. What is actually
resident before the KV allocation ranges from 10.27 to 11.27 GiB, and the difference is
static attention-backend workspace that the profiling window never sees.

## Method, and the caveats that come with it

Six runs, driven by `~/ckpt/profile-completion.py`, logs in `~/ckpt/logs/`. Two classes:

- **At-ceiling**: `gpu_memory_utilization` set to the highest value that does not OOM
  for that backend/KV dtype — TurboQuant `4bit_nc` at 0.86, Triton fp8 at 0.98,
  FlashInfer fp8 at 0.96. Snapshot taken twice: after engine construction, and around a
  single `llm.chat()` with a ~100K-token prompt.
- **Forced OOM**: `kv_cache_memory_bytes=5882946304` (5.48 GiB), far more than fits.
  This is the controlled experiment. That path **skips memory profiling entirely**
  ([gpu_worker.py:527](../deps/vllm/vllm/v1/worker/gpu_worker.py#L527)), so the
  allocator snapshot taken at the OOM shows each backend's pre-KV baseline with nothing
  inferred and no profiler in the loop.

Instruments per snapshot: `torch.cuda.device_memory_used(0)`, `nvidia-smi`, and a
`torch.cuda.memory._snapshot()` trace summarized two ways — cumulative bytes per
allocation site for long-lived sites, and live bytes per site at the moment of peak
allocation.

Two caveats on the instrument itself:

- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set before the torch import. The
  ~0.1 GiB unexplained residual below is therefore the expandable-segments figure and
  would likely be larger without it.
- The long-lived summary reports *cumulative* bytes per site, not live bytes. Harmless
  for sites that allocate once (it reads 1.001 GiB where the peak summary reads 1.000),
  but it would overstate any site that resizes repeatedly.
- **The site-attribution instrument has a context ceiling, and it is well below the one
  we now serve.** `torch.cuda.memory._record_memory_history` OOMs the *host* at the
  allocation count a ~256K-token prefill produces, so every per-site number in this note
  is from a ~100K prompt. Runs at capacity can be observed (they complete, and
  `profile-completion.py`'s `live` mode reports rate) but not attributed. Anything claimed
  about where bytes go at full context is therefore an extrapolation from the shape at
  100K — defensible now that nothing in the prefill path is sized by context, and not
  before.

## The two external instruments agree — on headroom, not on "used"

`torch.cuda.device_memory_used` reads consistently ~421 MiB higher than `nvidia-smi`'s
usage column, which is what first looked like an instrument bug. It is not. The board is
16303 MiB (15.92 GiB) but CUDA offers vLLM only 15.51 GiB; the 421 MiB difference is
driver reserve. `device_memory_used` counts that reserve as used and measures against
the board total. `nvidia-smi`'s column and vLLM both work in the 15.51 GiB CUDA frame.

Subtract each from its own total and they agree to within 1 MiB on **all nine
snapshots**:

| run | snapshot | `device_memory_used` | headroom vs 15.92 | nvidia-smi | headroom vs 15.51 |
|---|---|---|---|---|---|
| TQ 4bit_nc 0.86 | startup | 14.875 | 1071 MiB | 14810 MiB | 1072 MiB |
| TQ 4bit_nc 0.86 | post-chat | 15.631 | 297 | 15584 | 298 |
| Triton fp8 0.98 | startup | 15.728 | 198 | 15684 | 198 |
| Triton fp8 0.98 | post-chat | 15.849 | 74 | 15808 | 74 |
| FlashInfer fp8 0.96 | startup | 15.769 | 156 | 15726 | 156 |
| FlashInfer fp8 0.96 | post-chat | 15.908 | 13 | 15868 | 14 |
| TQ 4bit_nc | OOM | 12.098 | 3916 | 11966 | 3916 |
| Triton fp8 | OOM | 11.103 | 4934 | 10948 | 4934 |
| FlashInfer fp8 | OOM | 11.473 | 4555 | 11326 | 4556 |

**Track headroom, never "used".** The two instruments disagree only about where zero is,
and neither is wrong. Any comparison that mixes them by absolute occupancy inherits a
421 MiB error.

That table also states the operating problem plainly: FlashInfer at its "safe" 0.96
finished a single chat **14 MiB from the wall**. "The highest utilization that does not
OOM" is not a stable property of a configuration — one more JIT-compiled kernel and it
is gone.

## The controlled experiment: what each backend costs before KV

From the three forced-OOM runs, where no profiling happens at all. The common base —
weights, rope tables, linear scratch, and a 0.031 GiB exl3 reconstruct buffer live at
the capture — is **10.272 GiB** in all three:

| backend | live peak at OOM | over common base | free at OOM (vLLM's own message) | vs Triton |
|---|---|---|---|---|
| Triton | 10.411 | +0.123 (transients) | 4.82 GiB | — |
| FlashInfer | 10.659 | **+0.385** | 4.45 | −0.37 |
| TurboQuant | 11.274 | **+1.000** | 3.82 | −1.00 |

Two independent instruments — the allocator trace and the free-memory figure in vLLM's
own OOM exception — agree to within 15 MiB. The sites:

- **TurboQuant, 1.000 GiB**: `worker/workspace.py:207 _ensure_workspace_size`, reached
  from [`TurboQuantMetadataBuilder._reserve_workspace`](../deps/vllm/vllm/v1/attention/backends/turboquant_attn.py#L227).
- **FlashInfer, 0.385 GiB**: `flashinfer.py:1037 _get_workspace_buffer <- attn_utils.py:148 init_attn_backend`.
- **Triton, none.** Its +0.123 is genuine transient activity (GDN, exl3 reconstruct) plus
  a 0.031 GiB deep_gemm buffer.

Meanwhile every at-ceiling run reports `consumed memory (weights + non-torch) = 10.46
GiB`. The same number for a backend carrying an extra gigabyte as for one carrying
nothing.

## FlashInfer is the control that proves it is a *window* problem

FlashInfer allocates a 0.385 GiB workspace **twice**, and the profiler sees exactly one:

- `_get_workspace_buffer <- init_attn_backend` — after the profiling window. Invisible.
- `_get_trtllm_workspace_buffer <- flashinfer.py:2362 forward` — allocated during the
  dummy run, so it lands in **peak activation: 0.56 GiB against 0.18 for the other two
  backends**. The delta is 0.38 against an actual 0.385. It is also why FlashInfer's
  first CUDA-graph capture reports 0.46 GiB where the others report 0.07.

Same backend, same buffer, same size, counted or not purely by which side of the
profiling window it was allocated on. **The profiler is not mismeasuring anything. It is
measuring a window that closes before the backends have finished allocating**, and no
amount of care inside that window can fix a consumer that appears after it.

## The budget arithmetic is exact — and two apparent overshoots are not real

Ruled out, because both were previously treated as evidence of drift:

**The printed sum balances to the printed precision, every time.**

| run | consumed | + activation | + KV in use | = | requested |
|---|---|---|---|---|---|
| TQ 0.86 | 10.46 | 0.18 | 2.7 | 13.34 | 13.34 |
| Triton 0.98 | 10.46 | 0.18 | 4.56 | 15.20 | 15.20 |
| FlashInfer 0.96 | 10.46 | 0.56 | 3.86 | 14.88 | 14.89 |

It balances because [gpu_worker.py:600](../deps/vllm/vllm/v1/worker/gpu_worker.py#L600)
folds the CUDA-graph *estimate* into `peak_activation_memory`. Adding the separately
printed *actual* graph figure therefore double-counts it. That is the source of the
"0.11 GiB past what was asked for" recorded at `gpu_memory_utilization=0.88` on
2026-09-10 — an artifact of reading the printout, not a measurement.

**The `--kv-cache-memory=` recommendation is not an instrument for overshoot.** It sits
~0.18 GiB below what was actually allocated in every run, which looked like the engine
confessing how far it had overrun. It is not:
[gpu_worker.py:818](../deps/vllm/vllm/v1/worker/gpu_worker.py#L818) subtracts a
deliberate 150 MiB `redundancy_buffer_memory` plus the actual CUDA-graph memory. Both
are constants of the printing. The line reads its own offset and will do so on every
startup forever.

Once the backend workspaces are accounted for, the residual is **0.08–0.12 GiB** across
all three runs — allocator and context slack, and close to what that 150 MiB buffer
exists to cover. Which means `--kv-cache-memory=<recommended>` is genuinely safe, while
`gpu_memory_utilization` is not: the utilization path omits both the buffer and the
workspaces.

## The profiled window is 512 tokens wide

Worth stating explicitly because it is easy to assume the profile run exercises the
declared context. It does not.
[gpu_worker.py:529](../deps/vllm/vllm/v1/worker/gpu_worker.py#L529) says so in a
comment: `profile_run()` "compiles the model for max_num_batched_tokens", which is 512
in these runs. Nothing in the profiled pass ever executes at max context.

That is the second half of the problem. TurboQuant's runtime prefill transient is
~6144 B/token of *cached* context (0.569 GiB live at 99,923 tokens, against 0.756 GiB of
actual card growth once the allocator's retained segments are counted). In a 512-token
window that is about 3 MB. Invisible for a structurally different reason than the
workspace: not "allocated after the window closed" but "the window never varies the axis
it scales on".

Chat-time growth, same three runs:

| run | chat growth | live peak during chat |
|---|---|---|
| TQ 4bit_nc 0.86 | 774 MiB | 0.612 GiB |
| Triton fp8 0.98 | 124 MiB | 0.105 |
| FlashInfer fp8 0.96 | 142 MiB | 0.105 |

FlashInfer's and Triton's chat peaks are identical — FlashInfer's whole extra cost is
static workspace. TQ's is six times either.

**TQ's row is now 154 MiB and no longer scales** ([`740dd8b6a`](../patches.md)); the
window being 512 tokens wide stopped mattering for this backend because nothing in the
path varies with the axis the window cannot vary. The section stands as the general
statement of the trap, not as a live defect.

## TurboQuant's reserve is sized by declared context, not served context

The two TQ runs settle this without reading the code. The at-ceiling run auto-fits
`max_model_len` from 262144 down to **150528**; the OOM run keeps **262144**. Both
reserve exactly **1.000 GiB**. Sized by the served length, the first would be 0.574 GiB.

1.000 GiB is 4096 B/token × 262144 exactly, which is worth one caveat: the reservation is
`2 × round_up(max_model_len − 1, block_size) × Hk × D × 2`, and with the logged attention
block size of 3072 that rounds 262143 up to 264192 and predicts 1.0078 GiB, not 1.000.
The observed figure implies `kv_cache_spec.block_size` divides 262144 and is therefore
not the 3072 in the log. The exact 4096 B/token was not reconciled against the spec's
`head_size` (the code notes it is a padded `effective_head_size`, not the model's
head_dim), and nothing here depends on it — the load-bearing claim is which *input* the
reservation is sized from, and two runs with different auto-fit outcomes and identical
1.000 GiB settle that.

`_auto_fit_max_model_len` does mutate
`model_config.max_model_len`
([kv_cache_utils.py:2176](../deps/vllm/vllm/v1/core/kv_cache_utils.py#L2176)), so the
reserve reads a value that is later revised down by 43% and never revisits it.

Two independent defects that compound rather than cancel:

- **Over-sized**: 1.000 GiB reserved against a served 150528 tokens needing 0.574. Some
  0.43 GiB is dead outright.
- **Uncounted**: the full 1.000 GiB is absent from every field of the budget.

Note the shape that is *not* what happens here: a context-scaled buffer allocated
*inside* the window would be counted at the declared length and overstate the final
cost. That is a real failure mode, but no backend in this dataset exhibits it —
FlashInfer's counted buffer is not context-scaled, and TurboQuant's context-scaled
buffer is not counted.

Only 2 of the 5 buffers the prefill path uses are covered by the reserve at all. The
three `_continuation_prefill` allocations (0.189, 0.190, 0.190 GiB at ~100K) are fresh
on top of it.

### The over-sizing was a high-water mark, and it is fixed

Settled 2026-09-12 with `VLLM_DEBUG_WORKSPACE=1`, no code change. The whole startup
logs exactly **two** resizes, and both land a second before auto-fit:

```
08:20:34 Resized workspace from 'turboquant_attn.py:243:_reserve_workspace': 0.00 -> 0.76 MB
08:20:34 Resized workspace from 'turboquant_attn.py:259:_reserve_workspace': 0.76 -> 1024.00 MB
08:20:35 Auto-fit max_model_len: reduced from 262144 to 150528
```

Neither hypothesis this note recorded is right on its own, and the fix is neither
deferring a call nor solving a fixed point. The builder is constructed **twice**:

- **First by the CUDA-graph memory profiler**, which stands up a full set of builders
  against a minimal KV cache, measures capture, and throws them away. It runs *after*
  the memory-profiling window closes and *before* auto-fit, so it reserves at 262144.
- **Then by the real `initialize_kv_cache`**, which reads the fitted 150528 and asks for
  588 MB. That read is **fresh, not stale** — and it logs no resize at all, because
  `_ensure_workspace_size` only ever grows.

So the gigabyte is a *discarded* builder's high-water mark. The profiling teardown
clears `attn_groups` and `kv_caches` and never touches the workspace, and growth is
one-way by design: reaching the runtime maximum before `lock_workspace` is exactly what
warmup is for.

**Fixed** in [`881c7345b`](../patches.md): bracket the profiling phase with the
workspace sizes taken on entry and shrink back to them in its teardown, so only growth
that phase caused is given back.

The first version simply released the workspace, which measures the same and is wrong.
`lock_workspace` says in its own comment that the maximum "should have been captured
during warmup/profiling" — growth is one-way *on purpose*, and `profile_run` runs before
this phase and inside the memory-profiling window. Dropping to zero discards its mark
too, and anything that grows the workspace during the profile pass but not during
capture would then grow it after the lock, which is an assertion at first inference
rather than a wrong number. No configuration on this card was found that actually does
that — TurboQuant's mark on entry is zero, and a Qwen3.5-35B-A3B MoE run never touches
the workspace at all — so the narrowing is defensive, taken because the failure it
avoids is a crash and the cost of avoiding it is one list of integers.

Measured A/B on this configuration, same session, patch stashed and unstashed:

| | before | after |
|---|---|---|
| reserve after auto-fit | 1024.00 MB | 588.00 MB |
| card occupancy at startup | 14810 MiB | 14370 MiB (**−440**) |
| card occupancy after a 99,923-token prefill | 15584 MiB | 15164 MiB (**−420**) |
| `max_model_len` | 150528 | 150528 |
| greedy continuation (64 ids) | — | identical |

Two things it does **not** do, both load-bearing for what comes next:

- **It does not buy context, only headroom.** `max_model_len` is unchanged, because
  auto-fit never saw the reservation on either side of the fix. Converting the 440 MiB
  into declared context is `kv-budget-margin`'s hook, not this.
- **It does not change the per-token rate.** 588 MB over 150528 tokens is the same
  4096 B/token as 1.000 GiB over 262144 — the reserve still prices *declared* context,
  it is now merely declared-after-fitting. The table below is unchanged, and removing
  the tax itself was step 3, below.

### And then the sizing itself went away

Step 1 fixed *which* `max_model_len` the reserve reads. It left the 4096 B/token rate
alone, and left the larger term — the ~6144 B/token of runtime transient — untouched.
[`740dd8b6a`](../patches.md) removes both, by not needing the cached context in one
piece at all.

Every query in a continuation chunk attends to *all* of the cached prefix: the causal
mask only starts biting inside the chunk. So the prefix can be cut anywhere and its
partial attentions merged by log-sum-exp, and the chunk is plain causal self-attention
against its own K/V. Both primitives were already in the tree —
`flash_attn_varlen_func(return_softmax_lse=True)` and `merge_attn_states` — and the
dequant kernels needed one argument to cover a slab. The buffers become the slab, the
partials become the chunk, and nothing is sized by the context.

Same model, card and prompt as above:

| | before step 1 | after step 1 | after this |
|---|---|---|---|
| reserve | 1024 MiB | 588 | **96** (a budget, not a shape) |
| occupancy at startup | 14810 MiB | 14370 | **13850** |
| occupancy after a 99,923-token prefill | 15584 | 15164 | **14004** |
| growth during that prefill | 774 MiB | 794 | **154**, and no longer scaling |

1580 MiB back at the peak against the original, on a card whose whole KV cache is
2.65 GiB. Prefill costs ~1% for it: 103.45s against 104.53s, best of three at 100K —
less than the 2–4% the attention alone measures, because the path being replaced also
allocated ~800 MiB per continuation step.

**The decomposition is exact; the arithmetic is not, and the difference is the floor.**
Per call the two implementations agree to 1.0–1.1 bf16 quanta — one representable step,
which is the least a restructuring that outputs bf16 can differ by. Through 20 layers
that reaches 1.06 nats on a *top-20 tail* token, while the top-1 moves 2.2e-03 and the
KL 2.6e-04, with no argmax flips and an identical greedy continuation at 100K. Worth
noting for the gate: `|dlogprob|` max over top-k is dominated by tail tokens and says
almost nothing about distribution here, where KL lands two orders under threshold. The
fast tier does not move at all, because no entry's prompt is long enough to chunk.

### What the one-quantum difference costs in accuracy

Logprobs on one prompt do not answer that, so it was measured on the two tasks
the TurboQuant survey uses, Qwen3-4B, `turboquant_4bit_nc`, chunked prefill at
`max_num_batched_tokens=2048` and prefix caching off so every item re-prefills.
Both tools now record how many calls each implementation served, because the
first attempt at this returned a clean null with the path never executed.

**Both controls -- the same configuration run twice -- came back at 0 discordant
pairs and 100% per-item agreement.** Nothing below means anything without that:
it is what makes a flip attributable to the decomposition rather than to the
harness.

**NIAH**, 32K context, 12 needles x 40 trials = 480 paired outcomes:

| arm | continuation calls | acc | lost | gain | p |
|---|---|---|---|---|---|
| monolithic | 19456 mono | 92.71% | — | — | — |
| monolithic, repeated | 19456 mono | 92.71% | 0 | 0 | control |
| slab @ 1 MiB (~320 merges) | 19520 chunked | 92.50% | 11 | 10 | 1.00 |
| slab @ 96 MiB (~3 merges) | 14400 chunked, 5120 mono | 92.50% | 21 | 20 | 1.00 |

**GSM8K**, 42 shots (8218 tokens), monolithic against the worst-case slab:

| sample | acc | lost | gain | p |
|---|---|---|---|---|
| first 200 problems | 90.50% -> 85.50% | 12 | 2 | 0.013 |
| **200 fresh problems** | **88.50% -> 88.50%** | **6** | **6** | **1.00** |
| pooled 400 | 89.50% -> 87.00% | 18 | 8 | 0.076 |

**The reading.** Chunking reshuffles which marginal items come out right --
4-9% of them -- without changing how many. Every comparison but one has flips
balanced to within a single item.

The exception is worth recording because it looked real and was not. The first
200 GSM8K problems showed -5.00 points at p=0.013, directional at 12 lost
against 2 gained. Three things retired it. A dose-response series found nothing
at 2, 10 and 20 merges, so the loss appeared only at the extreme; the numerical
error is *flat in slab count* (1-2 bf16 quanta from 1 slab to 192 -- the fp32
accumulator and the log-sum-exp weighting make the per-partial bf16 roundings
average rather than accumulate), so there is no mechanism for a merge-count
threshold; and on 200 problems it had never been measured on, the effect was
exactly zero with 6 flips each way. The hypothesis was generated on the first
sample, so the replication is the test.

**What this does not say.** These bound the cost, they do not show it is zero:
+-1.9 points on NIAH and +-2.5 on GSM8K at these sample sizes. Tightening that
is more items, not a different task. And both tasks detect the perturbation
easily at item level against a zero noise floor -- what they cannot resolve is
an accuracy effect smaller than a couple of points.

**Navigation trap, since it cost a wrong patch here.** The live model runner is
`vllm/v1/worker/gpu/model_runner.py` and its helpers under `vllm/v1/worker/gpu/`; the
older `vllm/v1/worker/gpu_model_runner.py` is a still-selectable fallback
(`VLLM_USE_V2_MODEL_RUNNER`, ROCm architectures, no Triton) that reads as the obvious
file and executes in none of our runs. They log as `model_runner.py:` and
`gpu_model_runner.py:` respectively, which is the cheapest way to tell from a log which
one ran. Both carry the fix.

### What it costs, in the units the appliance sells

| config | B/token KV | B/token workspace | effective |
|---|---|---|---|
| TQ 4bit_nc, before | 18,824 | 4,096 | 22,920 |
| **TQ 4bit_nc, now** | **18,824** | **0** | **18,824** |
| fp8 (Triton) | 35,003 | 0 | 35,003 |
| fp8 (FlashInfer) | 35,461 | 0 | 35,461 |

TurboQuant's gross saving over fp8 is 16,179 B/token. The reserve used to spend 4,096 of
it back — **a quarter of the value proposition, going into a buffer nobody was
accounting for**, before any runtime transient was counted. Since
[`740dd8b6a`](../patches.md) the reserve is a 96 MiB constant and the per-token column
is zero, so the whole 16,179 survives to the operator. The constant is still not in the
budget; that is `kv-budget-margin`'s declaration hook, and a constant is the easy case
for it.

## What is accountable and what is not

The two consumers fail for different reasons, and only one of them is a measurement
problem:

- **Context-scaled startup statics** (TQ 1.000 GiB, FlashInfer 0.385 GiB) are
  declarable. No profiling window can catch an allocation that happens after it, so the
  fix is a declaration, not a better measurement.
- **Context-scaled runtime transients** (TQ's ~6144 B/token of cached context) are not
  accountable at any acceptable price. Reserving headroom for them means setting aside
  8 KB/token × 262144 ≈ 2 GiB against a prefill that may never run — worse than the
  disease on a 16 GiB card. This one has to be engineered away rather than budgeted for.

**It has been**, for TurboQuant, in [`740dd8b6a`](../patches.md): the cached prefix is
attended in slabs and merged by log-sum-exp, so neither the reserve nor the transient
is sized by context any more. Both bullets above therefore now describe TurboQuant only
as history — what is left of it is a 96 MiB constant, which the first bullet's
declaration hook handles trivially. The shape of the argument stands for any backend
that grows one: a context-scaled transient cannot be budgeted for, so it has to stop
existing.

### A third class: image-scaled, and the profiler is honest about it (2026-09-12)

The two classes above are both *context*-scaled. Multimodal adds one scaled by **pixels**,
and it behaves differently from either: the profiler does measure it — `profile_run` runs
the real encoder over a dummy item inside the `memory_profiling` window, and the peak is
`allocated_bytes.all.peak`, so nothing is hidden. The failure is upstream of the
measurement.

**The budget is derived from the checkpoint, and one flag lies about it.**
`encoder_cache_size = max(max_num_batched_tokens, max_tokens_per_mm_item)`, where
`max_tokens_per_mm_item` is `size.longest_edge / (patch_size * merge_size)^2` from
`preprocessor_config.json`. Stock Qwen3.8 ships `longest_edge: 16777216`, patch 16,
merge 2 → **16384 tokens**, 65536 pre-merge patches, largest buffer `[65536, 4304]` bf16
= 564,133,888 bytes. Left alone, profiling that starves KV to 0.21 GiB and the engine
will not start.

`--limit-mm-per-prompt`'s `width`/`height` appear to fix this and do not: they are
`ImageDummyOptions`, read only by the profiling dummy generator, while `count` in the same
dict is enforced. So they shrink the *budget* and not the *image* — a 512x512 "limit"
budgets 256 tokens and then serves an 11844-token photo, 46x over, and the OOM lands
mid-request after a profile that was correct about a request that never arrived. The
enforcing knob is `--mm-processor-kwargs '{"max_pixels": N}'`, which reaches
`smart_resize` from inside the same `_get_vision_info` that computes the profiling token
count, so the two cannot diverge.

**And `peak activation` is the wrong instrument for sizing it.** Cutting `max_pixels` 4x
moved the reported peak 0.44 → 0.41 GiB, because it is a `max()` over the run and the
decoder's chunked prefill sets it. The encoder's requirement hides underneath, which is
how a cap that looks affordable against that number OOMs in the tower anyway — twice, at
`max_pixels` 4194304, including once with KV pinned to vLLM's own recommendation.

**Unresolved:** why the real encoder exceeded its profile at that cap. The served image
was *smaller* than the profiled dummy (16060 vs 16384 patches) and it still wanted ≥36 MiB
more than was left. Fragmentation is the standing suspect — KV is not allocated during
profiling, so the allocator has 2.2 GiB of slack to satisfy the encoder from, and 134 MiB
sat "reserved but unallocated" at the failure — but this is a hypothesis, not a
measurement. `exl3-memprof` is the instrument and has not been pointed at it.

Sizes, the working configuration and the reproduction are in
[media-encoders.md](media-encoders.md).

### The search this needs already exists

The natural objection to a declaration hook is that the backend would have to learn how
its own footprint scales with context, or that the sizer would have to profile at
several candidate lengths and hope the result interpolates. Neither is required.

`_reserve_workspace` **already computes the scaling function**. It is
`2 × round_up(max_model_len − 1, block_size) × Hk × D × 2` — linear in context with a
rounding step, written down, in the backend, today. Exposing it as a queryable
`get_workspace_bytes(vllm_config)` gives the sizer the coefficient; the backend gains no
knowledge, it only stops spending it silently. Note that `_reserve_workspace` makes *two*
`get_simultaneous` calls and only the second is context-scaled — the first sizes decode
split buffers from `max_num_seqs`/`num_heads`/`max_num_splits`. So the hook returns a
fixed part and a per-token part, not a single number.

And the consumer for that hook is already built.
[`estimate_max_model_len`](../deps/vllm/vllm/v1/core/kv_cache_utils.py#L901) and
[`_estimate_max_model_len_from_groups`](../deps/vllm/vllm/v1/core/kv_cache_utils.py#L2087)
binary-search over candidate context lengths right now — the auto-fit line in every
startup log is their output. They search by temporarily setting `max_model_len` and
*asking for a size* (`max_memory_usage_bytes`), not by running anything: roughly twenty
iterations of arithmetic, no forward passes, no interpolation, no linearity assumption.
They simply only ask the **KV cache spec**, never the attention backend.

Summing a backend hook into `_max_memory_usage_bytes_from_groups` puts backends inside a
search that already runs on every startup, and because the search evaluates the real
expression at each candidate, the `round_up` step comes along for free — which is
exactly what interpolating between profiled points would have got wrong. Lifting the
150 MiB `redundancy_buffer_memory` into the utilization path as well would make
`gpu_memory_utilization` mean what it says on all three backends.

The closed form is available too, if a search is unwanted: with both terms linear,
`L = (budget − fixed) / (b_workspace + b_kv)`, which for TQ is `budget / 22,920`.

## The payoff, and the term that was hiding behind it (2026-09-12)

`turboderp/Qwen3.8-27B-exl3@3.00bpw` with `turboquant_4bit_nc` now serves **the model's
full declared 262144 context on the 16 GiB card** — the cache holds 264,993 tokens and
auto-fit prints *"full model context length 262144 fits in available GPU memory"* instead
of a reduction, for the first time on this model. That is the transient work's dividend in
the units the appliance sells, and it needed `gpu_memory_utilization=0.975`: a number the
operator has to arrive at by hand, which is `kv-budget-margin`'s entire case.

**And it serves, not just declares**: a 257,549-token prompt — 98.2% of the declared
context — completes on this configuration at 665.65 t/s of prefill, 387 s to first token.
That is the check this ground exists to fail, since a budget that profiles cleanly and
then dies at first inference is exactly what `kv-budget-margin` is about; it passes at
capacity, with the caveat in the method notes that no *profiled peak* can be taken at that
length.

The full command is in [turboquant-kv.md](turboquant-kv.md) "The configuration that
superseded it"; it is the run script's verified line with the utilization raised, plus
`--max-num-batched-tokens 512` and `EXL3_BLOCKQ_ON_LOAD=1`, which loads weights at
10.24 GiB.

Reproducing it from that script turned up a consumer nobody had priced: **a cold
torch.compile cache costs 0.59 GiB of budget, which is 35K tokens of declared context.**

| run | compile cache | engine | peak activation | KV | auto-fit | KV tokens |
|---|---|---|---|---|---|---|
| A | cold (compile+save) | child | 0.80 GiB | 3.88 GiB | 262144 → 224256 | 227,094 |
| B | cold (compile+save) | child | 0.77 | 3.91 | 262144 → 227328 | 230,169 |
| C | disabled | in-process | **0.18** | **4.48** | **full 262144 fits** | **264,993** |
| D | disabled | child | 0.18 | 4.48 | full fits | 264,993 |
| E | **warm** (`Directly load`) | child | 0.18 | 4.48 | full fits | 264,993 |

All rows `--gpu-memory-utilization 0.975`; B–E at `--max-num-batched-tokens 512`, A at the
default 2048. C reproduces the operator's run byte-for-byte. In every row `consumed memory
(weights + non-torch)` is 10.45–10.46 GiB and CUDAGraph memory is 0.04 GiB, so **nothing
but the activation term moves.**

Three findings, largest first:

- **A cold-cache launch declares 35K less context than a warm one, and keeps it for the
  life of the process.** E is the control that makes this attributable: the *loaded*
  artifact costs nothing, so the 0.59 GiB is a high-water mark left by compiling and
  saving. It is charged because `profile_run()` runs *inside* the profiling window
  ([gpu_worker.py:553](../deps/vllm/vllm/v1/worker/gpu_worker.py#L553)), that window
  resets peak stats on entry
  ([mem_utils.py:291](../deps/vllm/vllm/utils/mem_utils.py#L291)), and the activation term
  is `torch_peak - torch_allocated` — so inductor's compile-time benchmarking (this config
  runs with `benchmark_combo_kernel: True`) sets the mark that sizes the KV cache. **Same
  failure mode as the TQ reserve's discarded builders**: machinery that is not inference
  setting the high-water mark that auto-fit then reads. The operator-visible version is
  that the first launch after any version or flag change silently serves less context than
  every launch after it — and that `VLLM_DISABLE_COMPILE_CACHE=1`, which is set in this
  box's `~/.bashrc` and looks like a debugging leftover, is load-bearing for the
  milestone above.

  **Downstream already pays for this, and the dev box is the reason we did not know.** The
  appliance project hit it independently and works around it with warmup runs; its managed
  environment does not set `VLLM_DISABLE_COMPILE_CACHE`, so it meets the cold path the way
  an operator does, while every measurement taken here has been on the cheap path. So the
  finding is not "nobody has seen this" — it is that the workaround lives downstream and
  the accounting lives here, and neither side could see the other's half. Two consequences:
  a warmup run is the correct mitigation today for anything that must declare context
  reliably, and the dev environment's exemption should be treated as a blind spot in this
  note's method, not a convenience.
- **`VLLM_ENABLE_V1_MULTIPROCESSING` does not affect the budget at all** — C against D is
  byte-identical, in-process against child `EngineCore`.
- **`--max-num-batched-tokens` barely affects it either**: A against B is +3,075 tokens
  for a 4x smaller chunk, because logits are profiled one row per request, not per batched
  token. The older `chunk x vocab` claim is corrected in
  [turboquant-kv.md](turboquant-kv.md).

For `kv-budget-margin` this is a term no backend declaration can cover, because no backend
owns it: the candidate fix is to stop the profiler reading a mark set by the compiler —
reset peak stats after compilation and before the measured forward, or compile outside the
window. It is upstream's to take, and unlike the workspace hooks it is a bug rather than a
missing feature.

## The ceiling is predictable, which is what makes the item closable (2026-09-12)

The operator's benchmark is `gpu_memory_utilization = free/total` at startup — 15.28/15.51
= **0.9852** on this card — because vLLM sizes the budget as `total x util`, so that ratio
is the largest request that does not promise memory the card never had. Every backend's
ceiling then follows from one term:

    util_max(backend) = (free_at_startup - unseen_post_window) / total

where `unseen_post_window` is what that backend allocates after the profiling window
closes. Checked against all three backends on this model:

| backend | unseen | predicted | observed |
|---|---|---|---|
| Triton fp8 | none | 0.9852 | **starts at 0.985**: KV 4.64 GiB, 141,020 tokens |
| TurboQuant tq4 | 96 MiB reserve | 0.9791 | 0.975 serves, 0.98 OOMs at startup |
| FlashInfer fp8 | 0.385 GiB workspace | 0.9568 | 0.96 serves, **0.975 OOMs** |

The FlashInfer failure at 0.975 is the sharpest of the three because it names its own
mechanism: `allocate_kv_cache` asks for 4.07 GiB with 4.03 free
([utils.py:411](../deps/vllm/vllm/v1/worker/utils.py#L411)), and the process holds 11.47
GiB before KV against the 11.03 the budget assumed — a 0.44 GiB under-measurement, its
0.385 workspace plus slack. **The budget was not wrong about arithmetic; it was wrong
about the backend.**

**The model's own residual is ≤0.05 GiB, which is the number that decides the item.** That
is 0.3 utilization points, so the answer is not "leave a few hundred MiB of slack": a
per-backend declaration plus a margin in the tens of MiB reaches the benchmark on all
three backends. It also demotes the cheapest candidate in `kv-budget-margin` — the 150 MiB
`redundancy_buffer_memory` over-reserves for TurboQuant by 54 MiB, under-reserves for
FlashInfer by 235, and costs Triton 150 MiB it does not need. It is a fallback for
backends that decline to declare, not the fix.

Two classes stay outside any workspace hook, and they bound how literally "no OOM in any
configuration" can be read:

- **Non-torch growth after the snapshot.** The gap between `free_at_startup` and what the
  allocator later reports as capacity is context, not tensors — JIT kernel loading is the
  suspect, and FlashInfer loads the most. A hook returning tensor bytes cannot see it;
  pre-warming kernels before the snapshot could, and a small margin covers it meanwhile.
- **Request-shaped allocations.** The profiled window is 512 tokens wide, so a logprobs
  request at capacity allocates against headroom nobody reserved. That is admission
  control, not a budget term, and it is the one part of the ideal outcome the profiler
  cannot deliver.

## Declaring the reserve: what it fixed, and the term it uncovered (2026-09-12)

[`6ac849972`](../patches.md) gives `AttentionBackend` a
`get_reserved_workspace_bytes(vllm_config, kv_cache_spec)`, default zero, and
subtracts it from the KV budget before auto-fit runs. TurboQuant implements it by
pricing the *same* reservation sets its builder hands to the workspace manager — one
expression, two callers — because a declaration that drifts from the allocation is worse
than none: the budget would be confidently wrong rather than merely blind.

It declares **96.00 MiB**, and `VLLM_DEBUG_WORKSPACE` shows the builder taking exactly
that (`0 -> 0.76 -> 96.00 MB`, the max over the two sets, not their sum).

| util | before | after |
|---|---|---|
| 0.975 | 4.48 GiB KV, 264,993 tok, serves | 4.39 GiB KV, context clamped just under full |
| **0.98** | **OOM at startup** | **4.46 GiB KV, full 262144, 264,993 tok, 80,793-token prompt served in 79.7 s** |
| 0.985 | OOM in startup warmup, 23 MiB free | starts, full context, 267,842 tok — **first inference OOMs** |

**The safe ceiling moved 0.975 → 0.98 and the declared context did not change**: 264,993
tokens either way, so the 96 MiB comes out of headroom nobody was using rather than out of
context. The knob is now honest one step further up.

**It is not a double count**, which was the first thing to rule out since
[`881c7345b`](../patches.md) has the profiling builders allocate and then shrink back.
Control: peak activation is 0.18 GiB whether the reserve is 96 MiB or the monolithic
path's 1032 MiB (`tq_prefill_workspace_mib=0`), so the builders' mark never reaches the
measured peak — and in that configuration the declaration follows the reserve to 1032 MiB
and auto-fit cuts context to 199,680, which is the hook demonstrating it tracks the
allocation rather than a constant.

### The last term was ours, and pooling it reached the benchmark

At 0.985 the declaration alone was not enough: the engine started, sized the full context,
and died in the *plugin's* reconstruct path. A capture during a 30K prefill priced the
whole transient peak at **107 MiB** and named the owners — 29 MiB for the decoded weight
tile, 27 MiB for the rotated activations, both re-requested on every call, plus a 31 MiB
output that escapes and cannot be pooled.

Pooling the two ([`0184007`](../vllm_exl3_plugin/ops.py), `EXL3_SCRATCH_POOL=0` restores
per-call allocation) is the same move as declaring a static, done one level down: a
transient nobody can see becomes a buffer the profiler *does* see. The capture shows the
conversion rather than asserting it — both sites leave the inference peak and appear as
long-lived allocations of 0.027 and 0.029 GiB, the inference peak falls to **101 MiB**
whose largest single site is now `triton_turboquant_decode` at 85 MiB, and the budget's
`peak_activation` drops **0.18 → 0.16 GiB**.

What makes it safe to hold rather than merely cheaper is an invariant worth stating: the
pool's high-water mark is set by the widest chunk, which is `max_num_batched_tokens`, and
that is exactly what the profile run uses — so the pool cannot grow after profiling. A
transient bounded by something the profile run exercises is a static in disguise.

**Result: `gpu_memory_utilization=0.985` — `free/total` on this card, the most the knob can
honestly ask for — serves this configuration.** Declared context 262144 with 264,993 tokens
of cache, an 80,793-token prompt in 80.0 s, and **242,420 tokens (92.5% of capacity) in
355.1 s**. Prefill throughput is unchanged by the pooling (1161 against 1167 t/s at 30K).

The benchmark is reached for *this* backend and model, not in general: FlashInfer still
carries 0.385 GiB it does not declare, and nothing but TurboQuant implements the hook.

### The ratio does not have to be discovered, only applied

Worth correcting an earlier framing here: the maximum is not hidden. Every startup prints
`Free memory on device (15.28/15.51 GiB) on startup`, and that ratio — 0.9852 — *is* the
ceiling, because vLLM sizes the budget as `total x util` while only `free` is actually
available. Any invocation will do: across 15 runs on this box spanning three attention
backends, two KV dtypes, utilizations from 0.86 to 0.985, in-process and child engines,
and cold and warm compile caches, the line reads **15.28/15.51 every time**. The 0.23 GiB
gap is a fixed per-process cost (CUDA context plus driver reserve), not a property of the
model or the configuration.

So what is missing is not a measurement but its application — nothing computes
`free/total` and uses it, so every operator types a number that is already on their screen.
Two places it could be applied, and they have different costs:

- **`gpu_memory_utilization=auto` in the engine**, from the init snapshot it already takes.
  This is [[autosize-against-thresholds]] applied to the knob itself: the inputs are in
  hand before the value is needed. Costs a fork patch and the obligation that comes with it.
- **The appliance computing it before launch** (NVML free/total), which costs nothing in
  the fork and is where single-tenant assumptions belong anyway — "claim everything
  currently free" is a deployment policy, not an engine default.

One caveat either way: `free` is read *after* this process's CUDA context exists, and
non-torch memory can still grow afterwards — FlashInfer's JIT loading was measured doing
exactly that. A backend that grows its context after the snapshot needs that allowance in
bytes, which is the one place a margin is genuinely unavoidable.

#### An external probe does not reproduce the engine's number (measured 2026-09-12)

The obvious appliance implementation — read free/total before launch — lands short, and
how short depends on which API it asks:

| what is measuring | free | total | ratio | vs the engine's 0.9852 |
|---|---|---|---|---|
| NVML / `nvidia-smi`, no CUDA context | 15.507 | 15.921 | **0.9740** | −1.1 points (~0.18 GiB unused) |
| `torch.cuda.mem_get_info`, bare torch context | 15.2355 | 15.5082 | **0.9824** | −0.3 points (~0.045 GiB unused) |
| vLLM's init snapshot | 15.28 | 15.51 | **0.9852** | — |

Two independent reasons, and they are worth separating because one of them is a trap:

- **The totals are different numbers.** NVML reports 15.921 GiB; CUDA reports 15.508. The
  421 MiB between them is driver/ECC reserve that CUDA never offers. Mixing the two — NVML
  `free` over CUDA `total` — gives 0.9998 and would over-claim by the whole context. Use
  one source for both terms or neither.
- **`free` is a property of the process that will run it.** It is read after that process's
  own CUDA context exists, and the context's size depends on which libraries have loaded.
  A bare torch probe's context is *larger* than vLLM's at snapshot time, which is why it
  reads 45 MiB low.

Both external readings err *downward*, which is the safe direction — an appliance using the
torch-based probe leaves ~45 MiB unused and never over-claims. It is also perfectly stable:
three consecutive probes returned 15.2355/15.5082 to four decimals. So the probe is viable
with a calibration offset, and exact only from inside the engine. Given the whole exercise
was to recover the last half point of utilization, that argues for `auto` in-process rather
than a number passed in — but a probe run close to launch, using CUDA's API rather than
NVML, is a defensible 0.3-point compromise that needs no fork patch.

## FlashInfer: both workspaces are live, and the default floor is the real cost (2026-09-12)

FlashInfer now declares its workspace too ([`f8f66be1b`](../patches.md)), sharing the
sizing expression with `_get_workspace_buffer` the same way TurboQuant does. The result is
worth stating precisely, because it is *not* the same kind of win:

| config | KV | tokens | peak activation |
|---|---|---|---|
| 0.96, undeclared (the hand-found ceiling) | 3.86 GiB | ~116K | 0.56 GiB |
| 0.975, undeclared | — | — | **OOM in `allocate_kv_cache`** |
| **0.985, declared** | 3.83 GiB | 114,343 | 0.54 GiB |
| **0.985, declared, 96 MiB workspace floor** | **4.41 GiB** | **134,744** | 0.25 GiB |

**Declaring bought safety, not capacity** — 3.83 GiB against the 3.86 the hand-tuned 0.96
produced. That is the honest shape of the trade: a declaration surfaces what a backend was
already taking, so it converts a hidden subtraction into a visible one. Where TurboQuant's
reserve was 96 MiB against unused headroom, FlashInfer's is 394 MiB, and the utilization
points recovered (0.96 → 0.985 is 0.39 GiB) almost exactly cancel it.

**The `init_attn_backend` workspace is not dead, so there is no deletion to take.** That
hypothesis is retired: introspecting a live engine after a real request shows
`_workspace_buffer` at 394 MiB with `_prefill_wrapper` **set**, `_decode_wrapper` and the
cudagraph wrappers empty, and the module-global `trtllm_workspace_buffer` also at 394 MiB.
The two are split by phase — prefill runs through the wrapper, decode through trtllm — and
both are live in the same process. FlashInfer costs **788 MiB** here, of which the budget
saw half.

**What is actually recoverable is the floor.** Both buffers sit at
`VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE`'s 394 MiB default while this fork's own estimate of
the need — `max_num_batched_tokens x num_qo_heads x head_dim x 16` — is **48 MiB** at a
512-token chunk (24 heads, head_dim 256). Lowering the floor to 96 MiB gives **+20,401
tokens, +18%**, and serves a 121,448-token prompt. The estimate is a lower bound the fork
already computes and raises the floor *to*; lowering the floor is the operator's call,
because FlashInfer hard-errors rather than growing when a workspace is too small, and the
estimate scales with chunk and head geometry (768 MiB at an 8192-token chunk). So this is a
knob to set per configuration, not a default to change.

## The extensible KV cache's margin (2026-11-22)

vLLM 0.34 sizes the KV cache after warmup, from what is free, and keeps back the sizing step's transient plus a
margin. As shipped that was `max(T, G) + max(floor, 0.75 x max(T, G))`: T the allocated peak the step measured, G
torch's reservation growth across it, 0.75 from upstream's GB200 runs ("adversarial workloads reached up to 45%",
workloads unnamed). On a 16 GiB card with an expert cache every kept byte is a slot, so the margin's job was
measured rather than taken.

`tools/memory/margin_scan.py` runs the engine in-process with the extensible cache at lowered utilization, so torch's
cap does not clip demand, and drives hostile phases: a long prefill to `--max-model-len`, concurrent sampling, prompt
logprobs, n=4, JSON guided decoding, prefix-cache hits, images. It reports per phase the growth of torch's reserved
and allocated memory and of non-torch memory past the post-startup baseline. 16 GiB RTX 5060 Ti, 64K unless noted,
GiB; "new keep" is the formula below, at this card's floor of 0.31 and non-torch share of 0.16:

| config | allocator | T | G | serving worst (reserved) | old keep | new keep |
|---|---|---|---|---|---|---|
| Qwen3-0.6B (8K batches, 32K prompt) | default | 0.20 | 0.32 | 0.42 | 0.63 | 0.51 |
| Qwen3.6-35B-A3B 4.00bpw | default | 0.30 | 0.83 | 0.67 | 1.45 | 1.07 |
| | expandable | 0.30 | 0.20 | 0.24 | 0.61 | 0.61 |
| Laguna-XS-2.1 4.00bpw | default | 0.37 | 0.75 | 0.64 | 1.31 | 0.98 |
| | expandable | 0.37 | 0.27 | 0.29 | 0.68 | 0.68 |
| gemma-4-26B 2.54bpw | default | 0.88 | 0.77 | 1.03 | 1.54 | 1.54 |
| | expandable | 0.86 | 0.92 | 1.14 | 1.61 | 1.50 |
| Qwen3.8-27B 3.00bpw TurboQuant | default | 1.12 | 0.48 | 0.39 | 1.96 | 1.96 |
| | expandable | 1.12 | 0.41 | 0.33 | 1.96 | 1.96 |
| Qwen3.6-35B-A3B serving config, 256K, offloaded experts | default | 0.86 | 2.11 | 1.98 | 3.69 | 2.48 |
| | expandable | 0.86 | 0.87 | 0.84 | 1.52 | 1.50 |

Two different excesses sit in there. **Allocation** past T is real: long-context prefill builds shapes the sizing
step never runs (gemma +18-24%, Qwen3-0.6B +30%, upstream's 45%), and it is the same with expandable segments on.
**Reservation** past allocation is fragmentation, and serving never grew it past what the step measured (G); the
worst phase was always the long prefill. So the margin belongs on T, and G needs only headroom:

    keep = max(T + max(floor, 0.75 x T), 1.1 x G + non-torch share)

That is the fork's `kv_cache_keep_bytes` (`6b2557b4`), with the fraction since lowered to 0.5 (below). The
smallest slack over worst serving growth is Qwen3-0.6B's 0.09 GiB, where G sets the keep. The serving config at 256K went from 3.69 GiB kept to 2.48, and from 105 to 126 expert-cache slots a layer
(late slots, [expert-cache.md](expert-cache.md)), all phases served, with a 262K-token prefill growing torch 1.98.

**Expandable segments** take G down to about T (the table's expandable rows), which is why the fork now turns them on
by default where it is safe (`f6f5443b`): torch carries the #196258 fix and there is no tensor parallelism
([vllm-patches.md](vllm-patches.md)). The serving config then keeps 1.51 GiB and gets 144 slots, all phases served.
Without the fix the default allocator is the conservative best effort, and the plugin refuses the one unsafe
combination outright (`allocator_safety.py`).

**The fraction on T: 0.75 to 0.5 (2026-11-25).** The 0.75 was upstream's, against an excess of up to 45%. Scanned
again on Qwen3.6-35B-A3B 2.00bpw-H5 (resident, nvfp4 KV, 64K, 0.88) across batched-token budgets, so T itself
grows:

| max_num_batched_tokens | T | G | serving worst (reserved) | worst allocated | keep at 0.75 | keep at 0.5 |
|---|---|---|---|---|---|---|
| 2048 | 0.32 | 0.24 | 0.24 | 0.26 | 0.63 | 0.63 |
| 8192 | 0.89 | 1.02 | 0.98 | 0.91 | 1.56 | 1.33 |
| 16384 | 1.70 | 1.69 | 1.92 | 1.67 | 2.97 | 2.55 |

Allocation stayed within 2% of T at every budget; the worst phase was again the long prefill, and its growth past
T was reservation, which the G branch covers. The excess does not grow with the budget, so 0.75 x T kept the most
where it was least needed. 0.5 sits above every allocation excess measured here (30% at most) and upstream's 45%.
Over the table above it changes only rows where T decides: gemma to 1.32/1.29 (slack 0.29/0.15, the tightest it
moves), the 27B to 1.68, the 256K expandable config to 1.29. A 3.05 GiB peak (the throughput-mode offload case)
gets back 0.76 GiB.

`bench/run.py margin-check` now serves the tightest of these at the shipped keep with the hostile phases and
fails before the margin runs out (an allocated peak past 80% of the allocator's room); worst as shipped is 69%
([bench/README.md](../bench/README.md#the-kv-cache-margin)).

## WSL: WDDM's budget and silent paging (2026-11-26)

Under WSL, CUDA allocations go through WDDM, and its video memory manager gives each process a budget: dedicated
VRAM less what everything else on the card holds, the Windows desktop included. Past it nothing fails.
`cudaMemGetInfo` reads 0 free, allocations keep succeeding, and the overflow is demoted to system memory. While
under it, `cudaMemGetInfo`'s free figure is exactly budget minus usage, so vLLM's startup sizing sees the desktop
correctly; the hazard is the budget moving afterwards. It does that on its own (11.08 -> 10.83-10.97 GiB during one
idle test, 11.08 -> 10.88 in five seconds under load), and any Windows app can claim VRAM at any time.

Measured on godel (RTX 3060, 11.83 GiB dedicated), 512 MiB chunks allocated one at a time, each step timing a
read+write sweep of everything held and a pinned 256 MiB host-to-device copy:

| past budget | sweep | pinned H2D | CUDA free |
|---|---|---|---|
| -0.60 GiB | 323 GB/s | 24.4 GB/s | 0.60 |
| -0.08 | 328 | 24.5 | 0.08 |
| +0.46 | 282 | 24.2 | 0.00 |
| +0.96 | 214 | 24.4 | 0.00 |
| +1.96 | 98 | 24.1 | 0.00 |

So what slows is demoted VRAM, not the copy path. That is the shape of a 2026-11-25 MoE+MTP bench "regression" on
the same card: Qwen3.6-35B-A3B at 30% residency, 3x TTFT and S4 TPOT 58 -> 83 ms, per-row UVA decode unchanged, on a
software stack identical to the good run. Its ~10.6 GiB footprint sat within ~0.3 GiB of a budget that moves by
that much.

**It is visible from inside.** WSL's DXCore (`/usr/lib/wsl/lib/libdxcore.so`, mounted into GPU containers too)
answers `AdapterMemoryBudget` for the local segment group, and its `currentUsage` counts this process's CUDA
allocations exactly (held plus ~0.37 GiB of context). `vllm_exl3_plugin/wddm_budget.py` polls it from the worker
once a second, ctypes only, and logs `WDDM budget exceeded` on crossing, again when the overshoot grows by 0.25
GiB or every 5 minutes while it lasts, and `WDDM budget recovered` with the duration and the worst overshoot.
Watched firing on godel against real allocations. WSL gives CUDA and DXCore different LUIDs for the same card
(`cuDeviceGetLuid` against DXCore's `InstanceLuid`), so the adapter is the one whose usage covers what torch holds;
when none or several do, the monitor stays off and says so.

**It reports and does not hold anything back.** Headroom against a second consumer is the operator's policy, and
`gpu_memory_utilization` is the instrument for it. With the monitor, demand paging turns from a silent slowdown
into a degraded mode that announces itself, where a bare-Linux box would OOM. A bench run that logs the warning
is invalid rather than a regression.

**Host RAM has the same blind spot (2026-11-26).** A WSL VM's memory is one Windows process, and the guest's page
cache is part of it: the guest counts its cache as available, Windows sees it as the VM's working set and can only
compress or page it. vLLM's lazy loader reads every tensor through the page cache (safetensors' `get_tensor` copies
out of its mapping: 200 untouched trellises, 100 MiB, left 161 MiB resident), so a loaded checkpoint stays cached at
about its size -- 18.7 GiB of Qwen3.6-35B-A3B 4.00bpw beside its 11.8 GiB of pinned host rows. On godel, with the VM
given 24 GiB against 22.5 free on the host, that alone overcommitted Windows. The plugin now releases the
checkpoint's page cache after loading under WSL (`EXL3_DROP_CHECKPOINT_CACHE`, vLLM's own `drop_checkpoint_cache`):
18.70 GiB cached -> 0.00, load time and logprobs unchanged; WSL's free page reporting then returns the pages. Reading
hosted rows with O_DIRECT instead was tried and does not help: the loader has already read them by the time the
plugin sees them, so it only adds a second read. Keeping them out of the cache entirely would mean keeping vLLM's
iterator from reading them, which is a larger change than the problem now needs.

## The host margin (2026-11-26)

The expert host quota leaves a margin of host RAM free, for what the engine allocates after the quota is decided.
It was the larger of 4 GiB and a tenth of RAM, a round number that measured nothing, and on a 20 GiB WSL VM it kept
a 14 GiB host tier from fitting. Measured instead: `MemAvailable` sampled every 0.25 s from the quota decision
through startup and the margin gate's hostile phases, Qwen3.6-35B-A3B 4.00bpw, 12 GiB hosted, graphs on, 4
sequences, nvfp4 KV, 32K context. Growth beyond the hosted bytes:

| | at ready | worst serving |
|---|---|---|
| no MTP | 1.97 GiB | 2.05 |
| MTP, 2 drafts | 2.38 | 2.45 |

Almost all of it lands by the end of startup; serving adds under 0.1 GiB across a 32K prefill, prompt logprobs, n=4
and JSON. The run was in-process, so a server's API process adds its own request state on top.

The margin is now 3 GiB (that and a fifth) plus the host memory vLLM's configuration names and allocates later:
the multimodal processor cache (`mm_processor_cache_gb` per API process and engine core with the default `lru`
type, once with `shm`, nothing under `--language-model-only`) and the CPU KV offloading buffer
(`kv_offloading_size`). A ratio of host RAM is gone: the growth is bytes and does not scale with the host. Shrinking
the 2 GiB itself (compile workers, the drafter's load) was left for later.

## The budget is a hard cap (2026-12-09)

Until v0.35, `gpu_memory_utilization` below 1.0 bounded how large the extensible KV cache was *sized*, not how
much the process *held*. Three things let an engine borrow past its budget, and all three are fixed on the fork's
`appliance/v0.35.0`:

- **Memory held before the startup snapshot was not charged.** The sizing measured usage as free memory lost since
  the snapshot, so the CUDA context and anything else the process held earlier (0.13-0.5 GiB) came out of no budget.
  The platform now reports what the process holds on the device (`process_device_memory`: NVML per-PID, which the
  CUDA container toolkit translates inside containers -- checked on Docker Desktop/WSL2, Docker CE and rootless
  Podman), and the sizing charges whichever of the two counts is larger.
- **Torch's cap followed physical free memory.** After sizing, torch was allowed to reserve whatever stayed free on
  the device, budget or not. Under a budget below the device it is now held to the budget less what the process
  holds outside torch, the cache once extended, and the room kept for non-torch allocations; the KV sizing keeps
  that same room, so the two agree.
- **Startup ran uncapped.** Loading, profiling and warmup happen before the sizing sets any cap: gemma-4-26B-A4B
  2.54bpw at 0.85 of 15.52 GiB (a 13.19 GiB budget) reached 15.26 GiB profiling its vision encoder. Torch is now
  capped from worker init, at the budget less what the process already holds outside it.

Overstepping now fails with an out-of-memory error inside the engine, which is the point: on a shared card, or one
split between engines, the alternative is taking memory someone else was promised. Measured on that gemma config
serving a ~5.7K-token prefill and eight concurrent sampled requests, the engine peaked at **14.90 GiB** before and
**13.10 GiB** after, against 13.19.

The cost is honesty: what a budget fits is now what it fits. The same config, which started at 32K before by
borrowing, fits about 8K of fp8 KV (0.86 GiB after its 9.93 GiB of weights, ~1.1 GiB outside torch, the kept
transient and the reserve). Recipes that set `gpu_memory_utilization < 1` were sized against the old, borrowing
behaviour and move with this. At 1.0 nothing changes.

Two sizing errors were found on the way, both in the plugin's scratch pool (`ops._scratch`), and both fixed: a
buffer per CUDA stream left the profiling run's copies resident beside warmup's (v0.35 profiles on the default
stream and serves on its own; 0.85 GiB on gemma-4-26B), and growing a buffer held the old one until the new one was
allocated, so a routing-driven growth of a few MiB needed ~770 MiB free at once. Not caught by the cap: non-torch
growth after sizing (JIT loads, kernels that cudaMalloc late), which torch's cap cannot see.

## Triton's split-softmax scratch, per builder (2026-12-21)

Found as `spec-warmup-overrun`. gemma-4-12B with DBMe's EXL3 DFlash drafter (0.92 util, 2048 batch, text only)
profiled 7.11 GiB of KV room, then had 0.63 GiB after warmup against the 0.72 GiB one request needs. With
z-lab's bf16 DFlash it had none. The no-drafter arm lost nothing, and Ornith-9B with a DFlash drafter was
fine, so the bisection pointed at gemma plus a drafter. Torch's warmup allocations peaked at 1.28 GiB and kept
0.04. The trace over the whole startup (in-process, `VLLM_ENABLE_V1_MULTIPROCESSING=0`, recording from before
`LLM()`) showed the rest: ten 0.50 GiB allocations at `triton_attn.py` `TritonAttentionMetadataBuilder.__init__`,
made in `initialize_kv_cache`, after profiling.

Each builder sized its own `softmax_segm_output`: rows × q-heads × segments × padded head_dim, fp32. Speculative
decoding multiplies the rows by the verify length (capped at 8). On gemma-4-12B's one-KV-head global layers that
gives 1024 rows, divided by 4 for the 64-segment layout, so 256 × 16 × 64 × 512 × 4 B = 512 MiB per builder,
against 64 MiB without speculation. There is one builder per attention group, ten with the drafter's, so 5.0 GiB.
Gemma is forced onto `TRITON_ATTN` by its mixed head dims, which is why FlashAttention models never showed it.
Upstream main still sizes per builder.

The fork commit 71cfb93dad gives every builder on a device views of one flat buffer sized to the largest: 5.0 →
0.5 GiB here. Attention layers run in sequence on one stream and the scratch holds nothing across a call. Two
hazards are covered. A buffer that grows after views of it reached a forward is kept alive, so a captured graph
never points at freed memory. Micro-batching keeps a private buffer per builder. KV after warmup went 0.63 →
4.17 GiB (EXL3 drafter) and 0 → 3.15 GiB (bf16). Without a drafter, outputs and top-5 logprobs are bit-identical
before and after under CUDA graphs. With the drafter under graphs, greedy output matches the no-spec run.

The shared 0.5 GiB is still allocated after profiling, so it is another undeclared backend workspace beside
FlashInfer's (`kv-budget-margin` (1)).

## Open

- **Whether FlashInfer's two workspaces are both necessary**, or whether the
  `init_attn_backend` one is dead once the trtllm path allocates its own.
- **Whether the 0.08–0.12 GiB residual is constant across models**, or scales with
  something. It is stable across three backends and three utilizations on one model.
  A second model lands in the same band (2026-11-09, Qwen3.6-35B-A3B,
  `--language-model-only`, RTX 3060 under WSL, 0.90): device use grew **+0.063 GiB**
  past what KV sizing handed out with the experts resident, **+0.077** with the expert
  cache, so the cache is not the source. A second, separate term sits under it: at sizing,
  the device showed 3.737 GiB used against vLLM's `total_consumed` of 3.58, i.e. ~0.16 GiB
  of the process's own pre-snapshot usage (mostly the CUDA context) that the utilization
  path never charges. Bare Linux would show this only as free memory below the budget;
  WDDM pages it instead, which cost that run 3× in prefill (~10 s against ~3 s) until the
  budget dropped to 0.87. Vision hides it there, because encoder profiling leaves ~0.84
  GiB of slack.
- **Why the vision encoder exceeds its own profile** at `max_pixels` 4194304 on
  Qwen3.8-27B, when the served image is smaller than the profiled dummy. Fragmentation is
  the suspect and `exl3-memprof` is the instrument; neither has been applied.
- **What exactly the cold-compile 0.59 GiB is** — now with a second, larger sighting:
  enabling `compile_mm_encoder` on Qwen3.8-27B added **1.13 GiB** to consumed memory
  (weights + non-torch) with no change to peak activation, halving the KV cache. That
  one is *persistent* rather than a profiling transient, which makes "reset peak stats
  after compile" the wrong fix for it and sharpens the question: how much of the compile
  cost is still live when the measured forward runs. See
  [media-encoders.md](media-encoders.md).
- **What exactly the cold-compile 0.59 GiB is.** Inductor's autotuning/combo-kernel
  benchmarking is the suspect on the strength of the config, not of a measurement, and the
  figure is from one model at one chunk size. Worth knowing before offering upstream a
  reset, because "reset peak stats after compile" is only correct if nothing the compiler
  allocates is still live when the measured forward runs.


## Moved from TODO.md (2026-11-05)

*The working record of these items as they stood when TODO.md was cut back to open tasks, kept verbatim. Open work on them, if any, is in TODO.md or FUTURE.md under the same slug or the one named.*

### `kv-budget-margin` — Make `gpu_memory_utilization` mean what it says

The outcome wanted is a utilization knob that is safe to turn: a declared context that
the engine can keep, on any attention backend, without the operator discovering the
ceiling by OOMing at first inference.

**Why eliminating the unseen terms beats padding them.** `gpu_memory_utilization` does two
jobs: claiming a share of the card, which is legitimately a ratio, and buying insurance
against the profiler's blind spots, which is the more common use and is not a ratio at all
— a deployment that wants ~1 GiB of insurance needs a different percentage on every card
size, so the number does not transfer between machines. Fixing that conflation in vLLM is
not this item; it is the reason the target is to shrink what the profiler cannot see rather
than to find the utilization that survives. If a margin turns out to be unavoidable, it
gets its own knob **in bytes**, defaulted from the measured requirement. Reaching the
benchmark in every configuration is explicitly not required — the remaining work is priced
by effort.

`turboquant-prefill-transient` went first and took the largest single term with it.
What remains is the general case — the mechanism is backend-independent, and FlashInfer
carries 0.385 GiB of it with no TurboQuant in sight.

**The milestone that sets the price of not doing this** (2026-09-12): the 27B at 3.00bpw
serves its full declared 262144 context on the 16 GiB card — a 257,549-token prompt
completes, so this is service and not just a declaration — but only at 0.975, and only
with a warm or disabled torch.compile cache. A cold cache costs 0.59 GiB of *profiled peak
activation*, which is 35K tokens of declared context, because `profile_run()` compiles
inside the profiling window and the compiler's high-water mark becomes the activation
term. That is a fourth consumer, it is a bug rather than a missing declaration, and no
backend hook can cover it — see [docs/memory-accounting.md](memory-accounting.md)
"The payoff, and the term that was hiding behind it". Two non-findings from the same
matrix, so nobody re-tests them: `VLLM_ENABLE_V1_MULTIPROCESSING` does not move the budget
at all, and `--max-num-batched-tokens` moves it by 3,075 tokens for a 4x change.

**The accounting is done** (2026-09-12,
[docs/memory-accounting.md](memory-accounting.md)): every byte on the card is
attributed, the budget's printed arithmetic balances exactly, and the gap is entirely
static attention-backend workspace allocated *after* the profiling window closes. Do not
re-open the hypotheses the note records as retired — in particular the
`--kv-cache-memory=` recommendation line is **not** an instrument for overshoot, it
reads a deliberate 150 MiB offset, and the "budget overshoots what was asked for"
premise this item used to rest on was an artifact of double-counting the CUDA-graph
estimate.

**The benchmark, and the model that says the item is closable** (2026-09-12). The target
is `gpu_memory_utilization = free/total` at startup — **0.9852** on the 16 GiB card, since
vLLM sizes the budget as `total x util`. Each backend's ceiling is then
`(free_at_startup - unseen_post_window) / total`, and that predicts all three observed
ceilings: Triton 0.9852 (starts at 0.985), TurboQuant 0.9791 (0.975 serves, 0.98 OOMs),
FlashInfer 0.9568 (0.96 serves, 0.975 OOMs in `allocate_kv_cache`, asking 4.07 GiB with
4.03 free). **The model's residual is ≤0.05 GiB — 0.3 utilization points** — so the
outcome is a declaration plus a margin in the tens of MiB, not a few hundred MiB of slack.
Measurements in [docs/memory-accounting.md](memory-accounting.md) "The ceiling is
predictable".

**Candidate approach, in the order the measurements now support.**

1. ~~**Declare TurboQuant's 96 MiB.**~~ **Done 2026-09-12**,
   [`6ac849972`](../patches.md): `AttentionBackend.get_reserved_workspace_bytes`, default
   zero, subtracted before auto-fit, with TurboQuant pricing the same reservation sets its
   builder hands to the workspace manager. Safe ceiling 0.975 → **0.98**, declared context
   unchanged at 264,993 tokens (the 96 MiB comes out of unused headroom, not context), and
   an 80,793-token prompt serves. It landed as the general hook rather than a special case
   because sharing the expression was the only way to keep the declaration from drifting
   from the allocation — so (2) is now about *other* backends implementing it.

2. **The general hook, for backends beyond the two that implement it.** TurboQuant and
   FlashInfer declare today; the ones worth checking next are FLASH_ATTN (it uses the
   workspace manager for DCP context) and HPC_ATTN, since `grep -l workspace` over
   `v1/attention/backends/` finds only those two plus ROCm's, and the MLA family — most of
   the 37-entry backend registry is ROCm, XPU, CPU or MLA-sparse and cannot arise here.
   The shape, for whoever implements it next: `AttentionBackend.get_workspace_bytes(vllm_config)`, returning what
   `_reserve_workspace` (or FlashInfer's `_get_workspace_buffer`) is about to allocate —
   TurboQuant 96 MiB, FlashInfer 0.385 GiB, Triton zero. The hard parts are already built:
   the backends compute the expression today, and
   [`_estimate_max_model_len_from_groups`](../deps/vllm/vllm/v1/core/kv_cache_utils.py#L2087)
   already binary-searches candidate context lengths by *asking for sizes* rather than
   profiling — twenty iterations of arithmetic, no forward passes, no interpolation, no
   linearity assumption. It simply never asks the attention backend. Summing the hook into
   `_max_memory_usage_bytes_from_groups` puts backends inside it, and the `round_up` step
   comes along for free.

3. ~~**Check whether FlashInfer needs both of its workspaces.**~~ **Answered 2026-09-12:
   yes, both are live**, so there is no deletion to take. A live engine after a real request
   holds `_workspace_buffer` at 394 MiB with `_prefill_wrapper` set, and the module-global
   `trtllm_workspace_buffer` at 394 MiB — the two are split by phase, prefill through the
   wrapper and decode through trtllm. FlashInfer costs 788 MiB, and
   [`f8f66be1b`](../patches.md) now declares the half the budget could not see, which makes
   0.985 safe but is capacity-neutral against the hand-found 0.96 it replaces.

   **What is recoverable instead is the floor.** Both buffers sit at
   `VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE`'s 394 MiB default while the estimate this fork
   computes for the same config is 48 MiB; a 96 MiB floor gives **+20,401 tokens (+18%)**
   and serves a 121,448-token prompt. It is a per-configuration knob rather than a default
   to change — FlashInfer hard-errors instead of growing when a workspace is too small, and
   the estimate scales to 768 MiB at an 8192-token chunk. Worth deciding per appliance
   profile; see [docs/memory-accounting.md](memory-accounting.md).

4. **Demoted: lifting the 150 MiB `redundancy_buffer_memory` into the utilization path.**
   It exists in the recommendation path
   ([gpu_worker.py:818](../deps/vllm/vllm/v1/worker/gpu_worker.py#L818)) and was the cheapest
   candidate until the per-backend figures came in. It over-reserves for TurboQuant by 54
   MiB, under-reserves for FlashInfer by 235, and costs Triton 150 MiB it does not need —
   so it belongs as the default for backends that decline to declare, not as the fix.

**The benchmark is reached on TurboQuant** (2026-09-12). The last 0.5 points were ours:
with the reserve declared, 0.985 started and then died in the plugin's reconstruct path,
whose scratch was 46 MiB of a 107 MiB transient peak re-requested every call. Pooling it
([`0184007`](../vllm_exl3_plugin/ops.py)) converts that into two long-lived buffers the
profiler sees, and `gpu_memory_utilization=0.985` — `free/total` on this card — now serves
262144 declared context, 264,993 tokens of cache, 242,420 tokens of prompt in 355.1 s. The
invariant that makes pooling sound rather than merely cheaper: the high-water mark is
bounded by `max_num_batched_tokens`, which the profile run uses, so the pool cannot grow
after profiling.

**What is left is other backends, and applying a number that is already printed.**
FlashInfer carries 0.385 GiB it does not declare and is the default; nothing but TurboQuant
implements the hook. So (2) and (3) below are the whole item on the engine side.

Separately, the *ceiling itself* needs no discovery: every startup prints `Free memory on
device (15.28/15.51 GiB)`, and that ratio is the maximum, identical across 15 runs here
spanning three backends, two KV dtypes and both engine modes. Nothing computes it, so the
operator retypes what is already on the screen — either `gpu_memory_utilization=auto` from
the init snapshot (a fork patch, and the obligation that follows) or the appliance reading
NVML before launch (free, and the right home for a single-tenant policy).

**Out of scope for any workspace hook**, and worth stating because the ideal outcome is
"no OOM in any configuration": non-torch context growth after the snapshot (JIT kernel
loading — not a tensor, so nothing can declare it; a margin or a pre-warm covers it) and
request-shaped allocations (a logprobs request at capacity, against a profiling window 512
tokens wide — that is admission control, not a budget term).

**The gate breakage is a symptom, and its fix is still not this item's fix.** One 27B
entry still dies at first inference on the 16 GiB card (`blockq-MTP-fp8`; its sibling
runs, see `bench-cache-control`); `bench/` should lower its pinned
`gpu_memory_utilization=0.95` and re-bless, because a gate exists to be runnable. What
is new is that there is now a principled figure to lower it *to*: subtract the backend's
static workspace from the budget — **96 MiB** for TurboQuant, 0.385 GiB for
FlashInfer, which on a 15.51 GiB card is 0.6 and 2.5 points of utilization
respectively.

→ [docs/memory-accounting.md](memory-accounting.md), and
[docs/kernels.md](kernels.md) "What the 0.29 bump did to the budget" for how the
same missing term showed up as a re-bless moving KV headroom on 14 of 14 entries.
