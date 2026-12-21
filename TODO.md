# Open tasks

What is outstanding, our current understanding of it, and the approach we think is
the best candidate today. Nothing else.

<!--
POLICY -- read before adding to this file.

The test: **if it would still be true and worth reading after the item is closed,
it does not belong here.** Measurements, tables, ruled-out hypotheses, bug
post-mortems and chronology all fail that test. They go to the matching note in
docs/ when written -- not here first for migration later, because that migration
never happens.

Each item carries four things and stops:
  1. the outcome wanted;
  2. one or two sentences on what it unblocks;
  3. the current best-candidate approach, and the one-line reason it is the
     candidate;
  4. a pointer to the note holding the evidence.
Roughly a screen per item. If an item outgrows that, the overflow is evidence and
belongs in docs/.

An item enters only if it is an outstanding *task*. Observations, results and
"we noticed that" go straight to the subject note.

Headings carry a **stable slug**, and cross-references from code and docs use the
slug, never the position -- `TODO: repair-tool`, not `TODO #2`. Items get
reordered and evicted; positions rot silently and take every reference with them.

**But slugs are only durable against reordering, not against eviction** -- this
file is the one thing here guaranteed to churn, so prefer pointing at the `docs/`
note instead wherever the sentence works either way. A reader almost always needs
the subject, not the queue position. Reserve a slug reference for the case where
TODO is genuinely the only home for that work (no note covers it yet).

Eviction, in order:
  1. `grep -rn 'TODO.*<slug>' docs vllm_exl3_plugin tools README.md` and repoint
     every hit at the note that now holds the outcome. Do this *before* step 2 --
     "Recently closed" is capped, so it cannot be the long-term landing place for
     a reference.
  2. Delete the item; add one line to "Recently closed" at the foot, keeping the
     slug in that line so a stale reference still lands somewhere during the
     window before pruning.
  3. Prune "Recently closed" to ~10 entries.
  4. Record the outcome in the note, and the status in README.

Never reuse a retired slug for different work.
-->

**Now:** the rest of `cpu-offload` (prefill cost, startup headroom). **Next:** the MoE pipeline questions it makes pressing (`recipe-value`, `exl3-1.6.4-defaults`,
`moe-affinity`, `moe-tp`), and the `engram-ple` survey. Lower-priority and speculative items live in [FUTURE.md](FUTURE.md).

## `kv-budget-margin` — Make `gpu_memory_utilization` mean what it says

**Outcome:** a utilization knob that is a trustworthy limit: below 1.0 a hard cap on what the engine holds, which the
appliance relies on for shared cards and fractional splits, and at 1.0 a declared context the engine keeps on any
attention backend without finding the ceiling by an OOM at first inference.

**Done (2026-12-09):** the budget is a hard cap on the fork -- pre-snapshot memory charged through NVML per-PID,
torch capped at the budget from worker init and after sizing, the KV sizing keeping the same non-torch room; the
measured overshoot went from 1.7 GiB to none ([docs/memory-accounting.md](docs/memory-accounting.md), "The budget is
a hard cap"). Recipes that set a fraction below 1.0 move with it.

**Left:** (1) the general workspace hook for backends beyond TurboQuant, FlashInfer first (0.385 GiB it does not
declare, and it is the default); (2) non-torch growth after sizing (JIT loading, late cudaMalloc), which torch's cap
cannot see -- measure how much it is before deciding whether it needs a reserve of its own; (3) what the capped
budget's margin costs (since 96e2610d3d it keeps `max(floor, 0.5 x peak)` like the device bound -- 0.67 GiB, 9% of
the KV cache, on Ornith-1.5-9B tq4 with a 1.33 GiB trellis-embedding peak): survey it across served configs, and if
it is mostly waste, size the transient in reserved rather than allocated terms so the margin can shrink. Out of
scope: request-shaped allocations, which are admission control.

## `spec-warmup-overrun` — An external drafter's warmup overruns the capped budget at an 8K batch

**Outcome:** speculative decoding with an external drafter warms up within the budget it was sized for, at any
batched-token budget.

**Seen 2026-12-21:** `gemma-4-12B 3.0bpw mul1 tied DFlash exl3` (DBMe's EXL3 DFlash, 0.92 util, offline `LLM()`'s
8192-token batch) loads correctly and sizes 5.4 GiB of KV. It then OOMs in `compile_or_warm_up_model`, right after
FlashInfer's autotune, in the target's `exl3_mm` reconstruct path: a 60 MiB allocation against the 13.96 GiB cap.
The sibling entries (same target, no drafter) warm up fine. So with a drafter, warmup reaches something the
profiling run did not measure. It is not the batch size: at 2048, text-only, profiling leaves 7.11 GiB for KV
but only 3.17 GiB of the device is free after warmup. That is ~4 GiB held beyond weights, KV and the 1.25 GiB
transient keep, leaving 0.63 GiB of KV against the 0.72 GiB one request needs. Ornith-9B's bf16 DFlash at
2048 is unaffected (5.18 GiB KV), so the suspects are the EXL3 drafter, gemma, or the pair.

**Candidate:** compare the profiling peak with the warmup peak, with and without the drafter, at 2048 and 8192.
The draft path chose FlashInfer, whose workspace `kv-budget-margin` (1) already lists as undeclared (0.385 GiB),
so check that first.

## `bench-gaps` — What the bump gate still cannot see

**Outcome:** a gate that covers the paths and the axis the appliance is bounded on. Merged from
`bench-cache-control` (the cache fixture and cold, seeded runs are in) and `bench-suite` (the TP=2 tier is in).

**Unblocks:** dependency bumps decided on the gate alone.

**Candidate, cheapest first:** (1) an entry that chunks its prefill (an `Entry` field for
`max_num_batched_tokens` and a long prompt), since `_continuation_prefill` is unreachable from the gate -- and
with it any quantized KV: a teacher-forced prompt in one prefill attends over fresh K/V, so the `tq4` entries'
logprobs never read the TurboQuant cache (at the 0.34 bump `qwen3.8-27B-3.0bpw-blockq-tq4` matched a bf16-KV
run to every digit), only their 24-token greedy continuation does;
(2) a VRAM profile per entry (peak and per-prefill growth beside `weight_gib`), the axis the gate is blind to;
(3) `bless` by entry name, so adding one entry does not re-bless a green tier, paired with an additive
`freeze-tune` seeded from the committed fixture so only missing shapes are timed: adding the native Muse
entry (2026-11-09) needed 8 new records, but the from-empty freeze re-timed all 254 and 41 changed kernel,
which forced a re-bless of every entry; a full freeze stays the way to prune unused shapes; (4) flashinfer's autotune,
the one cache class not frozen, shown to matter or not; (5) TP=4/8 tiers on a rental, with a hub prefetch
before it starts; (6) the decode-time margin at each greedy step (top-2 logprob gap), so a changed continuation
reports whether it flipped at a near-tie or a decided token: today a near-tie is known only by its history
(`suite.MINICPM_BLOCKQ_P0_NEAR_TIE`, six flips at bumps); (7) a quantized-KV quality tier: paired 5-shot
GSM8K (`tools/gsm8k_kv.py`) for `auto` against each KV dtype the appliance can
recommend (`tq4`, `fp8`, `nvfp4`), alerting on a shift in paired cost. Use all 1319 items (~4 min an arm):
at 500, a first-500 subset showed tq4's bf16 cost doubling from 0.28 to 0.35 (-3.4 -> -6.8), which the full set
put at -2.8 -> -3.2, tq4 against tq4 80/73 -- nothing to see, but nothing else would have checked. Evidence: [bench/README.md](bench/README.md),
[docs/kv-formats.md](docs/kv-formats.md).

## `tq-decode-slowdown` — TurboQuant decode at long context: kernel cost, and carrying the fix

**Outcome:** `turboquant_4bit_nc` decode at depth priced on our cards, against fp8 and NVFP4, before and
after upstream's grouped decode kernel; the appliance's fits use whichever number we ship. Seen: 28 tok/s
at 45k falling to 15 at 135k on a 3060 (Ornith-1.5-9B), against fp8's 38 and NVFP4's 36.

**Unblocks:** TurboQuant as a long-context option, and an honest per-depth decode cost for the appliance.

**Candidate:** per-layer decode time against context on this card for tq4/fp8/nvfp4, then the same with
vllm#69273 + vllm#68834 cherry-picked into the fork (an optimization, so the fork, not a plugin patch).
Reason: our slabbing is prefill-only (`_continuation_prefill_chunked`), and upstream's decode kernel
launches one program per *query* head, re-reading each KV head once per GQA member; #68834 groups them
and reports 2.25x at 100K on H200. Expect to carry it (#48235, the GQA-4 predecessor, closed unreviewed);
#40792 conflicts textually. Separately, the per-turn continuation-prefill cost against stock is the one
place our slabbing could still owe something. Evidence: [docs/kv-formats.md](docs/kv-formats.md).

## `kv-nvfp4` — NVFP4 KV: which layers to protect, and a prefill that does not read its own quantization

**Outcome:** NVFP4 as good a "fast, less accurate" 4-bit option as it can be made, with its cost stated per
configuration for the appliance. Characterized on Qwen3-4B (2026-12-17): scales don't matter, ~2.5-5 points on
retrieval where tq4 is ~free; on bf16 weights half of that is its prefill reading the quantized cache, on
3bpw a bf16 prefill buys little.

**Unblocks:** a 4-bit default the appliance can pick on speed without giving up more retrieval than it must.

**Candidate, in queue order:** (1) settled 2026-12-17: protection is a modest ~1.6 points for {0,1} on 3bpw;
the "single sensitive layer" pattern was one lucky baseline arm, gone on a replicate draw; (2) last in the 4-bit
queue, after `tq-decode-slowdown`: prefill attending over fresh K/V in the FlashInfer backend (the only one
with NVFP4 KV), both FA2 and TRT-LLM-gen paths -- emulation says it halves the retrieval cost at no decode
or memory price; one draw on bf16 weights, little on 3bpw -- replicate first. Scale provenance stays relevant for models
with wider K/V range than Qwen3-4B (pipeline scales, or calibration traces beside eval traces); one model
does not rule out a larger cost elsewhere. Evidence: [docs/kv-formats.md](docs/kv-formats.md).

## `disk-tier` — Experts below host RAM, read from the checkpoint on use

**Outcome:** a MoE whose experts outgrow VRAM plus host RAM serves at usable speed, the checkpoint shards being the
bottom tier.

**Done (2026-11-21):** step 1, `EXL3_DISK_TIER`, eager only, TP=1. Bit-identical to all-in-RAM on gemma-4-26B-A4B.
QFN 2.05bpw prefill matches the simulation (10.78 GiB and 1.94 s from disk a 2K chunk). Decode reads 313 experts a
token from disk against the replay's 22.5, because nothing caches or promotes a disk read.

**Since:** decode reads now land in host rows (QFN warm decode 76.8 disk reads a token, 110 ms); the breakable-graph
measurement chose A: on gemma 30 MoE eager breaks cost ~0.3 ms a token, and the disk tier runs bit-identically under
breakable capture (`EXL3_MOE_EAGER_BREAK=1`). B is not needed.

**Since (2026-11-22):** QFN runs the disk tier under breakable capture with the MoE op as an eager break: 67.5-77.5
ms a token at 50% on disk against 110-128 eager, prefill unchanged; bit-identical against all in RAM on gemma under
v0.34 (QFN is not deterministic run to run, so it cannot be identity-tested; TODO `engram-ple`).

The read gap is closed: decode admits disk experts at read time, straight into their rows, so each is read once --
QFN warm decode 18.2 reads a token (replay 22.5), 61.7 ms against 65.7 (2026-11-22).
The disk tier is the default and `--cpu-offload-gb` sizes the host tier within the host margin; only what VRAM and
host RAM leave spills (2026-11-22). Not yet seen on a host-RAM-limited box with an over-large explicit share.

The dispatch's fixed cost is mostly gone: decode-sized batches skip the grouped path and run the all-in-RAM decode
kernel after reading their routed disk experts -- 3.6-5 ms a token left of 17.8 on QFN with nothing on disk, and
52.3 -> 38.9 ms at a third on disk (2026-11-22).

Decode past 4 tokens runs grouped on disk-tier layers, and on any offloaded layer under `--performance-mode
throughput`: the per-row kernel over host rows falls off a cliff at 5 (QFN 444 ms a step against 99, 2026-11-23).

**Next:** (1) the staging reads: ~0.4 experts a layer, read synchronously at queue depth 1, ~0.8 ms each -- reads
that cannot start before their layer's routing is known (next-layer prediction measured and parked: 65% recall at
top-10, 82.5% at 20 on QFN; docs/expert-cache.md); (2) what is left of the fixed cost, a routing readback a
layer. TP>1 works (2026-11-23): each rank reads whole experts and keeps its slice. TP=2 reads cost ~40% more than
TP=1's (Qwen3.5-35B-A3B 2.00bpw, 46% on disk: +26.3 against +18.7 ms a token): both ranks read every expert whole, at
once, from one drive. Exact reads of down's slice do not help (2026-11-25): an expert's span stores down first, so
rank 1 could skip 16% in one read but rank 0 only a hole, and the ranks wait for each other at every layer. What would
is one read shared by the ranks (one reads, both use it); worth it only if the disk tier at TP>1 becomes primary.
`EXL3_DISK_TIER` alone now gives the graph path: the eager break, breakable capture and PIECEWISE decode graphs are its
defaults (48 breaks cost ~0.4 ms a token on QFN), each overridable.

→ [docs/expert-cache.md](docs/expert-cache.md), "A disk tier below host RAM"

## `late-slots` — Expert-cache slots added after the KV cache is sized

**Done (2026-11-22), for the exclusive cache at a fixed --max-model-len:** the cache is built with no slots and the
KV cache planned at exactly its reserve; once the KV cache's size is final (after `extend_kv_cache` with the
extensible cache, after warmup without it), the slots grow into what is measured free, keeping what the extensible
cache measured it needs, or utilization slack plus the profiled peak. Graph-safe (decode reads experts through the
pointer table's contents), and bit-identical against the same slot count placed up front, eager and graphs.
Qwen3.6-35B-A3B at 256K on 16 GiB: 126 slots with the extensible cache (144 with expandable segments, the fork's
default where torch has the #196258 fix), 136 without at 0.96 (`EXL3_LATE_SLOTS=0` restores up-front placement).
The extensible cache's margin now sits on the allocated peak, not on torch's fragmentation (2026-11-22,
docs/memory-accounting.md).

**Open:** (1) the host-RAM quota has the same shape: it is
decided at the first expert, mid-load, when MemAvailable is at its low point (cuda: ~4 GiB of loading's transient
anon memory), and could grow its rows after load the same way; (2) the inclusive cache. `--max-model-len auto` places slots late too (2026-11-22): KV is planned at what the
target share's slots leave and fitted to that, then the slots take what is free once it is final. KV keeps at least 32K
tokens before slots take VRAM (`EXL3_AUTO_LEN_TOKENS`); the 40% target was re-measured and stands. (3) the extensible cache's margin scales with the
measured peak (0.75 x), and a large token budget makes that peak large: QFN under `--performance-mode throughput`
(16K tokens) measured a 3.05 GiB peak and kept 5.35 GiB, leaving slots 5% of experts. The 0.75 was argued from
serving exceeding the peak by 18-30% (upstream 45%) on long-context prefill shapes, ~1 GiB at most; whether the excess
scales with the token budget at all is unmeasured (docs/memory-accounting.md, "The extensible KV cache's margin").

## `pinned-rows-return` — Give back host rows the expert cache empties

**Done (2026-11-25) for a host tier that ends up empty:** when the slots hold every expert -- late growth or up-front --
the rows are returned to the driver (gemma-4-26B 2.54bpw with a 64 GiB budget: 7.15 GiB). After capture only when no
captured graph could copy out of them (sizes up to `STAGE_MIN_TOKENS`, 32); otherwise the log says why they stay.

**Open: a partly idle host tier** (Qwen3.6-35B-A3B 4.00bpw: 2.87 GiB idle at 59% in VRAM). Each projection's rows are
one driver allocation, freed only whole. The right row count is only known once late slots are placed, so a caller
like the appliance cannot set `--cpu-offload-gb` exactly without a warmup run. Options, in order of preference: (1)
remember the final placement per model, revision, configuration and GPU, and size rows from it on the next start (the
first over-pins; a stale record only spills a little more, now that spill is the default); (2) late rows -- every
offloaded expert starts on the disk tier and rows are allocated after the slots, exact on the first start, at the
cost of a disk-backed warmup and the spill graph path for every offload; (3) chunked registration of one virtual
range, reclaimed after growth -- registered memory read 8% (decode) / 31% (prefill) slower than driver-allocated in a
long-running server (`cpu_offload._pinned`), so it needs huge pages.

## `staging-window-size` — Size prefill staging windows to what is staged, not to the host block

The two prefill staging windows are laid out by host row (`cpu_offload.build_staging`): a layer's region spans its
whole host block, rows plus disk positions, because a row's window position is its row index. Prefill's grouped path
copies only the experts not in VRAM (`_wanted_rows`), so bandwidth tracks the misses, but the windows are sized for
every hosted expert. When the slots hold most of them that is mostly empty VRAM: Qwen3.6-35B-A3B 4.00bpw on a 5060 Ti
hosting all 256 experts a layer took 2 x 384 MiB of windows with 162 slots a layer, so about 94 experts a layer ever
pass through them (~2 x 141 MiB) -- about 0.47 GiB, ~3 points of residency, and most of why that card fell from 66% to
63% in VRAM against an older run hosting 169 (2 x 254 MiB) (2026-11-27). Fixing it means window positions
independent of rows (compacted per stage, tables rebuilt per call as the grouped path already does), sized from the
predicted post-slot residency, since the windows and their captured tables exist before the late slots do.

## `tied-quantized-head` — A tied EXL3 head/embedding under vLLM's `tie_weights`

**Outcome:** EXL3 quants of tied models load under every vLLM model class. LFM2.5-8B-A1B (our pipeline's 4.00 probe
quants) fails in `Lfm2MoeForCausalLM.__init__`: `tie_weights` wants `embed_tokens.weight`, which a quantized embedding
does not have. qbench scores with exllamav3, so the probe never met it.

**Not a tied-checkpoint problem** (easy to misread; it was, 2026-12-19): conversion already unties. The quant writes
`tie_word_embeddings: false` and ships two tables cut from the one source tensor, `lm_head` (head trellis) and
`model.embed_tokens` (`-eb`). Classes that honour the flag serve that fine (Spark-X2.6-4B, a tied model, does). The
failure is classes that call `lm_head.tie_weights(...)` unconditionally: of those, only `lfm2.py` (LFM2/2.5 dense) is
plausibly of interest; also `lfm2_moe`, `zamba2`, `molmo`. A related case is the nested `text_config` flag that
conversion leaves tied (see `tied-embeddings`).

**Candidate:** one EXL3-scoped plugin patch making `ParallelLMHead.tie_weights` a no-op when the checkpoint says
untied. Deferred until a model of interest uses one of those classes.

## `moe-tp` — Finish the job on MoE + TP

Not new, but still outstanding. TP=2/4/8 are validated on hardware, MoE+TP is no
longer categorically unvalidated, and the autotune cache survives eight concurrent
writers.

**What remains:** TP=3, 5, 6, 7 (needs a box with those card counts); a second
checkpoint at TP=8 (since the vocabulary padding, Muse-Glimmer and Qwen3.5/3.8 clear the head; tack it onto the next 8-GPU box job); expert
parallelism (a kernel development gap, not a hardware-coverage one); and the Laguna
TP=4 `exl3_mgemm` performance bug. That last one is narrowed to two exact kernel
instantiations with both autotuners ruled out; closing it needs someone reading
`exl3_mgemm`'s source against Laguna's and Qwen3.5's actual per-tensor quantization
parameters, not more GPU time.

→ [docs/tensor-parallel.md](docs/tensor-parallel.md)

## `tp-uneven-blocks` — Balance an uneven expert split (the split itself is done)

**Done (2026-11-17):** an MLP intermediate whose equal shards would cut a 128-wide block is dealt by whole blocks,
the extra blocks to the lowest ranks, where vLLM never sees it: routed experts (any EXL3 MoE) and dense
gate_up/down pairs (any model with that naming), refused unless the activation pairs channels only
(`check_uneven_mlps`; GeluAndMulSparse looks across them). Qwen4Exp 2.05bpw at TP=2 (640 -> 384 + 256): 95 greedy
tokens identical to TP=1, eager and full decode graphs; decode 36 t/s against ~21 at TP=1. The hosted-expert quota is
shared so every rank keeps equal expert bytes in VRAM (`_host_quota`), which stopped rank 0 running out of VRAM. At
`--max-model-len auto` the exclusive cache's 40% target applies to the mean width too (`expert_cache.target_in_vram`):
an equal count each had left rank 0 2.3 GiB fuller, and KV is sized to the fullest rank; the prefill staging windows
(a layer's hosted rows each) count in the equal bytes. Rank 0 now covers 33% and rank 1 51%; KV 330K -> 507K tokens on
the 2.05bpw body (user config, MTP off), decode 45.7 against 46.8 t/s; ~0.1 GiB of per-expert scales stays uneven.
`exl3-tp-preflight` reports these splits (2026-12-01), judged by the loaders' own `format.split_kind`.

**Open: the imbalance.** Rank 0 does 3 of each expert's 5 blocks and, with equal VRAM over 1.5x the expert bytes, its
expert cache covers less (54% against 84%): 209 us per decode MoE call against 122, ~2 ms a token, ~8% of decode at
batch 1. The ways to balance it, by the busiest rank's share of a token's 50 expert blocks at batch 1:
- *now*, every expert 3/2: 60%.
- *B*, alternate the extra block by expert id: ~53%; needs two expert widths per rank, so per-width host blocks,
  staging windows and expert-cache pools -- days, in the most intricate code.
- *C*, deal each expert's five 128-wide blocks as sub-experts sharing its routing: ~53%, one width, so cache, staging
  and offload unchanged; routing fans out 3x and the kernels run at 128 wide, whose speed is the unknown -- benchmark
  first.
- *EP*, whole experts per rank (vLLM's replicated-routing mode, local experts, the same all-reduce): ~63% expected at
  batch 1 (10 active experts land binomially), balancing only at larger batches; our op would skip non-local experts.
Parked: ~8% does not pay for days. Revisit C if it ever matters, EP if serving batches grow. Prefill's share
unmeasured.

## `recipe-value` — When is a measurement worth its cost?

**Outcome:** a rule for which models get a measured recipe and which get uniform bits (`-hq` on a
MoE), so the hours of measurement are spent only where they pay. Known so far: recipes win on dense
Qwen-family models (27B -11.5% composite, Ornith-9B, Qwen3-0.6B), lose on gemma-4 (`gemma4-recipe`),
and trade slices on Qwen3.6-35B-A3B. The models where they win scale near rfn^2 on their measurement
rows (Ornith: 1.9 at every depth; 27B: 1.45-1.9). The others don't: the MoE at 0.44-1.45, and gemma
before its chaos was explained.

**A MoE where the recipe wins (LFM2.5-8B-A1B probe, 4.00, 2026-11-20).** At equal size, measured: the recipe
against uniform bits without the -hq floor (`--arm hq0`, both 0.096 bpw under -hq 1) is 0.65 / 0.69 / 0.69 (wild / swe
/ self). Against the -hq 1 default, size-matched (the probe's projection, recipe 2.2% smaller): 0.950-0.975 /
0.904-0.948 / 1.010-1.029. So -hq 1 captures most of what the recipe finds, and the recipe still adds 5-10% on the
real-use slices, against 0.6-1.0% draw sd. -hq 2 does not pay for its bytes (1.02-1.09 size-matched). Two things
this changes:
- **The exponent predictor fails here.** LFM's own-voice rows scale at median 1.13 (0.34-1.97), the losing MoE's
  profile, yet the recipe wins. Candidate (1) below needs more than the exponent.
- **Face-value comparisons with -hq are size-confounded.** The recipe is 2.2% smaller than -hq 1 at the same nominal
  rate, and read at face value it lost on two slices of three (1.085 / 1.033 / 1.154). Check whether the 35B's
  "trades slices" compared rungs of equal size before treating it as a loss.

**Candidates:** (1) the exponent profile as a cheap predictor: a 20-row own-voice measurement, or a few
tensors per depth band, before committing to the full one. (2) Per-tensor or per-family exponents in
`sc_optimize` instead of the pinned `-al 2.0`, tested on the 35B. The near-linear regime there (and
under loud content on the 27B) is what the quadratic law misprices.

## `hy4-flash-serve` — HY4 Flash on the vLLM release that ships it (parked until then)

**Outcome:** turboderp/Hy4-flash-exl3 served from a released vLLM (0.35 or later) through our fork, without the
draft branch's throwaway edits.

**Unblocks:** a supported recipe (docs/recipes/Hy4-flash.md is provisional: verified e2e on the sm120 draft branch,
vision, thinking and tool use, TP=2 for text only since the vision tower does not split).

**Candidate:** rebase onto the release and recheck each item docs/upstream.md "HY4 Flash on `main`" lists. Two are
vLLM edits carried only in `~/git/vllm-stock` (diffs in docs/data/): the sparse-MLA profiling placeholder cap, and the
fork's extensible-KV keep. They decide whether the fork carries them or upstream fixed them. Then the plugin-side
items: Engram names, expert suffixes, the disk n-gram tables, the early compute stream, head_dtype, and the KV layout
API. Measured on the draft branch, TP=2, `--max-logprobs 0`: 27.4 tok/s at 32K, 232 slots a layer (exllamav3: 25.7).
Also open: RoPE caches sized at the native 1M ("RoPE caches at the native length"), and OpenRouter's fp8 as an output
check.

## `moe-affinity` — Upstream's affinity-weighted expert Hessians, before the MoE pipeline push

**Outcome:** `convert --moe_affinity_eps` either adopted for the MoE pipeline at some eps, or
rejected on a measurement, before the MoE quants are rebuilt.

**Unblocks:** closes the expert-calibration question that calW left without a satisfying answer.
Upstream's weighting is the variant we did not test: the router's weight on the experts it
actually selects, plus an eps floor over every token. Its per-expert gate/up Hessians come from
sampled rows (`conversion/moe_affinity.py`).

**Candidate:** an eps sweep on Qwen3.6-35B-A3B at 4.00, scored on wild against C, the
all-expert default. Wild is the slice where a redraw moves nothing measurable, so one draw per
arm is enough. The floor's share of each expert's Hessian mass is about eps / (1 + eps):
upstream's "typical" 0.01 is ~1% global, close to R (routed tokens only, wild 0.958 against
C's 0.813). Run eps 0.3, 1 and 3, plus a large eps that should reproduce C (the control that
shows the path is wired correctly). Our reading (diet-leaning costs on its own) predicts the
result gets worse as eps falls. A win at any eps would contradict that reading, so check it
on swe kept-reasoning draws before adopting. Evidence:
docs/calibration.md "Calibrating a MoE's experts".

## `exl3-1.6.4-defaults` — Three upstream defaults the 1.6.4 bump pinned instead of adopting

**Outcome:** each of exllamav3 1.6.4's changed defaults either adopted or rejected on a
measurement, and its pin in `quant.py` removed or given its reason. Pinned to pre-1.6.4 behaviour:
`convert.py --out_scales` (`always`; upstream `auto` drops output scales on gate/up projections
whose calibration statistics predict lower error without), `sc_optimize -tie` (`k_proj+v_proj,
gate_proj+up_proj`; upstream adds `q_proj` to the k/v tie and GDN `in_proj_qkv+in_proj_z`), and
`sc_measure -g` (`experts`; upstream groups dense q/k/v(/g), gate/up and GDN qkv/z as single
measurement targets too, and a MoE layer's experts as one target where ours keeps three), and
(half steps, the fourth, were measured and adopted: docs/calibration.md "Half-integer rates").

**Unblocks:** whatever each is worth on our models. Upstream chose them for its own runtime (one K
per fused kernel launch); our plugin runs mixed widths within a fused projection, so the kernel
argument does not transfer and only the quality argument is left to test.

**Candidate:** `out_scales` first, as a uniform-bits qbench A/B on the 0.6B and the 9B (it moves
every conversion, recipe or not). The recipe-side two are expected rejects -- both coarsen the
allocation, and per-type sensitivity differences are what a recipe exploits -- so they get one
quick rule-in/out arm together (`-g all` only changes keys if the ties change with it), not a
study.


**Since the dev merge (2026-11-25), a fourth:** `convert --scaled_hessian` (upstream: on by default), pinned off in `quant.py` (`SCALED_HESSIAN`), together with the LDLQ diagonal floor (`b3356e85`) that only acts under it -- one uniform-bits qbench arm on the 0.6B and the 9B, like `out_scales` (docs/upstream.md, "What the dev merge cost").
## `yaqa-probe` — Decide YAQA per model before paying for its Hessians

**Outcome:** a cheap pipeline step that says whether a model is YAQA-friendly. Two-sided rounding against an
own-voice output factor is a large win on some models (MiniCPM5-2B 4.00: -18/-19% excess KL) and a poor trade
on others (Qwen3.8-27B: -3..-8% for up to 2.5 points of kept), so `quant.py` should not default to it blindly.

**Unblocks:** YAQA where it pays, and no 4x48 GB rental where it does not.

**Candidate:** an own-voice factor from 60 rows (about an eighth of the full blend's work), then one 4.00 pair,
no YAQA against the probe, judged on KL and kept against a bar around -10%. 60 rows kept 80-90% of the gain on
the 2B, and the factor reached cosine 0.974 with the full one. **Built (2026-11-15):** `quant.py yaqa --probe` (60 own-voice rows, its factor alone) and
`quantization/probe.py`, which reports draw noise, recipe gain and YAQA gain, recall included, side by side; first
snapshot on Qwen3.5-2B in [docs/yaqa.md](docs/yaqa.md). The probe is a go/no-go gate, not a sizing (2026-11-15, the user's
call): its 60-row own-voice factor is a lower bound on YAQA's gain (MiniCPM5-2B's full blend did 12.5% better on swe),
which is enough to say whether YAQA helps and does not hurt. A marginal result on a big model could earn an optional
deeper probe (the blend's calibration half), but past a point that work is better spent on the full factors. Still
open: the bar for "on" (gain beyond twice the draw sd on the scored slices, no recall cost beyond it, is what both 2B
models suggest), and the FP8 route. Possibly from an FP8 release, which might fit a
single 96 GB card: unknowns are Transformers' backward through FP8 linears and whether FP8 factors rank models
as BF16 ones do. Also open: why the 50/50 blend costs more recall than either half alone on the 27B.
Evidence: [docs/yaqa.md](docs/yaqa.md).

## `allocator-policy` — The plugin, not an import side effect, chooses the allocator under vLLM

**Outcome:** under vLLM the allocator is a deliberate, visible choice per deployment, and the
crashing combination (expandable segments + custom all-reduce, on peer-access multi-GPU boxes)
cannot occur. Today exllamav3's import turns expandable segments on behind vLLM's back.

**Unblocks:** TP serving on peer-access boxes (workstation cards, NVLink pairs, most cloud
multi-GPU) without a crash at CUDA-graph capture; memory numbers that mean the same allocator
everywhere.

**Since v0.34 (2026-11-22):** the plugin keeps exllamav3's import off the allocator (`EXL3_EXPANDABLE_SEGMENTS=0`
default), the fork turns expandable segments on only where torch has the #196258 fix and TP=1, and the plugin
refuses expandable segments on unpatched torch across two devices. What is open is TP > 1.

**Candidate:** the plugin sets the allocator itself before importing exllamav3 and exports it in
`PYTORCH_CUDA_ALLOC_CONF`, so vLLM's own guards see the truth; when expandable segments are on
and TP > 1, it disables custom all-reduce. Expandable is the likely default where memory is
tight (fragmentation has caused OOMs before); classic plus custom all-reduce where decode latency
matters more. Open: how much NCCL all-reduce costs decode against custom all-reduce on a
peer-access box, and whether the appliance picks per box from VRAM headroom. Evidence:
[docs/tensor-parallel.md](docs/tensor-parallel.md), "Custom all-reduce and expandable segments".

## `cpu-offload` — CPU offload for EXL3 weights

**Outcome:** a high-bpw MoE serves on a small card from `--cpu-offload-gb` alone, on any TP degree, near
resident speed at its expected concurrency.

**Unblocks:** a medium MoE at 4 bpw in 16 GiB, the primary goal this was built for, and the appliance's MoE tier.

**Where it stands:** the expert cache is merged and on whenever experts are offloaded. Experts load
straight to pinned host memory, VRAM slots are sized against KV at `--max-model-len`, prefill stages
a layer at a time, and towers take the budget first (phases 1 to 4e of
[docs/expert-cache.md](docs/expert-cache.md)). TP=2 is validated (per-GPU budget, ~94-100% of resident
decode). Output matches resident token for token in eager mode, the cache's acceptance test.

**Candidate, in order:**

1. **Cheaper misses.** Prefill is solved (grouped by expert, ~8x, [docs/moe.md](docs/moe.md) "Prefill
   groups assignments by expert"); a miss at decode still reads the expert over the link. Candidates
   are phase 5's (double-buffered promotion, a CPU tail), each on its own evidence.
2. **Startup headroom.** Two allocations after weight load are missing from vLLM's memory profile
   (the embedding op's `had_left` scratch in flashinfer's autotune, 352 MiB; inductor's ~1.9 GiB
   transient on Ornith-9B) and decide whether a tight card serves at all.
3. **Size slots from a measured link, and say when a drafter will not pay.** `target_share` is gemma
   on the old Skylake host (6.5 GB/s); a startup burst (pinned copy and a mapped read, ~1 s) should scale it
   (this host 28.7 GB/s, godel's 3060 under WSL 23.7). Drafters need less than first thought: MTP with 3
   tokens on Qwen3.6-35B-A3B 4.00bpw gained at every share tried, from +1-13% at 20% of experts in VRAM to
   +18-25% at 40% on godel and +31-48% at 55% here, with no knee. What lost was nvfp4 KV on Ampere:
   FlashInfer runs verify batches as prefills without its TRT-LLM decode kernel (-15%/+11% against
   +16%/+25% with the default KV, godel at 35%). Warn at startup for that combination; the slot target's
   verify-row term needs its own measurement once the link term is in. Data:
   [docs/expert-cache.md](docs/expert-cache.md), "Speculative decoding against residency".

4. **Resident non-EXL3 tensors in the slot sizer** (reported 2026-11-14). Offloading a vision model's experts
   but not its dense vision tower leaves the tower resident, and the sizer does not count it: the slots take
   the room and KV starves. Not a recommended configuration, but it must size correctly rather than fail.
5. **Warn when WSL2 will not pin.** Without `VLLM_WSL2_ENABLE_PIN_MEMORY=1` vLLM declares pinned memory
   unsupported in one log line, and an offloaded model then runs through WSL2's overcommit, which looks like
   a badly performing offload rather than an error. A loud startup warning when experts are offloaded under
   WSL with pinning off (the serve image sets the variable since 2026-11-14).

Phase 5's embedding table is done and on by default (2026-11-15; [docs/cpu-offload.md](docs/cpu-offload.md), "Phase
5: the embedding table on host"); the rest of phase 5 (saved slot state, double-buffered staging, a CPU tail) waits on
its own evidence. Smaller open questions are in [docs/cpu-offload.md](docs/cpu-offload.md), "Open questions".

## `engram-ple` — Serving Qwen4Exp (Qwen3.8-Flash-Next) with its n-gram table off the GPU

**Outcome wanted:** a 180B-class PLE/engram MoE served through the plugin on 32 GB or less, the n-gram table on host or
disk, the rest EXL3, with the MoE expert cache where it helps; and the same path ready for Qwen 4, which may require it.

**What exists (2026-11-04).** turboderp's `Qwen3.8-Flash-Next-exl3` is `Qwen4ExpForConditionalGeneration` (48 layers,
512 experts, 10 active, one PLE layer). Its table is 128 shards x 2.5M rows x 160, about 51B parameters, stored in
`1.66bpw_h4_ng3` as one K=3 trellis ring per row (31 int16 words, 62 bytes), about 20 GB, plus a per-head bias (16 heads).
The same codec as `trellis_embed.py` without the rotation; `exllamav3` decodes it with `ngram_dequant` and streams it from
disk natively. vLLM serves it as PLE: our fork (10-23) has CPU offload (pinned host, UVA); upstream main adds `disk_offload`
(rows read with `preadv` from the safetensors, OS page cache for hot rows). Both take BF16, FP8 or NVFP4 rows only, and
`Qwen4ExpPLEEmbeddingMethod` raises on any quant config other than `Fp8Config`, so an EXL3 checkpoint fails at load.
`Qwen/Qwen3.8-Flash-Next-FP8` stores the table as 52.3 GB of FP8 in 33 of its 131 files.

**Done (2026-11-10).** (1) The survey: every layer has a route; GDN, MoE (512 experts, 10 active), the
sparse attention with its fused 4-shard QKV+indexer linear, `lm_head` and MTP are EXL3 on existing paths,
hyper-connections and the PLE's projections load plain, and `low_latency_gemm` only touches unquantized
linears. (3) The hybrid, without plugin work: `ple_embedding_dtype: "float8_e4m3fn"` in the config makes
`Qwen4ExpPLEEmbeddingMethod.from_quant_config` pick the FP8 table method before it looks at the quant
config. turboderp's EXL3 body (its 7 indexed shards; the EXL3 table is a separate unindexed file) plus the
FP8 release's 132 table tensors copied into files of their own (48 GiB), served from disk with upstream
`main`'s `engram_config={"disk_offload": True}` (the FP8 table is larger than this host's RAM). On a 5060 Ti
at TP=1, 2.05bpw body, eager: coherent output, 13.6-18.1 t/s decode, 60 s load; the expert cache at 25% of
experts in VRAM, 28 GiB hosted, VRAM hit climbing past 69%. Scripts and the venv are in
`/home/bulk/ypell/engram-main` (throwaway; the hybrid dirs reuse one extracted table).

**Plugin-owned table on the fork (2026-11-17), the route chosen over the 0.34 bump and a backport of upstream's
`b44a48c`:** the table stays on disk, rows staged per step through exllamav3's `RowTable` into fixed device buffers,
decoded by `ngram_dequant` in the forward (`vllm_exl3_plugin/engram.py`). Milestone 1 done: the EXL3 body loads and
runs on the fork with a stub table (73 s load, coherent output), and decodes under full CUDA graphs at 22 t/s; vLLM's
default breakable capture failed for EXL3 with GDN layers (fixed 2026-11-22: the plugin's stream guard held the last
forward alive; docs/upstream.md, "CUDA graphs under breakable capture"), and breakable is the default again; QFN 2.05bpw
decodes at 29.7-33.3 ms a token under it, all experts in RAM. Milestone 2 done: the
table streams from disk; staged rows equal exllamav3's reference decode bit for bit and vLLM's hash equals exllamav3's
on a 4096-token step. On a 5060 Ti (2.05bpw_h4_ng4, 28 GiB of experts hosted, 120 slots, batch 1): prefill 1,510 t/s on
rows read fresh from disk, 1,708 with them in page cache (the reads are ~12% of a 3,500-token prefill); decode 21-32 t/s
under full decode graphs (upstream's FP8 hybrid: 13.6-18.1 eager). Next: overlap prefill reads with compute
(RowTable's prefetch worker, unused so far), TP, a test that does not need the 24 GiB table, and
the same path for DeepSeek-V4.1-Flash's engram.

**TP=2 (2026-11-17):** runs by uneven blocks (`tp-uneven-blocks`), exact against TP=1, 36 t/s decode on the 2.05bpw
body. The 3.05bpw body serves at TP=2 here too (2x16 GiB, 40 GiB RAM: 28.1 GiB of experts hosted, 7.0 GiB each in
VRAM, cache coverage 32%/54%): 10.8 t/s, link-bound -- once the host-RAM margin was taken once rather than per rank.
QFN's run-to-run nondeterminism is upstream's: QSA's sparse-indexer top-k (vLLM #54521; PR #67044 canonicalizes it
behind `VLLM_DETERMINISTIC_SPARSE_TOPK`, a second source remains past the indexer budget). With the PR on stock main,
QFN's disk tier is bit-identical to all in RAM on prompts under the budget (2026-11-23). Waiting on upstream; the
bench's QFN entries need it before they can gate on QFN.
The native trellis PLE method is done (the plugin-owned table above); its bit depth per user
(`EXL3_NGRAM_REVISION`/`_FILE`) answers most of the `-ngb` question left from the retired `category-bits`.

## `tied-embeddings` — An embedding policy for tied models

**Outcome:** tied models served without the trade they make today. Merged from `quantized-embeddings` and
`quantize-embeddings-pipeline`. Untied models are settled: on-load blockq by default for dense checkpoints,
a trellis table from the pipeline (`-eb`, K=4, K=5 at 5 bpw up). A tied model is served from its head's
trellis (no extra bytes, a KLD tax: +0.0216 on gemma-4-12B), or with a second table beside the head
(`EXL3BlockQTiedEmbeddingMethod`, or `-eb`, since conversion unties).

**Unblocks:** gemma-class tied models at their best quality per byte.

**Candidate:** measure the two-table arrangement against head-served on a tied model, now that `-eb` makes it
the default; then the open idea of one tensor serving both roles (FP8 was the earlier candidate, untested).
Also open: tied plus blockq at TP>1 is unproven. The embedding quant-config default no longer breaks external
drafters: it is fixed plugin-side as of 2026-12-21 (see "Resolved" in
[docs/format-and-loading.md](docs/format-and-loading.md)). An upstream offer would have to bring the source-side half
with it: the draft `VllmConfig` carrying the drafter's own `quant_config`, plus `map_draft_quant_config` covering more
than ModelOpt.
Evidence: [docs/embeddings.md](docs/embeddings.md).

## `vision-serving` — Vision that works on a small card without per-model tuning

**Outcome:** a multimodal EXL3 checkpoint serves with images on 16 GiB with no hand-picked image cap.
Merged from `multimodal` and `encoder-offload`. Images work (gemma-4, Qwen3.6, Qwen3.8 read fine detail);
quantized vision towers are deprecated, so the encoder runs dense and offloaded, outside the plugin.

**Unblocks:** vision as a default capability rather than a per-model tuning exercise.

**Candidate:** the encoder's resident cost, not its weights: the chunking work was built and measured on a
few models, so validate it across the families in use (GLM still re-makes a `torch.cat([q, k])` copy that
`qwen2_5_vl` avoids). Autosizing the image cap against measured headroom is the fallback, built only if
chunking is shown insufficient. A minimal image-conditioned `bench/` entry is the cheap regression guard once
an image fixture is committed. Evidence: [docs/media-encoders.md](docs/media-encoders.md).

## `capability-suite` — Measuring capability through the served path

**Outcome:** task-level numbers for a configuration as it is served (quantized weights, embedding and KV),
so quality claims stop being divergence figures plus impressions.

**Unblocks:** a direct answer to whether body bits change task outcomes, which also decides how much
`cpu-offload`'s higher-rate case is worth.

**Candidate:** the `gemma-4-12B` bpw ladder (3.00 / 3.50 / 4.00, embed and head fixed) on GPQA-Diamond via
evalscope, extremes first: if 3.00 and 4.00 do not separate at 198 items, the question closes for the range.
A cheaper shakedown first: the 27B's reasoning-effort ladder (one set of weights, a known-large effect).
Settled so far: 4-bit TurboQuant KV costs nothing detectable, and agentic harnesses distort Q&A benchmarks.
Design rules and results: [docs/capability-suite.md](docs/capability-suite.md).

## `swe-reasoning-rerun` — swe on traces that keep the agent's past reasoning

**Outcome:** every card's and every open experiment's swe measured on kept-reasoning traces
(`ctx_trace.py --swe_reasoning match`, the default since 2026-11-14), the stripped traces retired.

**Why:** stripped, Qwen3.5/3.6 templates collide (35-93% of thinking turns malformed, the MoE's swe floor 5.8x wild's,
calibration's swe gain hidden: [docs/qbench.md](docs/qbench.md), "The swe slice: a format collision"). The published
cards show little sign of it (1-4 malformed turns of ~150, floors at wild's), so for them this removes an unknown.

**Order:** the Qwen3.6-35B-A3B MoE questions first (calibration's swe effect over draws, the swe draw lottery, the
agent slice), then Qwen3.8-27B and Ornith-1.5-9B (agentic-weighted composites), then MiniCPM5-2B (cheap). A rerun
moves the old `eval_swe.json` aside: eval-traces reuses a trace that exists.

## Loose ends

*Small residue of retired items: a line each, done when convenient.*

- Smoke-load every rung in vLLM before its card is built: qbench scores through exllamav3, so a checkpoint vLLM cannot
  load got a full card (Qwen3.5-2B, a nested `text_config.tie_word_embeddings` left true; fixed in the converter
  2026-11-15). Load, a few greedy tokens, done.
- Report upstream: exllamav3's `update_config` unties only the top-level `tie_word_embeddings`, so a tied multimodal
  model (Qwen3.5 small sizes, gemma-4) converts unloadable in vLLM (deps/exllamav3 `0705af6f`).
- qbench: two processes that both find a reference store missing race -- one regenerates it, the other fails on the
  half-built directory (`FileNotFoundError` on `logits_*`). Lock or wait on the store. Seen 2026-11-14 when the
  Qwen3.6-35B-A3B job's 200 GB logit-cache cap had evicted the diagnostic slices' references during swe800 work.
- Log a warning before the plugin's first exllamav3 import when `exllamav3_ext` is not prebuilt: the JIT build
  that follows is minutes of silence, and an indefinite one on a stale build lock (field notes, 2026-11-14).
- The embedding quant-config default (`vllm-embed-quant-config`) has its drafter fix in the plugin now; offering it
  upstream means offering that fix with it (`tied-embeddings`).
- `calibration-mix`: whether the conversational slice's 3% wild cost is dilution, with a share that takes nothing
  from ctx ([docs/calibration.md](docs/calibration.md)).

## Recently closed

*One line each, newest first. Prune to ~10 when appending; the cut of 2026-11-05 exceeds that for one window, so stale references still land.*

- `tq-embed-transient-oom` — closed 2026-12-17: the capped budget kept no margin for torch's fragmentation, so a 16K tq4 prefill overran it by 20 MiB once 319a20d773 removed the accidental slack; fixed by keeping the margin under the cap (96e2610d3d); see [docs/kv-formats.md](docs/kv-formats.md) "Three bugs".
- `exl3-dev-bump` — closed 2026-11-25: the fork carries upstream dev (2d79ab55); bench exact but the known near-tie, plugin tests green, scaled_hessian pinned off and moved to `exl3-1.6.4-defaults`; see [docs/upstream.md](docs/upstream.md) "What the dev merge cost".

- `multi-draw` — closed 2026-11-15: a draw's swe rank does not transfer across disjoint session sets (winners land at the other trace's mean), so there is no draw to select; `quantize --draws` and `probe.py` remain for yardsticks and the YAQA/recipe gate; reopen only with a much larger kept-reasoning selection trace; see [docs/calibration.md](docs/calibration.md) "A draw's swe rank does not transfer".
- `blockq-on-load` — closed 2026-11-05: on-load blockq is the default with an LRU-capped cache, and the pipeline emits trellis embeddings (`-eb`); see [docs/embeddings.md](docs/embeddings.md).
- `repair-tool` — closed 2026-11-05: `tools/quantize_embedding.py` repairs published checkpoints (`--sidecar`, `--trellis K`); on-load blockq makes it optional; see [docs/embeddings.md](docs/embeddings.md).
- `exl3-metadata` — closed 2026-11-05: see [docs/format-and-loading.md](docs/format-and-loading.md).
- `calibration-mix` — closed 2026-11-05: the conversational mix is the pipeline default; share tuning left as a lead; see [docs/calibration.md](docs/calibration.md).
- `trace-sampling` — closed 2026-11-05: traces sample with each model's own profile; see [docs/calibration.md](docs/calibration.md).
- `pipeline-throughput` — closed 2026-11-05: see [docs/calibration.md](docs/calibration.md).
- `card-composite` — closed 2026-11-05: cards answer which size and justify a duplicate against references, scored as served; see [docs/qbench.md](docs/qbench.md).
- `category-bits` — closed 2026-11-05: head bits on a static ladder, vision dense; the n-gram table's depth carries on under `engram-ple`; see [docs/qbench.md](docs/qbench.md).
- `upstream-queue` — closed 2026-11-05: not maintained; findings worth sending upstream live in [docs/upstream.md](docs/upstream.md).
- `recall-slice` — closed 2026-11-05: kept, confident errors and kept by band are on the card, from per-model slices that refuse thin models; see [docs/recall.md](docs/recall.md).
- `bench-cache-control` — 2026-11-05: merged into `bench-gaps`.
- `bench-suite` — 2026-11-05: merged into `bench-gaps`.
- `multimodal` — 2026-11-05: merged into `vision-serving`.
- `encoder-offload` — 2026-11-05: merged into `vision-serving`.
- `quantized-embeddings` — 2026-11-05: merged into `tied-embeddings`.
- `quantize-embeddings-pipeline` — 2026-11-05: merged into `tied-embeddings`.
- `yaqa` — 2026-11-05: refocused as `yaqa-probe`.
- `kvarn-accuracy` — 2026-11-05: moved to FUTURE.md.
- `qbench-noise-floor` — 2026-11-05: moved to FUTURE.md.
- `mtp-turboquant` — 2026-11-05: moved to FUTURE.md.
- `kv-nvfp4` — 2026-11-05: moved to FUTURE.md; back 2026-12-16.
- `transformers-backend` — 2026-11-05: moved to FUTURE.md.
- `gemma4-e2b` — 2026-11-05: moved to FUTURE.md.
- `gguf-our-imatrix` — 2026-11-05: moved to FUTURE.md.
- `gemma4-recipe` — 2026-11-05: moved to FUTURE.md.
- `turboquant-sliding-window` — 2026-11-05: moved to FUTURE.md.
- `turboquant-boundary-tax` — 2026-11-05: moved to FUTURE.md.

- `moe-recipe-grouping` — closed 2026-10-26, see [docs/qbench.md](docs/qbench.md) "KL floors, flat
  scaling, and where recipes stop paying". `sc_measure -g experts` measured Qwen3.6-35B-A3B in ~5 h
  (371 targets, not a GPU-week), and the recipe loaded and converted. It did not beat uniform `-hq`:
  floor-fit +14%/-2% and measured-floor +26%/-12% (wild/swe excess). `-hq` stays the MoE default.

- `half-rate-tensors` — closed 2026-10-24, see [docs/calibration.md](docs/calibration.md) "Half-integer
  rates". The plugin serves 1.5/2.5/3.5 bpw (`tests/test_half_widths.py`); half-step recipes beat
  integer ones at equal size on both models measured (0.6B -6..-12%, 9B -4..-6%), so `quant.py` solves
  recipes with `-ks 0.5` and builds native half-rung baselines.

- `turboquant-prefill-transient` — closed 2026-09-12, see
  [docs/memory-accounting.md](docs/memory-accounting.md). TurboQuant's continuation
  prefill allocated five buffers sized by `cached_len` or `max_model_len`: 1024 MiB
  standing plus 774 MiB of growth per 100K prefill, against a 2.65 GiB KV cache. Two
  fixes. A discarded set of profiling builders was setting the workspace high-water mark
  before auto-fit ran, which no amount of correct sizing downstream could undo; and the
  cached prefix does not need to be attended in one piece at all, because every query
  sees all of it and only the current chunk is causal, so it slabs and merges by
  log-sum-exp. 1580 MiB back at the peak for ~1% of prefill throughput, agreement with
  the old path to one bf16 quantum per call, identical greedy output at 100K. The
  feared part — causal bookkeeping across chunks — did not exist; the split point is
  exactly where the mask changes character. It *does* buy context, established
  2026-09-12: full declared 262144 on the 16 GiB card at `gpu_memory_utilization=0.975`,
  against 150,528 at the old 0.86 ceiling. What it does not do is buy it *automatically* — auto-fit still
  cannot see these consumers, so the operator finds 0.975 by hand, which is
  `kv-budget-margin`'s whole job.

- `exl3-149-quality` — answered 2026-09-10, **no**, see [docs/qbench.md](docs/qbench.md)
  "Did the exllamav3 v1.4.9 bump cost quality?". Dense (Qwen3-8B, 3.0 and 4.0 bpw) is
  **bit-identical to full float precision** across the bump, which is the expected result
  once you notice upstream's kernel work was MoE-scoped and a dense model never enters
  those paths. MoE (Qwen3.5-35B-A3B) does change and by 0.011% of mean KLD — four orders
  below the value. So the 12-of-16 gate failure that raised the fork-or-not question was
  selection churn plus a max-over-63-positions statistic, and the one genuinely
  path-scoped change is numerically negligible. No fork, no revert, no pin. Method notes
  matter more than the numbers here: the MoE side needed no bf16 reference (EXL3 2.00bpw
  scored against EXL3 3.00bpw puts both arms through MGEMM), which is what kept a 70 GiB
  download unnecessary, and qbench's result cache is not keyed on engine version so the
  first attempt silently replayed a nine-day-old run.
