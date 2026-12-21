# Upstream: what we owe other projects, and what we want from them

*The queue of outward-facing work, in one place. Tracked in TODO as
`upstream-queue`, which is a pointer to this note rather than a duplicate of it.*

This project accumulates findings about other people's code faster than it acts on
them, because acting is a different kind of work: a measurement is finished when it is
right, an upstream contribution is finished when someone else agrees. Scattered across
TODO items and subject notes, that queue was invisible as a queue — you could not see
what was ready, what was blocked, or what was worth doing first.

## What belongs here, and in what shape

Three shapes, and confusing them is how good findings get filed badly:

- **Patch** — we carry a diff, it works, and someone else would want it. The bar is
  that it is defensible *as a general change*, not as a thing that unblocks us.
- **Report** — a defect or gap we can demonstrate but should not unilaterally fix,
  usually because the right fix is a design decision that belongs to the maintainers.
- **Question** — we do not understand something well enough to file it yet, and the
  honest first move is to ask rather than to assert.

A fourth category earns its place by exclusion: **carried, not offered** — patches we
depend on that nobody else plausibly wants, which are ours to maintain and not worth
anyone's review time.

**The strongest items share a property**: they cost the recipient nothing to accept
beyond the fix itself. No adoption of our format, no dependency on this plugin, no
agreement with our design taste. Where an item fails that test it is noted, because it
changes both the priority and the framing.

---

## vLLM

### Ready to offer

**`vllm-transformers-backend-logit-softcap` — half a patch.** The Transformers backend
reads only `logit_scale`, never a non-standard spelling (MuseGlimmer's
`output_multiplier`), and `LogitsProcessor` applies its scale *after* the soft cap where
such a model needs it before. Upstream landed `soft_cap=final_logit_softcapping` at
0.28; these two remain. The fix is the fold-into-cap identity, which the existing
`LogitsProcessor` expresses exactly and which reduces to today's behaviour when the
multiplier is 1:

```
tanh(z / (T/m)) · (T/m) · m  ==  T · tanh(z · m / T)
```

*Evidence*: greedy output is unaffected (both transforms are monotonic), but every
reported logprob and every temperature-dependent sampling decision is wrong by 1/0.196
≈ 5.1x in effective temperature. Gated by `bench/` entry
`muse-glimmer-30B-2.0bpw-via-transformers-backend`, which captures at 0.000e+00 with the
patch and is what verified the halving is arithmetically identical to the pre-0.28 form.

**`vllm-replicated-linear-weight-loader-v2`.** `ReplicatedLinear` is the one
`LinearBase` subclass with no `weight_loader_v2` branch, which any quantized multimodal
model on the Transformers backend needs. Untouched upstream through 0.28.
*Before filing*: check the `RowvLLMParameter`-narrowing edge noted in
[transformers-backend.md](transformers-backend.md) — it is the one place this could be
wrong in a way review would catch and we would not.

**`vllm-turboquant-continuation-prefill-copy` — one line each for K and V.**
`TurboQuantAttentionImpl._continuation_prefill` assembles the cached + current K/V as

```python
k_full[:cached_len] = k_cached_trim.to(qdtype)
v_full[:cached_len] = v_cached_trim.to(qdtype)
```

The inverse rotation immediately above emits **fp16** (deliberately -- the comment cites
fp16 tensor cores), while `qdtype = query.dtype` follows the model and is **bf16** on
every model that reaches this path. So `.to(qdtype)` is a real conversion, and being
out-of-place it materializes a second full-context tensor that the slice assignment then
reads once and drops. `Tensor.copy_` converts inside the copy:

```python
k_full[:cached_len].copy_(k_cached_trim)
```

*Evidence*: measured at the real shapes (Hk=4, D=256, cached_len=117,401, fp16 -> bf16
through a transposed view) the assignment peaks at **230.0 MiB** and `copy_` at **0.0**,
bit-identical output. A CUDA memory capture of a 117K-token prefill on Qwen3.8-27B put
the four `_continuation_prefill` buffers at 914 MiB of a 930 MiB peak; this removes one
of them outright and the V-side equivalent at its own peak. Worth ~10K tokens of context
on a 16 GiB card.

*Still present on main* (checked 2026-09-02 at `e3e1241003`; the file has diverged for
the KV-layout refactor but these lines are untouched, and the only recent commit to it is
an unrelated MLA fix).

*Confirmed in situ*: three buffers remain live at the peak (`1080` k_full, `1081`
v_full, `1065` the rotation) at 232 MiB each on a 118,784-token context, where four would
have been 928 MiB. The isolated measurement and the served one agree.

*Not offered, and not pursued* -- the other two candidates were costed and declined:

- **Eliminating `1065`, the rotation temporary** (a third of what is left). Layout is not
  the obstacle: `k_full[:cached_len, h, :]` is a strided view with `ldc = Hk*D`, and
  `torch.mm` writes into one at zero cost, so a per-head loop of four small mms would drop
  the allocation outright. The obstacle is dtype -- the rotation is fp16 by design
  (`_tq_Pi_half = H.to(torch.float16)`) while `k_full` follows the query into bf16, and
  `mm` will not write fp16 inputs into a bf16 out. The clean version makes the dequant
  kernel emit bf16 so the path is single-dtype, which is a change to *their* numerics for
  *our* memory, argued from one card.
- **Chunking the KV dimension** with flash-style accumulation, the only thing that changes
  the shape rather than the slope. That is a rewrite of an attention backend we do not own.

Neither is plausibly monkeypatchable, neither is a patch worth carrying against a moving
backend, and neither matches the shape of ask that has been landing (see *Priority, and
the reasoning*). The asymmetry is the point: one line recovered 232 MiB because it asked
nothing of anyone's design; the remaining 692 MiB would cost a fork.

*The consequence*: TurboQuant's prefill transient stays at **6144 B/token, linear in
cached context** -- an axis the profile run never varies, so vLLM reports the same peak
activation for a 4K session and a 130K one. TQ headroom cannot be validated by a short
prompt, and the `--kv-cache-memory` pin stays load-bearing on tight configs. fp8 has no
equivalent problem: its transient is chunk-scaled, and the chunk is exactly what the
profiler varies.

**Declining to *offer* these is not declining to *have* them, and that distinction became
load-bearing on 2026-09-08**, when `kv-pager` died and KV eviction/offload went off the
table categorically. Compression is the only remaining lever on declared context per card,
so the 692 MiB is back in scope as work we carry -- and it was carried, on 2026-09-12:
see [memory-accounting.md](memory-accounting.md). Both the reserve and the transient are
gone, for 1580 MiB at the peak. Two things reopen at the same time, and both were missed above
because the framing was "what would upstream take":

- **A third option on the rotation temporary that argues with nobody.** The costing went
  straight from "per-head `mm` with `out=`" (dtype-blocked) to "make the dequant emit bf16"
  (their numerics, our memory) without considering *slabs*: rotate a few thousand tokens at
  a time and copy each slab into `k_full`, and the buffer is O(slab) with the dtypes,
  kernels and arithmetic all unchanged. It is a loop bound, not a design change.
- **Chunked-KV is not the rewrite it was priced as.** Both primitives already ship:
  `flash_attn_varlen_func` takes `return_softmax_lse=` and `out=`, and
  `vllm/v1/attention/ops/merge_attn_states.py` is written for precisely this split --
  prefix output/LSE from cache, suffix from the current chunk, with a
  `prefill_tokens_with_context` argument -- and upstream's own FLASH_ATTN backend merges
  that way in five places. The remaining work is causal bookkeeping across chunks.

**And there is a second cost the captures may not have counted.**
`TurboQuantMetadataBuilder._reserve_workspace` reserves the two fp16 dequant buffers at
`round_up(max_model_len - 1, block_size)` whenever chunked prefill is on and
`max_num_batched_tokens > 128` -- 4096 B/token of *declarable* context, ~486 MiB at 128K
on Hk=4/D=256, independent of whether a continuation ever runs. Unlike the transient it
prices the declaration rather than the request, which is the axis the appliance sells. It
is not obviously inside the 0.828 GiB figure in [kernels.md](kernels.md), and which side of
`consumed`/`peak_activation` it lands on has to be measured before it is designed around.

### Blocked on a design decision that is not ours

**`vllm-embed-quant-config` — the 86-file problem.** 86 of 131 vLLM model files omit
`quant_config` when constructing their `VocabParallelEmbedding`, so no quantized
embedding can be served on those architectures — silently dense for a tied model, a load
failure for a block-quantized one. Our patch defaults it from
`get_current_vllm_config()` in one place.

*Strength*: an ecosystem fix rather than ours alone — `vllm-gguf-plugin` is blocked by
exactly the same gap.

**Reproduced with official tools only, 2026-08-25 — no EXL3, no plugin, no format of
ours.** llm-compressor's embedding example validates on `pythia-1.4b` and states the
result is "ready to be loaded into vLLM". Pythia is `GPTNeoXForCausalLM`, which vLLM
serves from `gpt_neox.py:208` — a file that builds its embedding as
`VocabParallelEmbedding(config.vocab_size, config.hidden_size)`, no `quant_config`. So
following their documented recipe on their own example family produces a checkpoint
vLLM cannot load:

```
# llm-compressor, in its own venv (it wants transformers <= 5.14.1)
QuantizationModifier(config_groups={"embedding": {"targets": ["Embedding"], "weights":
    {"num_bits": 4, "type": "int", "symmetric": True, "strategy": "group",
     "group_size": 64}}})
# -> gpt_neox.embed_in.weight_packed / weight_scale / weight_shape, format pack-quantized

# stock vLLM v0.28.0
ValueError: There is no module or parameter named 'embed_in.weight_packed' in
GPTNeoXModel. The available parameters belonging to embed_in
(VocabParallelEmbedding) are: {'embed_in.weight'}
```

With `vllm-embed-quant-config` applied the same checkpoint loads and generates. That is
the whole report: their tool, their example model, their compatibility claim, and a
one-file fix.

**Two details that make it a better report than ours would have been.** The failure is
*loud* here — compressed-tensors' packed tensors have nowhere to land, so it raises,
where our tied-EXL3 case degrades silently. And it needs no argument about whether
embedding quantization is worthwhile: llm-compressor already shipped the feature and
documented the claim.

**Count re-verified on v0.28.0**: 85 of 131 model files constructing a
`VocabParallelEmbedding` omit `quant_config` (was 86 of 131 at v0.27.0). Affected files
include `gpt_neox.py`, `opt.py`, `bloom.py`, `phi.py`, `minicpm.py`.

**The speculative-decoding objection stands — measured 2026-08-25, after being wrongly
withdrawn earlier the same day.** Reverting *only* this patch on v0.28.0 and running the
target with `google/gemma-4-12B-it-assistant` as drafter loads cleanly; with the patch it
fails:

```
ValueError: There is no module or parameter named 'model.embed_tokens.weight' in
Gemma4MTP. The available parameters belonging to model.embed_tokens
(VocabParallelEmbedding) are: {'model.embed_tokens.trellis', 'model.embed_tokens.mul1',
 'model.embed_tokens.svh', 'model.embed_tokens.suh'}
```

The mechanism, now traced rather than inferred. `vocab_parallel_embedding.py:299` reads
`if quant_config is not None: quant_method = quant_config.get_quant_method(...)`, and
`get_draft_quant_config` correctly returns **None** for a drafter with no quantization
config of its own — so upstream gives it `UnquantizedEmbeddingMethod` and its plain
`.weight` loads. **Our patch turns that `None` into the ambient config**, which is the
target's, so the drafter's embedding is built in EXL3's shape and its own weight has
nowhere to land.

*A wrong turn worth recording*, because it is the kind that survives review: the chain
through `config/speculative.py`'s `method == "mtp"` branch — which does copy the target's
quantization onto the draft, with a comment saying it is for drafters living inside the
target checkpoint — looks like an exact fit and is not the cause here. It was refuted by
reverting one patch, which is the test that should have come first.

*The drafter break does not reproduce with official tools, and cannot* — it is caused by
this patch, not by anything upstream ships. That makes it not a second bug report but the
**reviewer's first objection, answered in advance**: here is the gap, here is a
reproduction on your own example model, and here is why the obvious fix breaks
separate-checkpoint drafters, measured rather than supposed.

*So the two candidate fixes from 2026-08-20 stand unchanged*: condition the ambient
default on the module belonging to the model the config describes (which
`VocabParallelEmbedding.__init__` cannot know), or fix the drafter's config so it stops
misdescribing what is being built. The second remains the cleaner contribution.

**And the patch is load-bearing for correctness, not only for loading.** The same run
without it produced `'1111.11.11.1.11.'` from `turboderp/gemma-4-12B-it-exl3` — it loads,
runs, and emits garbage, where the `bench/` entry with the patch captures correct output.
The path is now traced, and it is not the "silently dense" case at all — it is *our own*
predicted silent weight loss, observed for the first time.

Nothing leaked: the tied EXL3 checkpoint really does carry a dense
`model.language_model.embed_tokens.weight` `(262144, 3840)` BF16 *alongside*
`lm_head.trellis`, which is the pipeline defect [embeddings.md](embeddings.md) records —
the quantizer writes a full embedding regardless of tying. So
`UnquantizedEmbeddingMethod` loaded a real tensor and the embedding was fine. The head
was not:

1. with no quant method requested for the embedding, `config.py:566`
   (`self.embed_prefix = prefix`) never runs, so `embed_prefix` keeps its
   `"model.embed_tokens"` default from `:101`;
2. gemma-4 nests the embedding at `model.language_model.embed_tokens`;
3. `get_cache_scale_mapper` therefore renames `lm_head.*` onto a path that does not
   exist (`:406`), and `embedding_is_quantized()` is true so the rename does fire;
4. the trellis lands nowhere, **nothing objects**, and the tied head is left with no
   weights — hence plausible-looking garbage rather than an error.

That is verbatim the hazard the `quantized-embeddings` item ([embeddings.md](embeddings.md)) predicted: *"`get_cache_scale_mapper`
still fires with `embed_prefix` at its `model.embed_tokens` default, routing 755 MiB of
trellis to a module path that does not exist on a nested model, and nothing objects — so
the silent weight loss wants a guard of its own."* This run is the first observation of
it, and the argument for building that guard: the failure is completely silent and the
model keeps serving.

### Reports, not patches

**~~Media encoders cannot be offloaded, on any model, in any format.~~ Closed by
upstream in v0.29.0 — do not send.** Checked 2026-09-12 before writing it up, per the
standing check below, and it was already fixed: `BaseOffloader.supports_tower_offload`
plus a second `wrap_modules` call site in `SupportsMultiModal._mark_tower_model`, whose
comment states this item's diagnosis in the same words we had. UVA opts in;
`PrefetchOffloader` deliberately does not. Verified working on our fork:
`--cpu-offload-gb 2 --cpu-offload-params visual` offloads exactly 0.86 GiB on
`Qwen3.8-27B-exl3@3.00bpw`, and a 4032x3024 photo is described correctly on one 16 GiB
card. Details in [media-encoders.md](media-encoders.md).

*The lesson is the process one.* This was the largest-payoff item in the queue and the
one we had most reason to feel ownership of, and it cost nothing because someone
checked. That is the **fifth** time `check-upstream-before-patching-vllm` has paid; it
is now cheaper to look first than to decide whether looking is worth it.

**What the fix did not solve, and may yet be worth reporting.** Offloading the tower
weights is necessary and not sufficient: the encoder *cache* and the tower *transient*
stay resident, and on a small card they are the larger cost. Two candidates came out of
that measurement, neither yet filed:

- **`--limit-mm-per-prompt`'s `width`/`height` do not limit anything** — they size the
  profiling dummy only (`ImageDummyOptions`, read solely in `dummy_inputs.py`), while
  `count` in the same dict is enforced. A 512x512 "limit" budgets 256 tokens and then
  serves an 11844-token image, a 46x overrun that OOMs after an otherwise correct
  profile. Reproducible in one command; the honest report is a documentation/naming
  defect rather than a sizing bug, which makes it easy to send and easy to dismiss.
- **FA2's ViT path reports OOM as `RuntimeError: torch_call_dispatcher("aten::empty_like",
  ...)`** through the torch stable ABI, with no byte counts and no mention of memory. Pure
  diagnosability, small, and independent of the above.

**TurboQuant and sliding-window models — a cluster, in decreasing confidence.**
Everything here is measured on `Laguna-XS-2.1-exl3@3.00bpw` at v0.28.0; see TODO
`turboquant-sliding-window` for the full reproduction.

1. **The documented `sliding_window` keyword crashes.**
   `--kv-cache-dtype-skip-layers sliding_window` is a supported spelling
   (`layers/attention/attention.py` matches it literally), but combining it with a
   turboquant cache dtype raises `ValueError: invalid literal for int() with base 10:
   'sliding_window'` — turboquant merges its own boundary skips with
   `sorted(existing | set(boundary), key=int)`. One line, and it blocks the exact
   invocation the feature is for. **Highest confidence, smallest fix.**
2. **`page_size_padded` goes stale when `block_size` is scaled.** The unifier's
   block-scaling branch does `replace(layer_spec, block_size=new_block_size)` and leaves
   the padded page alone, so `unpadded_page_size_bytes` overtakes it and the property's
   own assert fires. Confirmed by patching it: the assert clears and the next wall
   appears. In 0.28 it is the *sliding* spec that carries the padded page.
3. **The first/last-N sibling page class is unimplemented — and upstream says so.**
   With (2) patched, a turboquant layer fails as not divisible and not paddable, because
   the pool holds three page classes rather than two: turboquant auto-adds its own
   boundary skips, producing a native *full-attention* spec alongside native *sliding*
   and turboquant *full*. `Platform._align_..._block_size` handles one padded class and
   carries two comments reading `# To add the first/last-N sibling:`. That sibling is
   TurboQuant's boundary protection. **This is the real blocker**, and it is a design
   question rather than a patch we should write.
4. **Unexplained, and must not be filed yet**: turboquant reports
   `kv_cache_dtype not supported` for `turboquant_4bit_nc`, a dtype in its own
   `supported_kv_cache_dtypes`, with the full string reaching the backend. Reproduces on
   both gemma-4 and Laguna, so it is not model-specific. Hypothesis — boundary skips
   give some layers `"auto"` and global backend selection then validates turboquant
   against a native-dtype group — is unverified. **Settle before reporting.**

*Framing note*: `--kv-cache-dtype-skip-layers` is a **supported configuration** in 0.28,
not something we are abusing. `CacheConfig.skip_page_size_padded` is documented for
exactly it. That makes these bug reports against an intended feature rather than feature
requests, which is a much easier conversation.

**`--disable-sliding-window` fails on gemma-4.** vLLM assigns
`hf_text_config.sliding_window = None` (`config/model.py`), but transformers 5.x
declares `sliding_window: int = 512` on `Gemma4TextConfig` as a non-optional annotated
field and rejects it: `TypeError: Field 'sliding_window' expected int, got NoneType`.
A vLLM/transformers contract mismatch; it works on models whose config permits the
assignment, which is why it is not universally broken. Small, and belongs to whichever
side owns the contract.

**Plain `nn.Linear` modules are unreachable by any quantization plugin.** vLLM's native
MuseGlimmer builds its vision adapter as `self.c_fc = nn.Linear(...)`, which never
reaches `get_quant_method`, so a checkpoint with a quantized adapter cannot be served on
the native path at all. `DFlashQwen3Model.fc` is the same shape. Was gated as a
known-broken `bench/` entry on turboderp's 2.00bpw; since 2026-11-09 that entry
(`muse-glimmer-30B-2.5bpw-native`) runs our checkpoint, which keeps the vision path
unquantized, and its description keeps the measured error. Nothing now watches for
upstream fixing it. *This is the general form of the `embed-quant-config` problem*, and a
fix worth filing should be judged against both.

**A cold torch.compile costs 35K tokens of declared context, permanently** (measured
2026-09-12). `profile_run()` executes inside `memory_profiling()`
([gpu_worker.py:553](../deps/vllm/vllm/v1/worker/gpu_worker.py#L553)), that context resets
peak stats on entry ([mem_utils.py:291](../deps/vllm/vllm/utils/mem_utils.py#L291)), and
the activation term the KV budget subtracts is `torch_peak - torch_allocated`. On a cold
cache the first forward is also the compile, so inductor's compile-time allocations set
the mark. Measured on `Qwen3.8-27B-exl3@3.00bpw` at `gpu_memory_utilization=0.975`, the
same config reports **0.77 GiB of peak activation cold and 0.18 GiB warm** — a 0.59 GiB
difference, 35K tokens of `max_model_len`, and the difference between auto-fit declaring
the model's full 262144 and clamping it. `consumed` and CUDAGraph memory are identical
across the pair, and a warm *load* of the same artifact costs nothing, which is what makes
it attributable to compilation rather than to the graph.

*Why it is worth someone's time*: every operator's first launch after a version bump or a
flag change is the cold one, and the penalty sticks for the life of that process while
looking like a property of the release. **A downstream deployment already carries a
workaround for it** — the appliance project hit this independently and does warmup runs to
get a warm cache before the run that has to declare context — so this is a report about
removing a workaround people are already writing, not a hypothetical. It also makes any memory measurement silently
cache-dependent — the shape of the problem `bench-cache-control` exists for on our side.
Candidate fix is a reset between compilation and the measured forward, or compiling
outside the window.

**Not fileable yet** by the standing check below: everything above is a stock-vLLM
mechanism with no plugin involvement, but it was measured on the fork with an EXL3 model,
and *what* the compiler allocates is still a suspicion (inductor autotuning, on the
strength of `benchmark_combo_kernel: True` in the config) rather than a measurement. Both
gaps are cheap to close: one stock build, one stock model, one cold-then-warm pair.

### Carried, not offered

**`vllm-fused-param-capability-check`** — lets a parameter declare it splits fused
checkpoint tensors itself. Qwen3.5 will not load without it and `handles_fused_shards`
has no upstream equivalent, but it is a hook shaped around how this plugin loads. No
second consumer is known, so it is ours to maintain until one appears.

### What the 0.29 bump actually cost

Predicted 2026-09-08 against `v0.29.0rc6`, done 2026-09-09 against `v0.29.0`
(`98dff2a81d`, 187 commits past `v0.28.0`). Recorded together because the prediction was
half right in a way worth remembering.

**Right about the patches.** All seven were checked against `v0.29.0` before rebasing and
none had been fixed upstream, so nothing retired. TurboQuant's own code was frozen exactly
as measured -- `_continuation_prefill` and `_tq_Pi_half` byte-identical -- and the rebased
series is line-for-line the 0.28 series apart from two comment lines. Two commits needed
resolution:

- **`81566217e`** (page geometry, was `86e3b1eef`) in `v1/core/kv_cache_utils.py`, which is
  the KV-spec plumbing the prediction named. Upstream replaced
  `layer_spec.indexes_kv_by_block_stride` with `not isinstance(layer_spec, MLAAttentionSpec)`
  and **deleted the attribute from the tree**, so keeping our side of that conflict would
  have been an `AttributeError` at cache construction.
- **`fe1cdc942`** (the embedding `quant_config` default, was `c69d01ed8`) in
  `vocab_parallel_embedding.py`, which the prediction did not look at. Upstream added a
  keyword-only `quant_method` for model-specific preselection and reshaped the dispatch, so
  the fallback moved above it and is now gated on `quant_method is None` too.

**Wrong about where the cost would land.** The patches were the cheap part. The expensive
part was two *plugin* assumptions about how vLLM discards a tied model's `lm_head.*`, both
silent until 0.29 stopped doing it: see
[embeddings.md](embeddings.md) *A tied head vLLM used to throw away*. The lesson generalizes
past this bump -- a survey of what our patches touch does not cover what our plugin
*assumes*, and only the second kind fails silently.

**Also worth knowing for the next bump.** MoE router logits changed on non-SM90 CUDA cards:
`allow_cublas_router_gemm` used to require `allow_specialized_router_gemm` (SM90+, family-120
excluded), so sm120 computed the router GEMM through `F.linear` in bf16 and copied to fp32;
0.29 gates it on `(is_cuda() or is_rocm()) and no_bias`, so the same card now gets the cuBLAS
bf16xbf16->fp32 epilogue with no intermediate rounding. Deterministic, reproducible, and
*more* accurate -- but it moves top-k selection often enough to flip 3 of 63 argmax positions
on `qwen3.5-35B-A3B` at 2.00bpw.

### What the 0.32 bump actually cost (2026-10-23)

Done the day it was surveyed, on `appliance/v0.32.0` (16 commits on `v0.32.0`). The survey was
right that nothing of ours was fixed upstream except the autotune backport (dropped), and that
the conflicts would be in the memory and TurboQuant plumbing; it was wrong about where the
breakage would land, again.

**Conflicts, all resolved without changing our behavior:** the Transformers backend's import
block; `boundary:N` (upstream reworked the same parser for UltraQuant and fixed the
index/keyword sort itself, so ours dropped its sort key and now applies `boundary:N` to both
packed-KV backends); the workspace floor (upstream added persistent per-lane resources beside
our shrink, both kept); the vision-MLP chunking, whose conflict block carried code upstream had
deleted (`FusedInputNorm`), so only our two functions were taken. The three `ReplicatedLinear`
commits were squashed into the one correct state.

**What failed, and it was not in the survey:** Muse Glimmer via the Transformers backend.
transformers >= 5.17 needs the vision rope type "axial", which transformers' own config class
supplies through `default_rope_type`; vLLM's vendored config class, which replaces it in
`AutoConfig`, did not. Fixed in our `1f3b03290`; upstream deletes the vendored config in
`19997aac51` (#60823), three days after v0.32.0. The lesson is the 0.29 one in another form:
the breakage was a dependency's (transformers 5.15 -> 5.19) contract with code neither side
of the survey looked at.

**What the gate showed:** fast and TP tiers bit-identical on every dense entry, Gemma
bit-identical, and the MoE, the 27B and Muse moved at noise-floor size (MoE TP=2 against TP=1
on the same build stays inside its floor). Weights fell ~0.09 GiB per rank on Qwen3.5/3.8,
from upstream's smaller M-RoPE cache (`a98247ab4d`; parameters identical, buffers 0.126 ->
0.032 GiB). Throughput unchanged on all three perf entries (within 1%).

**Environment:** the build now imports `setuptools_rust` even precompiled; FlashInfer 0.7
refuses a leftover `flashinfer-cubin` 0.6.18; pillow >= 12.3 collides with the `vastai` CLI's
exact pin (the CLI still runs).

### The 0.32 bump: survey before rebasing (2026-10-23)

Read-only, against `v0.32.0` (`5df63a7203`, 2026-10-17). Upstream cuts each release from `main`;
`v0.29.0` and `v0.32.0` share a `main` point of 2026-08-31 (`f5c3cc240b`), so the gap is every
`main` commit after that, not the 426 a shallow submodule first reported.

**Our 17 commits.** Only `e37b903e8` (the per-rank FlashInfer autotune cache, upstream
`3403e0f176`) is in `v0.32.0`; drop it. Nothing else was fixed upstream in its own way:
`VocabParallelEmbedding` still gets no `quant_config` default, nothing declares fused-shard
handling, `ReplicatedLinear` still has no v2 loader, the Transformers backend still reads only
`logit_scale`, and nothing declares backend workspace or chunks the vision MLP. Expected
conflicts, by how much upstream rewrote under each:

- **heavy:** `881c7345b` (`gpu_model_runner.py` +-1176, `cudagraph_utils.py` 263, `workspace.py`
  126); `6ac849972`/`f8f66be1b` (`gpu_worker.py` 494, `flashinfer.py` 738, `backend.py` 288);
  `81566217e` (`kv_cache_utils.py` 754 -- the same file the 0.29 conflict was in);
  `2778e4a20` (`arg_utils.py` 503, plus upstream's own skip-layers fixes `0fc0cefb4e`,
  `4ff028d77e` in the parser our `boundary:N` extends); `2f3e2a7db` (`qwen3_vl.py` 438, `envs.py`).
- **light:** `fe1cdc942` (`vocab_parallel_embedding.py` 80, see the LM-head change below);
  `31b57b066`/`587400bd0`/`2261ea826` (`linear.py` 44, `parameter.py` 50); `93b36225a`
  (`causal.py` 15); `e272b1784`. TurboQuant's own backend moved 2 lines.

**The plugin's import surface** is 24 symbols; all still exist. The base classes it implements
gained only optional members: `FusedMoEMethodBase.apply` may now return `UnfinalizedMoEOutput`
(deferred finalize, opt-in), `QuantizationConfig.get_checkpoint_weight_mapper`,
`QuantizeMethodBase.dequantize_weight`. `base_loader.process_weights_after_loading`, which the
plugin wraps, keeps its signature.

**Plugin assumptions to check, since 0.29 showed those are what fail silently:**

- `4f72bd0152` gives `VocabParallelEmbedding`/`ParallelLMHead` linear-layer metadata
  (`input_size`, `output_size`, `output_partition_sizes`, `prefix`, `has_bias`) before
  `create_weights`, and passes those instead of the embedding's own sizes. The plugin
  dispatches by `isinstance`, so its routing is safe, but `cpu_offload.py:133` names a layer by
  `getattr(layer, "prefix", ...)`, which the head and embedding now have; and the quantized
  head's `create_weights` receives the same numbers through different names.
- `ef42b4385f` (reclaim cached GPU memory during weight loading) and `26a488ad93` (snapshot
  memory after weights) move the numbers our memory commits and `docs/memory-accounting.md`
  are calibrated against.
- Router numerics moved last bump; anything similar is caught only by the bench gate's logits.

**Upstream fixes we want, beyond the deadlock.** The hybrid (GDN/Mamba) prefix-cache and state
fixes are the main reason to move, since every Qwen3.5/3.6/3.8 model we serve runs on that path
with prefix caching in align mode, and several are wrong-output rather than crash bugs:
`79468c20ef` (GDN stateless first-chunk classification), `d8fa463e2b` (inconsistent hybrid
prefix-cache boundaries), `3d6853b32c` (state index on prefix-cache hits), `7e583e615c`
(prefill checkpoint reservation and prompt-end eviction in align mode), `874df9373d` (state for
padded prompt tails), `fadfe1c7d4` (retire states across null gaps), `10cc2f6ae2` (GDN
speculative decode widths). Also MoE workspace and scratch sizing (`bdea2777ea`, `e3a29aa9b3`),
FlashInfer all-reduce selection (`ce49174247`, `764413559a`), the Transformers backend's
attention sinks (`414057a3d3`), and MoE decode autotune before graph capture (`7fa2c63796`).

**Dependencies.** torch stays 2.13.0 (the patched `libc10_cuda.so` survives unless pip
reinstalls it: run `tools/torch-c10cuda-fix.sh --check`). transformers 5.15 -> `>=5.16.1,<5.20`
(qbench's reference engine and the exllamav3 tooling share it), FlashInfer 0.6.18 ->
0.7.0.post1 (every cached JIT kernel recompiles: set `MAX_JOBS`), cutlass-dsl 4.6.2 -> 4.8.0.

---

### What the 0.34 bump actually cost (2026-11-22)

`appliance/v0.34.0`: 13 commits on `v0.34.0` (2,002 upstream commits past `v0.32.0`), under the new patch policy
([vllm-patches.md](vllm-patches.md)): the vital fixes moved into the plugin as EXL3-scoped monkeypatches
(`stock_compat.py`), so a stock v0.34.0 serves EXL3 too (the fast tier matched the fork entry for entry); the fork
carries optimizations only. Retired: the Muse Glimmer vendored config (upstream deleted it). Reduced: TurboQuant
with sliding-window layers (upstream fixed the mispriced page; the stale-pad hunk is left). Not carried: the backend
workspace declarations (the extensible KV cache measures what they declared). New: the extensible KV cache's margin
floor scales with the device, and prompt logits chunk to a byte budget.

**What broke, and none of it was in the release notes:**

- The extensible KV cache, on by default, kept a flat 1 GiB margin plus a transient reserve the serving path never
  reached; with EXL3's double fp16->bf16 output copy and v0.34's prompt-logprob sizing step, a 16 GiB card lost a
  quarter of its KV (Qwen3.8-27B TurboQuant, 512-token chunks: 5.14 GiB on v0.32 -> 3.65; 4.56 after the fixes).
- MoE routers now give padding rows expert id -1 (`VLLM_MOE_SKIP_PADDING`): the grouped path's bincount raised,
  and padded decode rows read the expert tables out of bounds. The op maps them to expert 0 at weight 0.
- The expert cache's slots, placed before warmup, took memory the extensible KV cache then kept back (gemma-4-26B
  at 32K refused to start); slots now size against a predicted withholding until `late-slots`.
- Breakable CUDA graphs became Qwen3.5's default (#51012), which still fails for EXL3 with GDN layers; the
  FULL_DECODE_ONLY default now covers every EXL3 model with GDN layers that vLLM would capture breakable.
- Muse Glimmer through the Transformers backend lost its logit multiplier with the fork patch: 28 of 106 argmaxes
  flipped, greedy changed (bf16 rounding near the cap's saturation). Now a plugin monkeypatch.
- An in-place cast in chunks through a temporary churned the allocator on a full card into a startup OOM
  (native Muse); one fully overlapping copy_ replaced it.

**What the gate showed:** eager entries bit-identical; CUDA-graph entries moved at the drift floor (torch 2.14's
Inductor and v0.34's fusion passes); every Qwen3.5-family entry drifted (0.32 vs 0.34, mean KL 2-4e-3 on the 27B,
~8e-4 on bf16 Qwen3.5-4B), amplified past the KL threshold at one low-confidence position on the 27B and on
Qwen3.5-35B-A3B at TP=2, where discrete routing turns small differences into expert flips (layer 0 bit-identical
between versions, first divergence in layer 1's GDN mixer). Weight bytes fell on five entries from plugin changes
since their baselines (the embedding table in host memory, 11-16; the vision tower replicated per TP rank, 11-17),
the same on v0.32. Perf at parity; the MoE perf baseline predated the grouped MoE path (+920% prefill either way).

**Environment:** torch 2.13 -> 2.14 (the c10 fix still needed; exllamav3's extension rebuilt), transformers 5.19 ->
5.22, huggingface_hub 1.31 -> 2.4, FlashInfer 0.7.3, NCCL 2.29.7 -> 2.30.7. vLLM ships its kernels as
`_C_stable_libtorch` now, so the ROCm probe's "No module named 'vllm._C'" warning is noise. Bench fixtures moved
by `BENCH_FIXTURES` when /home filled; a build now prunes older generations.

### HY4 Flash on `main`: what the sm120 draft branch showed (2026-11-26)

`turboderp/Hy4-flash-exl3@sc_2.00bpw` served from `~/git/vllm-stock`: upstream `main` at `f1268288fd` plus atakann's
three `hy4-flash-sm120` commits, with that commit's precompiled wheel (the v0.34 wheel under this Python was a
mismatched pair: 87 compiled-source files and the op registrations moved). One 5060 Ti, `--cpu-offload-params experts
--cpu-offload-gb 24 --max-model-len auto --max-num-seqs 4 --language-model-only`. It starts and answers. Whatever HY4
Flash ships in (0.35 or later), recheck each item below against that release before carrying anything forward.

**Still in vLLM, and worth reporting: sparse MLA's profiling placeholder.** While profiling (`attn_metadata is None`),
`MLAAttention.forward_impl` allocates `chunked_prefill_workspace_size x num_heads x (qk_nope + v)` to stand in for
`kv_b_proj(kv_c_normed)` in dense MLA's `_compute_prefill_context`. It does this for sparse impls too. A sparse impl
reaches that decompression only on the `DENSE_MHA` route, where every prefill fits the top-k, unless masked MHA is
available. Here it never is: `_MASKED_MHA_THRESHOLDS` names only `FLASHINFER_MLA_SPARSE` and `FLASHMLA_SPARSE`, and
`_is_masked_mha_available` wants capability family 100 and an unquantized KV cache. So the context that can be
decompressed is bounded by `max_num_seqs x index_topk` (8192 here), against a 64K-row workspace. The allocator trace
of the profiling run (`EXL3_MEM_SNAPSHOT`, `tools/mem_peak_sites.py`) put 3.5 GiB of the 3.88 GiB transient peak in this one tensor. The formula gives 1.75 GiB at
65536 x 32 x 448 bf16; the 2x is not explained. Capping the rows there (a throwaway edit in vllm-stock,
`mla_attention.py`, marked THROWAWAY; [the diff](data/vllm-stock-sparse-mla-placeholder.diff)) made the placeholder 0.22 GiB, the peak 0.80 GiB, and the available KV memory
5.37 GiB instead of 2.29. Before that, `--max-model-len auto` found no room for one KV block. Recheck on the release:
whether the placeholder is still unconditional, and whether sm120 has gained masked-MHA thresholds (if it has, the
cap is wrong and the full workspace is real). Any sparse-MLA model (DeepSeek V3.2) on such a backend pays the same.

**Also in vLLM, on our 0.34 fork as well: the KV-sizing warmup reserves a prompt-logprobs chunk.** Whenever
`max_logprobs != 0` (default 20), `run_kv_cache_sizing_warmup` runs a step requesting prompt logprobs, and
`compute_prompt_logprobs_with_chunking` builds full-vocabulary logits `CHUNK_SIZE` = 1024 rows at a time (hard-coded
in `prompt_logprob.py`). That transient is kept out of the KV cache and the expert slots. The allocator trace named
it: 1,024 x 60,416 fp32 logits a rank, plus the TP gather. On HY4 Flash at TP=2 the keep went 3.38 -> 2.02 GiB a
rank with `--max-logprobs 0`, slots 121 -> 162 a layer (24% -> 32% of experts), decode 15.9 -> 19.9 tok/s. It is
the reservation working as designed: a request for prompt logprobs would otherwise OOM mid-serve. It scales with
the vocabulary, so it costs QFN more. Policy for now: recommend `--max-logprobs 0` unless logprobs are needed
(usage-notes.md). If that is not enough, a smaller `CHUNK_SIZE` (fork optimization, or an upstream knob) trades
prompt-logprob speed for the reservation; gating it on whether prompt logprobs are ever requested is the harder
upstream argument.

**`main`'s extensible-KV margin is our fork's before the rework.** `main` keeps `max(1 GiB, 0.75 x peak) +
max(peak, growth)` after warmup; the fork keeps `max(peak + max(floor, 0.5 x peak), 1.1 x growth + non-torch)`,
with the floor scaled to the device (2%, at least 256 MiB) (`781043181f`, `6b2557b45a`, `69d608635e`). They do not
apply to `main` as they stand. Ported by hand into vllm-stock as a throwaway ([the diff](data/vllm-stock-fork-keep.diff)),
the keep went 2.02 -> 1.27 GiB a rank on HY4 Flash at TP=2, as the formula predicts. These are the commits to offer
upstream, rebased; the 16 GiB measurements behind them are in memory-accounting.md.

**Where HY4 Flash's decode came from (TP=2, batch 1, 256 greedy tokens):**

| change | keep a rank | expert slots a layer | KV tokens | tok/s |
|---|---|---|---|---|
| TP=1, one card (for scale) | -- | 39 (8%) | 27K | 11.3 |
| TP=2 | 4.14 GiB | 104 (20%) | 107K | 14.2 |
| pooled MoE scratch, fp16 head through the gather | 3.38 | 121 (24%) | 105K | 15.9 |
| `--max-logprobs 0` | 2.02 | 162 (32%) | 105K | 19.9 |
| the fork's keep (throwaway) | 1.27 | 166 (32%) | 171K | 20.4 |
| `--max-model-len 32768` (and the reserve sized right, `d8aabfa`) | 1.27 | 232 (45%) | 33K | 27.4 |

exllamav3, two cards: 25.7 tok/s with 53% of experts in VRAM. Under `--max-model-len auto` the freed memory went to
KV, not slots. The plugin's auto policy gives KV one native-length request before slots, and HY4's native 1M can
never fit, so KV takes all vLLM offers. That is a policy question for 1M-native models: context or decode speed.

**RoPE caches at the native length.** vLLM's `get_rope` builds the cos/sin cache at model init for `max_position`
positions, `max_position x rotary_dim` (bf16), one per distinct RoPE configuration. Most models pass the config's
`max_position_embeddings`, so the cache is native-length whatever `--max-model-len` says. HY4 Flash passes
`model_config.max_model_len`, which under `--max-model-len auto` is still the native 1M at init, because auto-fit
settles the length only after warmup and capture. Ordinary contexts cost tens of MiB; a 1M native context with wide
rotary dims does not:

| model | RoPE caches | of its load | shrinks with an explicit `--max-model-len`? |
|---|---|---|---|
| Spark-X2.6-4B 4.00bpw (1M; full 64 + sliding 256 rotary dims) | 640 MiB | 2.63 GiB | no: config length |
| HY4 Flash, a TP=2 rank (1M) | 1 GiB | 5.59 GiB | yes: 32 MiB at 32K |
| LFM3-1.7B 2.0bpw (two RoPE configurations, 64 MiB each) | 128 MiB | 0.65 GiB | no: config length |

The caches are replicated, not sharded, under tensor parallelism: every rank holds the full set. That is all of
LFM3's TP=2 weight bytes coming to 1.20x its TP=1 figure in `bench/` (2026-12-09), where every EXL3 tensor shards
to exactly half; unchanged upstream through main of that date.

HY4 Flash under auto keeps 204 slots a layer where a fixed 32K keeps 232; that is this cache. Positions past
`max_model_len` never occur, so a plain-RoPE cache capped at an explicit `max_model_len` serves identical values. That
would be a fork optimization, with a prefix-equality test, and it must leave scaled variants (YaRN, dynamic NTK, some
mRoPE setups) alone, since they use `max_position` in their scaling. It cannot reach auto, whose length is settled
after capture; that needs vLLM to size the cache at the auto-fit length or lazily. Documented only, for now. The plugin
logs the caches' size, the positions they were built for, and the length in effect whenever they pass 64 MiB, so the
memory is visible when someone does want 1M.

**Handled in the plugin, each likely to move with the release:**
- **Engram tensor names.** exllamav3 stores the Engram block's per-stream and per-head tensors stacked
  (`branch_scales`, `key_proj`, `norm_key`, `norm_query`, `head_norm`); `stock_compat` splits them in the weight stream.
- **Routed-expert suffixes.** HY4's loader matches only unquantized and ModelOpt suffixes; `stock_compat` routes
  `.trellis/.suh/.svh/.mcg/.mul1` through the model's own mapping.
- **The trellis n-gram table.** `ngram_embedding.safetensors` is outside the index, so vLLM never reads it, and
  `FlashEmbedding` would need about 127 GB pinned. `hy4_engram` stages rows from disk under the hashing eager break
  and rewrites the buckets in place. Recheck that hashing is still an eager break and `gated_update` still tests only
  the buckets' sign.
- **The first `current_stream()` call.** It installs vLLM's compute stream on first use; HY4's first caller (the
  index group) was mid-forward and tripped the two-stream guard. `hy4_engram.attach` makes the call at model init.
- **`head_dtype` with a quantized head.** HY4 sets float32 and vLLM refuses any quantized head; `stock_compat` casts
  the EXL3 head's fp16 logits, which is what exllamav3 serves.
- **The KV layout API.** `get_kv_cache_spec` became `get_kv_cache_layer_configs` (`43c1db8c9f`), and
  `SlidingWindowSpec` is gone; `expert_cache` takes either.

**First request.** "What is the capital of France?", greedy, 64 tokens: coherent, the same think-then-answer shape
as exllamav3's. The greedy continuation diverges at generated token 17. Teacher-forced through vLLM, exllamav3's 59
tokens are vLLM's top-1 at every position, and position 17 is a near-tie (top-1 logprob -1.03). Prefill agrees with
exllamav3 and decode, through the fp8 MLA cache, tips the tie the other way.

**Left, in TODO `hy4-flash-serve`.** Memory is now under-used: the expert cache plans KV at its 0.34 GiB floor (27K
tokens), places 15 slots a layer (1 GiB), and the extensible keep leaves 4.08 GiB free. The 2.33 GiB of torch
reservation growth in that keep is the next thing to look at.

### The 0.34 bump: what running on `main` already showed (2026-11-10)

Not a survey: a throwaway venv at upstream `main` `960f5c1bb1` (torch 2.14.0, precompiled kernels, our
`be1219d32` and `00896553c` cherry-picked, exllamav3 built against 2.14, the c10 fix still needed: 2.14.0
keeps the device guard in the `else` branch only) used to serve the Qwen4Exp hybrid (TODO `engram-ple`).
What it ran into, for the bump to budget:

- **CUDA graphs fail with expert offload.** *(Narrowed 2026-11-17: piecewise capture only, and on our fork too; see
  "CUDA graphs under breakable capture" below: EXL3 with GDN layers, not offload.)* `torch._C._host_emptyCache()` in `torch.cuda.graph.__enter__`
  returns `cudaErrorInvalidValue` during vLLM's graph-memory profile, before capture begins, with
  `CUDA_LAUNCH_BLOCKING=1` too. Dense EXL3 with no EXL3 tensor offloaded captures fine; Qwen3.6-35B-A3B
  with experts offloaded fails the same way as Qwen4Exp, before the expert cache exists. So our expert
  offload leaves something in torch 2.14's pinned-host cache that it cannot free. Suspects: the
  driver-allocated host rows (`cuMemHostAlloc`, `cpu_offload._pinned`) behind `get_cuda_view_from_cpu_tensor`,
  then the small per-call pinned temporaries. Unbisected; a blocker, since the bump brings 2.14.
- **The extensible KV cache is on by default** (`cache_config.enable_extensible_kv_cache`, CUDA and ROCm):
  it reserves the KV address range and commits pages after warmup, sizing from memory actually free after
  graph capture, with `gpu_memory_utilization` defaulting to 1.0. It disagrees with the expert cache sizing
  slots from `determine_available_memory`: the cache left 0.36 GiB and the engine saw 0.26. Possibly
  upstream's own answer to `kv-budget-margin`; the expert cache will have to size against it.
- **KV planning moved** from `v1/core/kv_cache_utils.py` to `kv_cache_planning.py` (same names), and
  `_max_memory_usage_bytes_from_groups` now takes a builder (`kv_cache_config_builder`). The admission
  check is now the per-layer sum against what is left after the null block. The plugin's `_kv_needed`
  imports from either module and mirrors that check on `main`, but on the Qwen4Exp hybrid it still came
  out ~40 MiB short of the engine's figure; cause not found (fixed slots bypassed it).
- **The v2 model runner** (`vllm/v1/worker/gpu/model_runner.py`) is what `main` runs; `_patch_runners`
  already looks for it.
- **Qwen4Exp at TP=2 needs expert parallelism:** its experts and shared expert are 640 wide, which no TP=2
  split keeps on 128-channel Hadamard blocks; the plugin's guard refuses, correctly.
- EXL3 checkpoints store plain tensors as fp16; models that declare bf16 parameters (Qwen4Exp's
  hyper-connections, router gates) load them with a warning per tensor.

## SINQ

**`device_map="auto"` silently produces an unusable model.** A checkpoint saved by SINQ's
own transformers integration, reloaded with `device_map="auto"`, goes through
transformers' native `SinqConfig` quantizer and comes back as
`sinq.sinqlinear_hf.SINQLinear` modules with `ready=False`. Nothing complains at load;
the first forward raises `AssertionError: model was not quantized` from
`sinqlinear_hf.py:433`. With `device_map="cuda:0"` the same file loads through SINQ's own
patched path (`sinq.sinqlinear.SINQLinear`, `ready=True`) and generates correctly.

*Repro*: quantize any model with `SinqConfig(nbits=4, group_size=128)`,
`save_pretrained`, then `from_pretrained(..., device_map="auto")` and generate.
Established 2026-09-01 on `Qwen/Qwen3-0.6B-Base`, transformers 5.15.0, `sinq` 0.2.0.

*Why it is worth their time*: `device_map="auto"` is the single most common way people
load a model, it is what accelerate's own documentation leads with, and the failure
surfaces far from its cause — an assertion about quantization, thrown from a matmul,
against a model that loaded without a word. Either the HF-integration path should mark
the layers ready or it should refuse at load. Costs them nothing to accept: no format
change, no dependency, no agreement with anything of ours.

**2D-tiled checkpoints do not survive a save/load round trip.** `tiling_mode="2D"`
quantizes and generates correctly in process, but after `save_pretrained` the reload
raises `RuntimeError: The size of tensor a (64) must match the size of tensor b (1024) at
non-singleton dimension 2` at the first forward. Isolated both ways on
`Qwen/Qwen3-0.6B-Base`, 4 bits, group 64, 2026-09-01: in-process generation is coherent,
the round trip is not — so the defect is in serialization, not in 2D itself. Same shape
as their `device_map` bug: it fails at a matmul rather than at load.

*Also worth telling them, since it is the reason anyone would care*: counted with its
metadata, 2D costs **0.24 bpw** over 1D at group 64, and on Qwen3-0.6B at 3 bits it is
strictly dominated by 1D — worse KLD at more bits. If that generalizes, the option's
documentation should say what it costs.

**It installs a `sitecustomize.py`, which costs every Python process in the environment
3.3 seconds.** The `sinq` package writes `sitecustomize.py` into site-packages, and CPython
imports that at **every interpreter startup**. Measured 2026-09-01:

| | interpreter start | modules preloaded |
|---|---|---|
| as shipped | **3.31 s** | 106 |
| `SINQ_AUTO_PATCH=0` | **0.02 s** | 2 |

165x, paid by every `python3 -c`, every CLI tool, every git hook in the venv — to import
sinq, gemlite and the whole `gemlite.triton_kernels` tree before the user's script runs.
It also prints `Found gemlite installation, fast SINQ-ference for 4-bit models` to
**stdout** on the way, unconditionally, from `sinqlinear.py:19` and `sinqlinear_hf.py:24`,
which corrupts the output of any program whose stdout is parsed.

**And installing it destroys a pre-existing `sitecustomize.py`, silently.** Reproduced
2026-09-01 in a throwaway venv holding a local customization that sets an env var and
prints a banner:

1. `pip install --no-deps sinq` → **"Successfully installed sinq-0.2.0"**, no warning, no
   mention of the file it just overwrote. The local customization stops taking effect;
   its env var reads `None`.
2. In an environment where torch is not importable, the replacement *fails* — so a
   working customization is swapped for `[SINQ] autopatch failed: No module named 'torch'`
   on **every interpreter start**, permanently.
3. `pip uninstall sinq` → **the file is deleted outright**. The original is not restored,
   because pip has no idea it ever existed. The user is left with no `sitecustomize.py`
   at all and nothing in either command's output that would explain why.

That is unrecoverable data loss from a routine install/uninstall cycle, and it is silent
at every step.

*Why it is worth their time*: four separable defects, each with an easy fix, and none of
them require the maintainers to agree with anything of ours. `sitecustomize` is reserved
for the environment's owner — only one file can hold the name, so **whichever package
installs it last silently wins**. A `.pth` under a package-specific name registering a
lazy hook, or simply documenting the env var, does the same job with no collision and no
destruction. The eager import should be lazy regardless. And the banner belongs on a
logger at debug level, or on stderr at worst.

*Carried locally*: the venv's `sitecustomize.py` is neutered with the default inverted —
`SINQ_AUTO_PATCH=1` restores it — with the original kept beside it as
`sitecustomize.py.sinq-orig`. Only *loading a saved SINQ checkpoint* through
`from_pretrained` needs the patch; quantizing in process is unaffected, which is verified.

*Second, smaller, and separable*: SINQ's weights are attached as plain tensor attributes
rather than parameters or buffers, so `named_parameters()` and `named_buffers()` see
nothing on a quantized model. Any parameter-walking size or memory tool reports only the
norms and embedding, with no error. Registering `W_q` as a buffer would fix it for every
such tool at once. Worth raising as a question rather than a defect — there may be a
reason, and asking is the honest first move.

## llama-cpp-python

**The CUDA pre-built wheels require AVX-512 and do not say so, and the requirement bites
even when the CPU backend is never used.** Established 2026-09-01 on
`llama_cpp_python-0.3.35-py3-none-manylinux_2_35_x86_64.whl` from
`https://abetlen.github.io/llama-cpp-python/whl/cu132`.

Importing works; constructing a model kills the process with **SIGILL** (exit 132, core
dumped). `dmesg` names the library:

    traps: python3[3636098] trap invalid opcode ip:7f7482422956 sp:7ffebdb93240
           error:0 in libggml-cpu.so.0[1e956,7f7482417000+13e000]

Disassembling the shipped `libggml-cpu.so.0.20.0` at that offset:

    1e956:  62 f1 7d 48 6f 05 ...   vmovdqa32 0x1337e0(%rip),%zmm0

An EVEX-encoded `vmovdqa32` into `%zmm0` — AVX-512F — and the symbol it sits in is
**`ggml_cpu_init`**. So it executes during *backend initialization*, before any inference,
and **regardless of `n_gpu_layers`**: a CUDA wheel is unusable on a non-AVX-512 host even
when the GPU is doing all the work. There is no runtime feature dispatch guarding it.

*Host*: Intel Core Ultra 9 285 (Arrow Lake) — `avx`, `avx2`, `avx_vnni`, `f16c`, `fma`
present; `avx512f`, `avx512bw`, `avx512vnni`, `amx_tile`, `bf16` absent. Intel removed
AVX-512 from consumer P+E designs, so this excludes every Alder/Raptor/Arrow Lake desktop
— not an exotic configuration.

*Why it is worth their time*: the documented requirements for the pre-built wheels list
exactly three things — CUDA version, NVIDIA compute capability, and Python version — and
no CPU requirement at all. A user meeting all three published requirements gets a core
dump with no diagnostic beyond `dmesg`. The fixes are cheap and independent: state the CPU
baseline in the wheel documentation; and/or build the bundled CPU backend at a baseline
matching the manylinux tag, which does not imply AVX-512. The runtime dispatch that
llama.cpp already has for CPU kernels apparently does not cover `ggml_cpu_init` itself.

*Carried locally*: pinned back to 0.3.34, whose wheel is CPU-only but runs. GGUF arms in
`qbench` therefore run on CPU; see [qbench.md](qbench.md).

## llm-compressor

**`strategy: "channel"` is a trap for embeddings, and the docs offer it neutrally.**
The embedding-quantization example presents `"channel"` as a plain alternative to
`"group"`. Measured on three models, symmetric channel 4-bit costs **6.2x / 27.9x /
180.7x** the model's own noise floor (MiniCPM5-1B, gemma-4-12B-it, Qwen3.5-9B) — worse
in every case than the affine per-row scheme this project measured and rejected.

*Why it is a clean offer*: no format change, no adoption of anything of ours, no
argument about affine-vs-symmetric. One documented option that wants a warning or
removal. The arm that produced the numbers is verified bit-identical to
`compressed_tensors`' own encoder (`tools/ct_sym_check.py` in the qbench working dir),
so the measurement is of their scheme and not our transcription.

**The embedding kernel cannot do asymmetric, and does not say so.** This is the item
that matters most, and it is smaller than it looks.

vLLM's *linear* WNA16 scheme handles asymmetry properly: it takes `symmetric`, validates
it against `WNA16_ZP_SUPPORTED_TYPES_MAP`, raises a clear error for unsupported widths,
and passes `zero_points=not self.symmetric`. `CompressedTensorsEmbeddingWNA16Int` does
none of that. Its Triton kernel hardcodes a symmetric offset and reads no zero point:

```python
q = ((packed >> shift) & ((1 << NUM_BITS) - 1)) - (1 << (NUM_BITS - 1))
out = q.to(tl.float32) * scale.to(tl.float32)
```

and its `__init__` reads `num_bits`, `strategy` and `group_size` but never
`weight_quant.symmetric` — so it neither supports asymmetric nor refuses it, where the
linear path next door refuses cleanly.

*The ask, in two parts*: bring the embedding kernel to parity with the linear one
(register `weight_zero_point`, apply it), and in the interim **raise** rather than
silently mis-dequantize, exactly as `compressed_tensors_wNa16.py` already does.

*Why it is worth doing rather than just correct*: symmetric is what makes their current
embedding support mediocre. Measured on Qwen3.5-9B, symmetric group-32 costs 2.64x the
model's noise floor where an affine scheme at comparable bytes costs 0.17x — and their
own default, group-64, is 3.44x. Asymmetric group-64 with a packed zero point would be
**~4.31 bpw, cheaper than `blockq32`'s 4.53**, while landing in roughly the affine
league our per-block arms measured. The fix does not need blockq, or us, or any format
change: the storage exists, the compressor writes it, the linear path reads it.

*And this is the piece that makes composition work.* compressed-tensors is one
`quant_config` that dispatches per `config_groups`, and non-uniform recipes are a
documented, supported feature — mixed precisions, mixed strategies, even different
modifiers per module family (AWQ on `self_attn`, GPTQ on `mlp`), all running directly in
vLLM. So an embedding scheme expressed *there* composes with any weight quantization on
any supported architecture, which is precisely what a plugin-side format cannot do. See
[embeddings.md](embeddings.md), "blockq on non-EXL3 checkpoints".

*The bigger finding is deliberately not offered*: their **group** strategy costs ~16x at
matched bytes against `blockq32` on the model with enough dynamic range to resolve it.
That would need a zero-point their embedding kernel does not read, i.e. a format change,
and it is only worth raising if there is appetite. Evidence in
[embeddings.md](embeddings.md).

---

## exllamav3

*We track a fork (`yeasah/exllamav3`), so "upstream" here means turboderp's tree and the
bar is higher: changes we make for ourselves do not need offering, only ones that are
right for everyone.*

### What the dev merge cost (2026-11-25)

Upstream `dev` at `2d79ab55` (171 commits past the fork's 1.6.4 base, 28 past 1.6.7) merged into the fork's
`master` (`1d810e6c`), not a release: upstream kept committing to `dev` after 1.6.7 and cut no 1.6.8. Wanted
for HYV4-Flash (`3e9ead26`, `8b55acdc`), the LDLQ diagonal floor (`b3356e85`) and the disk-cache accounting
fix (`2d79ab55`). Conflicts in 7 files:
- **qbench**: our `ranges`/offset `run()` interface was kept over upstream's `lengths`, which it covers. Each of
  upstream's four `engines.py` commits was ported onto ours: `model_class` behind our `trust_remote_code` gate,
  per-device noise generators with our per-row seeding, `_text_parts`, MLX tensors, and the w4a4 report.
- **`sc_optimize.py`**: upstream's rate ladder is the same half-step rule as ours. Ours `--floor`/`--floor_fit` kept.
- **`quantize.py`**: upstream's `refit_scales` taken. It is its own fix for the large-vocab head OOM ours fixed.
- **`linear.py` and `convert_model.py`**: below.

**Two hazards to content-weighted expert calibration (calW), neither of them a conflict:**
- *In-place weighting.* Upstream's packed Hessian capture (`c60b33be`) drops the fp32 copy of the layer input
  that our `x.mul_(rw)` was scaling. Ported as written, it would scale the expert's forward input, and with it
  down's Hessian. The weighting now runs on its own copy.
- *The fast path.* Upstream's all-expert `capture_only` fast path in `block_sparse_mlp.py` merged without a
  conflict and applies no per-token weights. calW would have produced unweighted Hessians with no error. It now
  steps aside when weights are loaded, and asserts if it is reached with them.

`tests/conversion/test_capture_row_weights.py` covers both. Each test was seen to fail with its fix removed.

**Changed defaults:** `convert --scaled_hessian` is on by default upstream. `quant.py` pins it off
(`SCALED_HESSIAN`). A job started through the pin stores `False`, and one started without it stores `True`. The
LDLQ floor acts only under scaled Hessians, so adopting either is one measurement.

**Validation:**
- **Fork tests.** Of 6,999 self-contained tests, 9 failures. 6 also fail on the old `master`. 3 are upstream's
  own stale tests (stubs without `sparse_head`; they fail identically on a pure `upstream/dev`).
  `tests/kernels/tp/test_tp_context.py` segfaults about 65% of the time on both sides; this is not traced.
- **Plugin tests.** 467 passed.
- **bench.** Every entry exact except the MiniCPM5-1B blockq prompt-0 near-tie
  (`suite.MINICPM_BLOCKQ_P0_NEAR_TIE`), which flipped back to its 10-24 to 11-16 continuation. `perf-check` is
  within ±4%.
- **Engram gather.** The one Engram change is the gather's I/O (`ngram.cu`): an inline `RWF_NOWAIT` read for
  decode-sized gathers, with misses handed to the pool. Its cold-cache fallback had no coverage, and now has
  `test_ngram_gather_cold_inline`.

The control run first (2026-11-25, before the pin moved) showed three days of plugin and vLLM-fork work serving
identically. The only change was the allocator's `weight_gib` reading. Since then the bench sets each entry's
environment instead of inheriting the shell's (bench/README.md).

**HYV4-Flash** converts and runs in exllamav3. Serving it needs vLLM's model (#68296, after 0.34). A third-party
quant (OpensourceWTF) made with a patched converter stores its Engram tables as fp8 rows with fp32 row scales.
Upstream's loader would read them as E8M0 exponents, which leaves Engram's contribution at about zero with no
error. Use upstream's own `turboderp/Hy4-flash-exl3` (trellis tables).

### What the 1.6.4 merge cost (2026-10-23)

v1.6.4 (460 commits) merged into the fork's `master`, wanted for upstream's MoE target grouping in
`sc_measure` (`1d641116`, `6f336da2`). Conflicts: the GEMM kernel's barrier gate (ours stays,
upstream's ROCm path beside it), the cooperative launch (our grid diagnostic kept, now reporting
the per-device `smem_max`), `embedding.py` (blockq first), `sc_measure.py` (taken whole from
upstream, our four flags ported onto its streaming structure), and qbench's `engines.py`
(`token_embd` accounting stays ours, per the standing policy).

**Three defaults changed under us, pinned in `quant.py` rather than adopted** (TODO
`exl3-1.6.4-defaults`): `convert --out_scales` `always` -> `auto`; `sc_optimize -tie` adds
`q_proj` to the k/v tie; `sc_measure` groups dense bundles and a MoE layer's experts as single
targets. Ours groups experts per layer *and projection type* (`-g experts`), the coarsest our
loader forces: one K per projection across a layer's experts, gate = up.

**Two qbench regressions the merge brought, fixed in the merge commit:**

- *The streamed HF reference went eager.* Upstream defaulted it to eager attention because remote
  code's sdpa is not always causal (Ling 3.1). Eager materializes every head's L x L scores, which
  the streaming budget does not count (5.8 GiB on a 0.6B's swe rows, OOM), and the attention
  backend is not in the cache key, so fresh eager references would have mixed with cached sdpa
  ones. Ours: eager only when the config carries remote code (`auto_map`).
- *The streamed exl3 pass leaked every row's state.* Per-row params now persist across modules,
  and a decoder block leaves `params["residual"]` pointing at its residual stream. With upstream's
  new per-module `x.clone()` that doubles the states on the device, and our host offload freed
  nothing. Dropping the key after each module fixes it; rebuilding params per module gave the same
  scores on Qwen3, so nothing else rides across its modules. **Offer upstream**: their pass has
  the clone and the persistent params, so it pays the doubling too.

**What it cost in numbers** (Qwen3-0.6B unless noted):
- qbench reference and noise floor bit-identical; quants' KL within 2e-5 of the old fork on wild
  and swe.
- The merged converter's 4 bpw recipe rung: KL -2% (wild 0.0322 -> 0.0316, swe 0.0314 -> 0.0307),
  inside the 2-3% draw-to-draw spread, at identical size.
- `sc_measure`: dense keys identical; KL median 2e-4 relative, unbiased, from slightly different
  shaped-noise factors.
- Bench gate: drift at noise-floor size on nearly every entry, from the rewritten GEMM/dequant
  kernels (not the autotune fixture: its file and version are unchanged); MoE TP=2 weights
  10.6 -> 10.42 GiB. The key now mixes in `half_k`, so every record of the old autotune fixture
  went dead -- which exposed that `freeze-tune` had been seeding the old fixture over its own blob
  at each entry (every re-freeze kept only the last entry's shapes; fixed in `29e0683`). Re-frozen
  and re-blessed with no entry tuning live.

**`sc_measure.py` reports a KLD with a constant additive floor** of ~6.1e-5, measured on
phi-4-mini. Evidence it is a floor rather than curve shape: flat across sensitivity
quintiles spanning 51x, log-log correlation with sensitivity 0.088, and it reproduces at
5.3e-5 in an independent run with different rows, trace and noise levels. Cause is fp16
logits carrying independent rounding in reference and perturbed passes.

*Why it matters to them, not just to us*: subtracting it moves `sc_optimize`'s fitted
alpha from **1.791 to 1.996** — the exact square law theory predicts in the small-error
limit. Fix is to fit `kld = c + s·rfn²`; with alpha pinned at 2.0, two noise levels solve
for both and no extra passes are needed: `c = (4·kld_lo − kld_hi)/3`. Independent of
whether per-tensor allocation is worth doing, which measurement says it largely is not.
Detail in [qbench.md](qbench.md).

*Still live at v1.4.3, and more so.* This item was briefly retired on 2026-08-25 on the
false belief that the `sc_*` tools had been deleted — they had not; they live in the
repository **root**, not `util/`, and a search for `util/sc_*.py` found nothing and was
mistaken for absence. What v1.4.3 actually deprecates is `util/measure.py` and
`util/optimize.py`, whose new one-line docstrings point at `doc/optimize.md` — the
documentation for the **`sc_*` pipeline itself**. So the tools this report is about are
not going away; they are the replacement. `sc_optimize.py` still fits
`kld(t, K) = S_t · rfn_t(K)^alpha` per tensor, so both halves of the finding — the floor
and the alpha it biases — apply unchanged.

**Conversion sign vectors alias within a module, and parallel mode races the RNG**
(2026-09-23). `convert_model.py` seeds every tensor of module *idx* with `idx`, and
`quantize_exl3` calls `torch.manual_seed` per tensor, so any two same-length draws at the
same position get **identical** sign vectors. On Qwen3.8 that gives `gate.sv == down.su`
in all 64 layers, `z.sv == out_proj.su` in all 48 linear-attention layers, and
`out_proj.sv == down.sv` — producer/consumer pairs the incoherence argument treats as
independent. `quantize_exl3_batch` reproduces the reuse deliberately, to match the serial
path. In parallel mode (`-d 0,1`) worker threads share torch's global generator, so the
per-tensor seed and the `randn` draw are not atomic: sign vectors differ run to run
(33-35 of 418 on Ornith-9B) and published checkpoints show mixed draw indices.

*Why it matters to them*: reproducibility of parallel conversions, and a correlation the
method's own assumptions exclude. *What it does not claim*: any quality effect — on
Qwen3.8 4bpw, aliased and alias-free draws overlapped completely (n = 5 and 4). Fix for
both: seed each tensor from a stable hash of its key, drawn from a per-thread
`torch.Generator`; resume stays exact because the seed still does not depend on order.
Detail in [calibration.md](calibration.md).

**`fallback_quant` aborts on any tensor `quantize_exl3` has moved to the CPU**
(2026-09-29). `quantize_exl3` moves weights over 5e8 elements to the CPU before
quantizing, and `fallback_quant`'s body already supports a work buffer off the compute
device — but it takes the compute device from the weight and asserts it is `devices[0]`.
So the uncalibrated path cannot quantize a large-vocab head: found converting
Ornith-1.5-9B (248k x 4096) uncalibrated, where it aborts at `lm_head` after every layer
has finished. Upstream master has the same lines. *Why it matters to them*: the same
fallback serves a calibrated conversion whose head Hessian comes out empty or
non-finite, which would then crash rather than degrade. Fix (fork `53c651f`): compute on
`devices[0]` and keep the buffers where the weight is; CPU- and GPU-buffered results are
bit-identical on the same weight, and the old code fails that test.

---

**Presence and frequency penalties count the prompt** (2026-10-04). `SS_PresFreqP`
penalized every token of the job's whole sequence. vLLM and the OpenAI API count generated
tokens only, and model cards' recommended penalties assume that (Ornith-1.5-9B recommends
presence 1.5). Prompt-inclusive, a recommended penalty pushes the model away from the text it
was given, and its effect grows turn by turn in a conversation. *Why it matters to them*:
TabbyAPI users who follow a model card get a different sampler than the card describes.
Fix (fork `ee22b60`): `CustomSampler.forward(num_generated=...)`, passed by `Job`;
penalties count only the generated tail, and callers that do not pass it keep the old
behavior. Repetition penalty unchanged (whole sequence, as in vLLM).

---

### qbench: two defects found using it, 2026-09-10

Both surfaced while measuring whether v1.4.9 cost quality (it did not --
[qbench.md](qbench.md)). Neither is EXL3-specific and both are cheap to fix.

**The results cache is not keyed on the engine's version, so it replays across an
upgrade.** `model_key` in `eval/qbench.py` hashes engine, source, options, source stamp
and noise. Nothing identifies *which build of exllamav3* produced a result, so a score
computed under one version is served to a later run under another, silently and with no
warning. This produced a wrong answer here: a run intended to measure v1.4.9 reported
figures computed nine days earlier under the previous version, and the giveaway was not
in the output at all -- only `manifest.json`'s per-arm `seen` timestamp shows it.
`manifest.json` already records `engine`, so the fix is small; adding the engine version
to the entry and to the key would make the stale case a miss instead of a lie.

**The noise floor crashes on an `exllamav3` reference.** With
`engine: exllamav3` on the reference arm, the floor pass dies in the per-layer noise
injection:

```
RuntimeError: Expected a 'cpu' device type for generator but found 'cuda'
```

A torch generator is being created on CPU and used on a CUDA tensor (or the reverse),
which newer torch refuses. It looks like a path only ever exercised with a
`transformers` reference. Worked around with `noise_floor: false`, which is the right
setting for a quantized reference anyway -- the floor would measure that quant's
self-noise rather than fp16's -- so this only bites projects that use a non-transformers
reference, which is a small set but includes any comparison that cannot afford the bf16
weights.

## PyTorch

*Nothing to offer: the one defect found is fixed upstream. Recorded so the workaround it
forced gets removed on time.*

**`empty_cache()` with expandable segments unmaps another device's pages under running
kernels** ([#196258](https://github.com/pytorch/pytorch/issues/196258), fixed by
[`3fda599`](https://github.com/pytorch/pytorch/commit/3fda5993c2572eca77dd53033f057dc0290f287f),
not in a release as of 2026-10-02; we run 2.13). `ExpandableSegment::unmapHandles` calls
`cudaStreamSynchronize(nullptr)`, which resolves against the caller's current device, so
releasing a segment owned by another device does not wait for that device's queued work.
exllamav3 enables expandable segments by default, and `free_mem()` runs at the end of a
layer-split load while autosplit's reference forward is still executing on the last
device: those kernels wrote into unmapped pages, an intermittent Xid 31 on the second GPU
at the first generation step (2026-09-30 to 10-02, Ornith-1.5-9B bf16 on two 5060 Tis).

*Carried, two layers.* **The fix itself, locally:** `tools/torch-c10cuda-fix.sh` rebuilds
only `libc10_cuda.so` (the one library holding the caching allocator) from the wheel's own
commit with `3fda599`'s hunk, with the wheel's flags and CUDA 13.0 headers, refuses to
install unless every exported function matches the original, and keeps the original
beside it; `--check` says whether the installed one is patched. A torch reinstall silently
restores the stock library, so run `--check` after any venv change. Verified 2026-10-02:
the upstream regression test fails on the stock library and passes on the patched one;
the split-load memcheck reproducer is clean with the exllamav3 workaround below removed
(0 of 3); qbench KL vectors are bit-identical, bf16 reference included; a from-scratch
rebuild is byte-identical. This covers every caller, including the allocation-retry path.
**Defence in depth for everyone else:** `free_mem()` synchronizes every device before
`empty_cache()` (fork `3a310c6`), which protects exllamav3 users on stock torch. Verified on a deterministic reproducer (the split load under compute-sanitizer
memcheck, which slows kernels enough to always lose the race): 4 of 4 faults before, 0 of
3 after; and standalone, without exllamav3. On stock torch, PyTorch's own release-and-retry
on a failed allocation still goes through the same `unmapHandles`. *Remove both when:* the
minimum torch release contains `3fda599` (not 2.14.1).

*Worth offering turboderp:* upstream exllamav3 made expandable segments the default on
2026-09-06 and its `free_mem()` is unpatched, so every layer-split user on torch <= 2.14.1
is exposed. The `free_mem()` sync is the right-for-everyone part; the standalone repro
shows the mechanism without exllamav3.

*How it was found, for next time:* rates and correlations (idle time, page cache, card
order, GPC) misled for a day, twice through comparisons that were not interleaved.
Three instruments settled it: `torch.cuda.memory._record_memory_history()` dumped on
failure, which put the fault address in a freed and unmapped load-time temporary; memcheck
as a reproducer rather than a detector (it never flagged the access, since it treats the
reserved expandable-segment range as valid, but it made the race deterministic); and a
standalone repro once the mechanism was suspected.

---

## Priority, and the reasoning

Ordered by *value to the recipient per unit of our effort*, not by how much each one
annoys us:

1. **llm-compressor channel strategy.** Finished evidence, clean framing, actively
   harmful default, nothing to negotiate. The only item that is purely someone else's
   benefit, which makes it the easiest to send.
2. **TurboQuant `key=int`.** One line, high confidence, blocks a documented feature.
   Send with (2) and (3) as context, since a maintainer will immediately ask what is
   behind it.
3. **The softcap half-patch.** Working code, gated by a bench entry, small.
4. ~~**Encoder offload.**~~ **Closed 2026-09-12 — upstream fixed it in v0.29.0 before we
   filed.** It had been ranked here as the largest payoff for the widest audience. Its
   replacement in the queue, if anything, is the `--limit-mm-per-prompt` width/height
   naming defect that the same session turned up; unranked until someone decides a
   documentation report is worth sending.
5. **exllamav3 KLD floor.** Small and well-evidenced, but the fork relationship means it
   is the least urgent — we already have the fix where we need it.
6. **`embed-quant-config`.** Highest value to us, and deliberately last: it needs a
   design decision, a reproduction we have not built, and a fix judged against two
   other manifestations. Filing it early would waste the good will the others earn.

7. **exllamav3 conversion RNG.** A clean report with a small fix, but no measured quality
   effect, so it rides along with (5) rather than going on its own.

**Not yet fileable**: the turboquant `kv_cache_dtype` mystery (4), until the hypothesis
is verified or replaced.

## A standing check before anything is sent

- Does it reproduce on a clean checkout of the current release, with a command someone
  else can run?
- Is the fix defensible without reference to this project?
- Have we checked whether upstream already fixed it? *We have now paid this cost four
  times* — see `check-upstream-before-patching-vllm`. The turboquant walls were measured
  against a structure 0.28 had already replaced. **Fifth instance, 2026-09-12, and the
  first where checking first is what saved the work rather than what recovered it**: the
  encoder-offload report above was closed by reading the current tree before writing a
  word of it. Check at the point you decide to write, not at the point you decide to send
  — the evidence-gathering is most of the cost.
- If it is a report rather than a patch, is the thing we do not understand stated as
  such rather than smoothed over?


## Moved from TODO.md (2026-11-05)

*The working record of these items as they stood when TODO.md was cut back to open tasks, kept verbatim. Open work on them, if any, is in TODO.md or FUTURE.md under the same slug or the one named.*

### `upstream-queue` — Findings other projects should hear about

Eleven items across vLLM, llm-compressor and exllamav3: two patches ready to offer, one
blocked on a design decision that is not ours, seven reports, and one question we cannot
yet phrase honestly. They were scattered across TODO items, patch headers and subject
notes, which made the queue invisible *as* a queue -- what is ready, what is blocked,
what is worth doing first.

**The whole inventory, with evidence, framing and a priority order, is in
[docs/upstream.md](upstream.md).** This item exists so the work has a slug; it
deliberately does not duplicate the contents.

**What is next**, per that note's ordering: llm-compressor's `strategy: "channel"`
default (finished evidence, purely their benefit, nothing to negotiate), then
TurboQuant's `key=int` collision, then the halved softcap patch. The encoder-offload
report is **closed unsent** — upstream fixed it in 0.29.0, found by checking before
writing rather than before sending.

**One reproduction is missing and blocks the highest-value item.**
`vllm-embed-quant-config` cannot be filed until the speculative-decoding breakage it
introduces has a demonstration, and the two MTP entries in `bench/` do not provide one:
an MTP drafter shares the target's embedding, so the mismatch never arises. It wants an
*external* drafter against a quantized target -- `turboderp/Qwen3.6-27B-DFlash-exl3` is
the checkpoint, and it would make a good `full`-tier entry regardless.

*Update 2026-12-21:* the demonstration exists now. A catalog-wide
`untwisted spec-sweep` reproduced the breakage on seven unquantized drafters beside EXL3
targets, and the plugin fixes it (see [format-and-loading.md](format-and-loading.md),
"Resolved"). The fix splits cleanly into what upstream would need: the draft
`VllmConfig` carrying the drafter's own `quant_config`, and `map_draft_quant_config`
covering more than ModelOpt. The first one is independent of us. Any quantized target
with an unquantized drafter hands the drafter's bare-built modules the wrong config.

→ [docs/upstream.md](upstream.md)

---

### CUDA graphs under breakable capture: EXL3 with GDN layers (2026-11-17)

**Resolved 2026-11-22: it was ours.** The plugin's stream guard (`ops._one_stream`, which refuses exllamav3 kernels on
two streams in one forward) kept the last forward's `ForwardContext` in a module global. The next forward's first EXL3
GEMM replaced it, and the old context's last reference dropped as the guard returned -- freeing that forward's
attention metadata, GDN's pinned H2D temporaries with it. Those blocks were last used on the main stream before the
capture began, and torch's host allocator, on free, records an event on every stream a block was used on, skipping
that only for blocks allocated *during* capture (`CachingHostAllocator.h`, `free`). So the event was recorded into the
graph on the capturing stream, and the next capture's `_host_emptyCache()` failed querying it. EXL3 because only EXL3
reaches the guard; GDN because only its metadata holds pinned temporaries; and nothing was allocated or copied during
capture, which is why every probe below came back empty. The guard holds the context by weak reference now.

Found with an `LD_PRELOAD` shim on `cudaEventRecord`/`cudaMemcpyAsync`/`cudaHostAlloc` that prints native and Python
stacks for calls on a capturing stream: a tensor destructor recorded an event under capture; addr2line (the wheel
keeps `.symtab`) put it in `CachingHostAllocatorImpl::free` via `raw_local_deleter`; a scan one pointer deep from the
freeing frame named the block, which no live Python tensor held before capture.

Since: Qwen3.8-27B 2.50bpw, Qwen3.5-35B-A3B 2.00bpw, Qwen3.6-35B-A3B 4.00bpw with experts offloaded and Qwen3.8-Flash-Next
2.05bpw all capture breakable. Breakable is bit-identical to eager on Qwen3.5-35B-A3B (greedy tokens and logprobs, four
prompts x 64 tokens; it switches torch.compile off, so `FULL_DECODE_ONLY` -- compiled -- differs from both at the
drift floor) and decodes at parity (86.7 against 86.3 t/s at batch 1, 223 at 4). The plugin's `FULL_DECODE_ONLY`
default is gone.

The record below is how it looked before.

*First filed as "CUDA graphs and expert offload"; it is neither offload nor compile.* The failure recorded for `main`
above happens on our fork too, and its trigger is **breakable CUDA graphs** (`vllm/compilation/breakable_cudagraph.py`):
one capture of the whole forward that ends the capture at each attention, GDN, Mamba or sparse-indexer op, runs that op
eagerly, and resumes. vLLM turns it on per architecture and switches torch.compile off with it
(`DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES`): Qwen4Exp is on the list in our pin and on `main`, and `main` has since
added the Qwen3.5/3.6 family on NVIDIA. That is why Qwen3.6 failed on `main` and passed on our fork, and why the bump
will bring this to every Qwen3.5/3.6 EXL3 checkpoint under default graphs.

The breakable (piecewise) sizes capture; the first full-graph capture after them then fails in `torch.cuda.graph.__enter__`:
`_host_emptyCache()` -> `process_events_for_stream` -> `cudaEventQuery` -> `cudaErrorInvalidValue` (C++ stack with
`TORCH_SHOW_CPP_STACKTRACES=1`; the same with `CUDA_LAUNCH_BLOCKING=1`). A pinned-host block carries an event recorded
during a breakable capture. Which models (fork, V2 runner, `VLLM_USE_BREAKABLE_CUDAGRAPH=1`):

| model | EXL3 | GDN | MoE | offload | breakable |
|---|---|---|---|---|---|
| Qwen3-0.6B 4.00bpw | yes | no | no | none, or dense UVA | pass |
| Qwen3.5-4B bf16 | no | yes | no | none | pass |
| Qwen3.8-27B 2.50bpw | yes | yes | no | none | **fail** |
| Qwen3.5-35B-A3B 2.00bpw | yes | yes | yes | none | **fail** |
| Qwen3.6-35B-A3B 4.00bpw | yes | yes | yes | experts | **fail** (passes with breakable off) |
| Qwen4Exp 2.05bpw (turboderp) | yes | yes | yes | experts | **fail** |

So EXL3 and GDN layers together, under breakable capture; not MoE, offload, the expert cache, staging (all off: still
fails), compile, the V2 runner, or torch 2.14. Ruled out as the recording site: host-to-device copies through Python
`copy_`/`.to()`/`.cuda()` during capture (none); new pinned allocations inside any captured segment or eager break (none,
by `torch.cuda.host_memory_stats()` around each); the grouped MoE path; host copies in our linear path (none); vLLM's GDN
layer (no host copies or quantization-dependent branches). Not yet looked at: copies made in C++ (exllamav3's extension,
or torch internals) during a segment, and reuse of an existing pinned block, which records an event without allocating.

**Parked, with a workaround.** The plugin defaults an EXL3 Qwen4Exp checkpoint to `FULL_DECODE_ONLY`
(`plugin._patch_qwen4exp_graph_default`), which captures and replays correctly (decode 22 t/s against 8.2 eager,
identical text). The next step when it is picked up -- and it must be before the bump -- is an `LD_PRELOAD` shim on
`cudaEventRecord` (perhaps `cudaMemcpyAsync`) printing a Python stack when the stream is capturing, which sees what the
Python hooks cannot. Reproduction in 40 s: Qwen3.8-27B 2.50bpw, `VLLM_USE_BREAKABLE_CUDAGRAPH=1
VLLM_USE_V2_MODEL_RUNNER=1`, one short generation.
