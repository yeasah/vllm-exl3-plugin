# KV cache formats: what each costs, and why

*fp8, TurboQuant `turboquant_4bit_nc` (tq4) and NVFP4 compared on the same instruments, so the
appliance can choose a KV format from evidence rather than from capacity alone. Measured on
Qwen3-4B (bf16 and a 3.00bpw EXL3 conversion), vLLM 0.35 fork, 2x RTX 5060 Ti (SM120),
2026-12-16/17. TurboQuant's page geometry and boundary-layer history live in
[turboquant-kv.md](turboquant-kv.md); KVarN, measured and shelved, in [kvarn.md](kvarn.md).
Open work: `kv-nvfp4` and `tq-decode-slowdown` in [TODO.md](../TODO.md).*

## The short version

| | capacity vs bf16 | quality cost (this model) | decode at depth | runs on |
|---|---|---|---|---|
| fp8 (scale 1.0) | 2x | none detected | fast | most backends |
| tq4, boundary layers native | ~3.8x | 0 to -1 on retrieval, -0.4 to -3 on GSM8K | **slows with context** (see below) | TurboQuant backend; no sliding window without our fix, no FA3 |
| NVFP4 (scale 1.0) | ~3.6x | **-2.6 to -6.4 on retrieval**, -2 to -6 on GSM8K | fast | FlashInfer only; SM80/90/120 via its FA2 kernels, SM100 via TRT-LLM-gen |

That is a genuine fast-less-accurate / slow-more-accurate pair, and roughly half of NVFP4's gap
is not the format (below). One model, two tasks: read the signs and rough sizes, not the
decimals, and do not assume a model with different K/V statistics behaves the same.

## Instruments

- **Many-shot GSM8K** ([tools/gsm8k_kv.py](../tools/gsm8k_kv.py)): 500 items at 5/42/175 shots
  (~0.7K/8K/33K tokens), greedy, paired McNemar against `auto` on the same items.
- **16 same-key needles** ([tools/niah_kv.py](../tools/niah_kv.py)): 100 trials x 16 values at
  8K and 32K, 1600 paired outcomes. The stronger instrument of the two.
- **Free-generation emulation** ([tools/kvfmt/needle_gen.py](../tools/kvfmt/needle_gen.py)): the
  needle probe in transformers with each format applied to K (post-RoPE) and V in software,
  pairing item-for-item with the vLLM runs. Validated: bf16 agrees with vLLM `auto` on 1598/1600
  values, and the emulated formats reproduce vLLM's ordering and sizes. About 20 s per trial
  per arm, so an hour for a full arm -- the cheapest instrument found that ranks formats
  correctly. Its value is testing format variants with no kernel work.

**Two instruments that do not rank formats** (recorded so nobody rebuilds them): mean
attention-output error per layer, and teacher-forced needle NLL with K/V quantized in every
layer ([tools/kvfmt/nvfp4_attn.py](../tools/kvfmt/nvfp4_attn.py),
[tools/kvfmt/needle_tf.py](../tools/kvfmt/needle_tf.py)). Both put tq4 and NVFP4 within ~10% of
each other where generation separates them 4:1. Generation compounds a slip -- a skipped or
repeated needle derails the rest of the list -- and teacher forcing removes exactly that.

**Archived results do not pair with a new stack.** vLLM 0.28 -> 0.35 on a different card flipped
24/500 `auto` items. Every arm here was rerun. **And 500-item cells mislead at p~0.05**: a
first-500 subset showed tq4's bf16 cost doubling from 0.28 to 0.35 (-3.4 -> -6.8); the full
1319 put it at -2.8 -> -3.2, tq4 against tq4 80/73, p=0.63, with stock 0.28, stock 0.35 and the
fork all agreeing (archive on the 5070 Ti: -2.3). No regression; a gate for this kind of drift
needs the full set (`bench-gaps` in TODO).

## Quality: the grid

Change against `auto` on the same items; lost/gained items; bold p<0.05. tq4 runs with its
stock boundary protection (layers 0,1,34,35 native); NVFP4 and fp8 with none.

| weights | cell | auto | fp8 | tq4 | NVFP4 | NVFP4 + protection |
|---|---|---|---|---|---|---|
| bf16 | GSM8K 0.7K | 88.8% | -2.0 | **-5.6** | **-5.6** | **-4.0** |
| | GSM8K 8K | 89.6% | -1.2 | **-2.6** | **-3.8** | **-3.8** |
| | GSM8K 33K | 87.2% | -2.0 | -0.4 | -3.0 | -2.8 |
| | needle 8K | 97.5% | **-0.8** | -0.8 | **-2.6** (58/17) | **-2.9** |
| | needle 32K | 87.4% | **+2.2** | +0.1 | **-6.1** (196/99) | **-4.7** |
| 3bpw | GSM8K 0.7K | 75.0% | -0.2 | -1.6 | -2.2 | -0.6 |
| | GSM8K 8K | 80.0% | -1.0 | -2.4 | **-5.4** | -2.6 |
| | GSM8K 33K | 76.2% | -3.2 | -3.0 | **-6.2** | -3.2 |
| | needle 8K | 97.4% | -0.4 | -0.6 | **-6.4** (127/24) | **-3.2** |
| | needle 32K | 87.2% | +0.3 | **-1.9** | **-5.9** (194/100) | **-3.9** |

- **fp8 at scale 1.0 is free** here.
- **tq4 holds retrieval**; its GSM8K cost is real at short context on bf16 (full 1319: -2.8 to
  -3.2, p~0.001) and small elsewhere.
- **NVFP4 costs 2.6-6.4 on retrieval**, worst exactly where tq4 is free.
- **Protection helps NVFP4 only under weight quantization.** On bf16 protected vs unprotected
  is a coin flip in every cell (largest 139/161, p=0.2); on 3bpw it roughly halves the cost and
  is significant on needle 8K (58/109, p=1e-4). Which layers, and why, is the next section.

## NVFP4 layer protection: a single layer buys half, and it does not compose (parked)

Needle 8K on 3bpw weights, NVFP4, each arm a different native-layer set (1600 values; change
against `auto`, and lost/gained against unprotected NVFP4):

| native | cost | vs unprotected |
|---|---|---|
| none | -6.4 | |
| {35} | -6.6 | 82/79, p=0.9 |
| {34} / {0} | -5.4 / -5.3 | p=0.2 each |
| {34,35} | -4.6 | 46/75, p=0.01 |
| {0-3, 32-35} | -4.8 | 92/118, p=0.08 |
| {1} | -3.6 | 70/115, p=1e-3 |
| {6} | -3.4 | 56/105, p=1e-4 |
| {1,6} | -3.9 | 68/108, p=3e-3 |
| {0,1,34,35} | -3.2 | 58/109, p=1e-4 |
| {0,1} | -2.9 | 61/118, p=2e-5 |

**Protecting any one sensitive layer recovers about half the cost, and more do not add.** {1},
{6}, {0,1}, {1,6} and {0,1,34,35} are indistinguishable from each other ({1,6} against {1}:
79/74). That is not what per-layer damage summing to a total would produce, and nothing here
explains it yet. Until it is understood, "protect one layer" is a finding, not a recipe.

**The sensitive layers are not visible in the K/V.** Captured from vLLM as served
([tools/kvfmt/layer_stats.py](../tools/kvfmt/layer_stats.py)), 3bpw and bf16 K/V are nearly
identical layer by layer -- range, outlier dominance, NVFP4 error, attention-output error
(layer 1: 0.199 in both) -- and neither layer 1 nor layer 6 stands out. Weight quantization
changes how the model responds to the same KV error, not the error. Sensitivity has to be
measured by perturbing, per checkpoint; the same is likely true of tq4's layer 0, which rests
on few models.

**A fast per-layer scan, promising but unvalidated**
([tools/kvfmt/layer_scan.py](../tools/kvfmt/layer_scan.py)): one in-process engine, one layer's
K/V fake-quantized at a time, answer-token NLL change on teacher-forced needle trials (~15 min
per checkpoint; an unquantized rerun is bit-identical, so its floor is zero). On 3bpw it ranked
layer 1 first and 6 second -- 6 was in no tested set and was then confirmed in generation -- and
1 > 0 > 34 > 35 as the sweep found. On bf16 its top pick, layer 24, did not help ({24}: -3.9
against -2.6, 49/28, p=0.02 -- protection cannot make a cache worse, so that is the instrument's
chaos, the second time a larger set scored worse). Greedy generation flips ~150 of 1600 items on
any change, so ~1.5 points is its practical resolution, and that, not the scan, now limits
validation: 300 trials an arm would halve it.

This is the kind of per-checkpoint fact the quant pipeline could measure and publish beside KV
scales -- once composition is understood.

## Why NVFP4 costs what it does

**Not the scales.** vLLM's write stores each 16-value block's scale as `(max/6)/k_scale` in E4M3
with `k_scale` defaulting to 1.0 ([attention.py:177](../deps/vllm/vllm/model_executor/layers/attention/attention.py#L177));
`calculate_kv_scales` no longer exists. Emulating that on real K/V
([tools/kvfmt/nvfp4_scale.py](../tools/kvfmt/nvfp4_scale.py)), a calibrated global scale moves
mean relative error by under 1% (K 8.25e-3 both ways, V 8.83e-3 -> 8.81e-3), even on layer 0's
V where 76% of block scales sit in E4M3's subnormal range. The error is E2M1's own floor,
~0.85% on every layer. Calibration would matter for range, not precision: at 1.0 a block max
above ~2688 saturates (Qwen3-4B's largest K is 282), and fp8 at 1.0 saturates at 448 -- a model
with larger K outliers hits fp8 first. The FlashInfer warning about scaling factors is printed
for every quantized dtype and says nothing specific.

**Not outliers that rotation would fix.** A Hadamard rotation before NVFP4 is neutral on mean
attention-output error (0.191 -> 0.196) and catastrophic on layer 0 (0.21 -> 0.65): that layer's
K carries one huge outlier (282 against a median block max of 5.9), and rotating spreads it
into every block's scale. TurboQuant rotates and shows the same layer-0 blowup (0.50) -- which
is very likely why its boundary protection is "layer 0, entirely"
([turboquant-kv.md](turboquant-kv.md)).

**Not vLLM's kernels.** The software emulation loses as much as vLLM's real path.

**Half of it is the prefill path.** NVFP4's prefill reads K/V back from the quantized paged cache
(FlashInfer writes before attending), so every prompt token, needles included, is processed
against quantized K/V. TurboQuant's first prefill chunk attends over fresh bf16. Separating the
two in emulation (needle 8K, bf16 weights, 1600 values, change against emulated bf16):

| | prefill attends over | decode attends over | cost |
|---|---|---|---|
| tq4, as served | bf16 | tq4 | 0.0 (19/19) |
| tq4 | tq4 | tq4 | -0.7 (32/20, p=0.13) |
| NVFP4 | bf16 | NVFP4 | **-1.8** (53/24, p=1e-3) |
| NVFP4, as served | NVFP4 | NVFP4 | **-3.6** (75/18, p=2e-9) |
| fp8, as served | fp8 | fp8 | +0.2 (14/17) |

Moving NVFP4's prefill to fresh K/V halves its cost (p=0.013 between the two); the rest is the
format. This is the one lever found that narrows the gap without slowing decode or costing
memory. It is a FlashInfer-backend change (the only backend with NVFP4 KV), on both its
FA2 and TRT-LLM-gen paths: a chunk with no cached prefix attends over fresh K/V, and a
continuation merges the quantized prefix with the fresh chunk by LSE -- TurboQuant's own
decomposition. (vLLM's tq4 needle figure, -0.8 rather than 0.0, is its second prefill chunk at
this context reading the quantized cache.)

**4over6 is SM100-only.** `nvfp4_4over6` (per-block choice of max/6 or max/4) is accepted by the
config and listed by FlashInfer, but `supports_kv_cache_dtype` admits it only on SM100's
TRT-LLM path ([flashinfer.py:788](../deps/vllm/vllm/v1/attention/backends/flashinfer.py#L788)); on
SM80/90/120 the slot-mapping writer has no scale search, and the selector reports no backend.
Its gain in emulation is ~8% of attention-output error -- not enough on its own to justify
adding the search.

## Speed: tq4 at depth

Ornith-1.5-9B 4.00bpw (8 full-attention layers, 16 query / 4 KV heads, head_dim 256), one RTX 5060
Ti, CUDA graphs on, decode tok/s after a cached prefix ([tools/kvfmt/decode_depth.py](../tools/kvfmt/decode_depth.py)):

| | 4K | 16K | 32K | 64K | 128K |
|---|---|---|---|---|---|
| bf16 (`auto`) | 70.8 | 64.8 | 57.9 | 50.2 | 40.0 |
| fp8 | 66.4 | 69.3 | 65.6 | 59.0 | 48.3 |
| NVFP4 | 70.4 | 62.9 | 67.5 | 62.5 | 53.3 |
| tq4 | 57.1 | 50.3 | 43.4 | 34.1 | **23.9** |
| tq4 + vllm#69273 + #68834 | 58.4 | 55.1 | 51.4 | 45.2 | **36.6** |

**Our slabbing is not involved**: it is prefill-only. Decode is upstream's split-K Triton kernel,
which launches one program per *query* head and re-reads each KV head once per GQA member.
vllm#68834 (stacked on #69273, both open and unreviewed; #48235, GQA-4 only, closed that way)
runs one program per KV head: **1.53x at 128K**, and tq4 goes from 49% of fp8 at 128K to 76%,
flat from 16K on. It passes the TurboQuant tests on SM120 (159) and costs nothing measurable on
the needle probe (8K, against tq4 without it: bf16 16/25, p=0.21; 3bpw 36/26, p=0.25).

**What is left is two separate costs.** A fixed ~2 ms/token present at 4K (17.1 vs 15.1 ms
against fp8; ~250 us per attention layer per step: the store, launches, the split reduction --
not the cache read). And a slope still ~1.8x fp8's (+10.2 ms per 124K tokens against +5.6),
about bf16's, though tq4 reads half fp8's bytes: the grouped kernel is still compute-bound, so a
bandwidth-bound one would have roughly 3x more to give on the slope. That is kernel work, not
a cherry-pick. For the appliance: with the cherry-pick, price tq4 decode at ~0.8x fp8 at any
depth.

## Three bugs found on the way

- **tq4 OOMed at 32K** in our slabbed continuation prefill: its fp32 merge partials (128 MiB
  each at 8192 batched tokens) were never reserved, so they hit the hard utilization cap. Now
  merged in place into workspace buffers priced at `max_num_batched_tokens`
  (`deps/vllm`, `turboquant_attn.py`). The merge is bit-identical to the old form, and with the
  KV block count pinned to the pre-fix 1650 an 8K run reproduces item-for-item; unpinned, the
  larger reservation costs 61 blocks. **It exposed a third:** a 16K tq4 prefill on Ornith-1.5-9B
  then OOMed in the trellis embedding's unpack. The hard-capped budget kept only the bare measured
  transient, so torch's cap sat right above allocation; the old per-call buffers had inflated the
  reservation growth by 0.14 GiB, and that accidental slack had been covering 83 MiB of fragments
  plus 32 MiB a GDN layer leaves behind at CUDA graph capture. The capped budget now keeps the
  same margin as the device bound (`deps/vllm` 96e2610d3d): 470 KV blocks became 428 there, and
  the prefill runs. What that margin costs in general is open (`kv-budget-margin`).
- **Orphaned engines** in the KV harnesses: `os._exit` skipped teardown, and on 0.35 the
  EngineCore outlived its parent holding the GPU. They now kill their children first.

## For the appliance

- fp8 is the safe default wherever 2x capacity is enough.
- tq4 is the accurate 4-bit option; its decode is ~0.8x fp8 at any depth with the grouped kernel
  (vllm#68834), and falls to ~0.5x by 128K without it.
- NVFP4 is the fast 4-bit option at a retrieval cost of several points on this model. Under
  weight quantization one native layer roughly halves that, but which layer varies and why it
  does not compose is open, so do not ship a protection set yet. Scale calibration does not change that
  on Qwen3-4B, but scales from the pipeline (or calibration traces beside the eval traces) are
  still worth having for models whose K/V range is wider.

## Reproducing

Data: [docs/data/kv-formats/](data/kv-formats/) (`mx_*`/`n3_*` the grid, `*_prot` and `ps_*` NVFP4
with protection, `layer_*` the K/V statistics and the per-layer scan, `stock*`/`full*` the cross-version check, `gen_needle_8k_*` the emulation).

    export UTIL=0.90
    SHOTS=42 MML=9216 tools/gsm8k_kv.py run Qwen/Qwen3-4B nvfp4 on 500 out.json fewshot
    NEEDLES=16 SAME_KEY=1 tools/niah_kv.py run Qwen/Qwen3-4B nvfp4 on 100 out.json 8192
    SKIP_SLIDING=0,1,34,35 ...        # NVFP4 with boundary layers native
    cd tools/kvfmt && python needle_gen.py out.json 100 8192 bf16 nvfp4_all nvfp4_dec
