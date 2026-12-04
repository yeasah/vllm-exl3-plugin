# LoRA adapters on EXL3 models

Serving existing PEFT LoRA adapters against EXL3 quants through vLLM's `--enable-lora` / `--lora-modules`
(FUTURE `vllm-lora`, first half). Established 2026-11-27 on Ornith-1.5-9B (Qwen3.5 architecture: full attention,
GatedDeltaNet `linear_attn`, dense MLP) with `nchapman/Ornith-1.5-9B-Swift-1.5-LoRA` (r=64, alpha=64, all 200 dense
language-model projections, no embedding or head deltas), on the 2x RTX 5060 Ti host, vLLM 0.34.1.dev12
(`deps/vllm` `69d608635e`).

## Status

Works on dense EXL3 models: eager, CUDA graphs, TP=2, base and adapter requests from one engine. Works on EXL3 MoE
models everywhere but the routed experts (since 2026-12-03, "MoE models" below); an adapter with routed-expert weights
is refused. `vllm serve` exercised on the MoE side: `--lora-modules` at startup and `/v1/load_lora_adapter` at runtime.
Not yet exercised: several adapters in one batch, adapters with embedding or `lm_head` deltas, EXL3 at TP>2.

## Why it nearly worked unmodified

vLLM's LoRA wrappers (`ColumnParallelLinearWithLoRA` and kin) compute the base output through the base layer's
`quant_method.apply` and add the low-rank delta to it, so any quant method whose `apply` is a plain
`x -> y` composes with LoRA -- `EXL3LinearMethod.apply` is. What failed was setup, in three places, all reading a
weight by name:

- `_get_lora_device` (`vllm/lora/layers/utils.py`) recognises a layer by `weight`, `qweight`, `weight_packed`, ... and
  raises `Unsupported base layer` on EXL3's `exl3_trellis_<n>`.
- `VocabParallelEmbeddingWithLoRA.create_lora_weights` reads `base_layer.weight.device`. The wrapper is built for
  `embed_tokens` whatever the adapter targets, so every model hits it.
- `from_layer_logits_processor` reads `lm_head.weight.dtype` and `.device`.

`stock_compat._lora_on_exl3` covers all three, scoped to layers whose quant method is the plugin's: the device comes
from the layer's own tensors (first one off the CPU, so host-offloaded layers resolve to the GPU), and the embedding
and head carry an empty stand-in `weight` only for the duration of the call that reads it, so the plugin's own
"is this layer dense?" checks never see one. The head's dtype is the adapter dtype: `LogitsProcessorWithLoRA` stores
it and reads it nowhere. Upstream main (2026-11-23) still has all three lookups.

**MoE: routed experts are left out, and adapters that need them are refused.** vLLM's `FusedMoEWithLoRA` needs the
experts' quant method to expose a modular kernel that supports LoRA; `EXL3MoEMethod` has its own `apply` over
`exl3_mgemm`. Until 2026-12-03 the device patch refused there, and since vLLM wraps every MoE layer whatever an adapter
targets, that refused LoRA on every EXL3 MoE model. Now `stock_compat._lora_moe_on_exl3` makes both MoE LoRA classes
decline EXL3 experts and refuses, at `add_adapter`, any adapter with tensors under them. "MoE models" below has the
measurements and the reasons.

## Measurements

**The adapter's logprob shift, against bf16.** Teacher-forced on six bf16+adapter sequences (2,063 scored tokens),
per-token `lora - base`, correlated with the same shift on bf16 at TP=2 (`tests/data/lora-ornith-swift-bf16.json`):

| arm | r | slope | base distance to bf16 (mean \|dlogprob\|) |
|---|---|---|---|
| 6.00bpw | 0.949 | 0.94 | 0.015 |
| 4.00bpw, eager / graphs / TP=2 | 0.90-0.91 | 0.82-0.87 | 0.041 |
| 3.00bpw-H5 | 0.826 | 0.85 | 0.096 |

The adapter's whole effect is ~0.020 per token, half 4.00bpw's distance from bf16: for a fine-tune this small, the
quantization moves the model more than the adapter does. That argues for adapters trained against the EXL3 base
(the FUTURE item's second half), which could also recover some quantization loss.

**Per module.** Every one of the 128 wrappers covering the adapter's 200 modules adds the delta the file defines to
0.0023 relative error (bf16 level), it reaches the output to within 0.0022 of the rounding floor, and the untargeted
wrappers (`in_proj_ba`, `embed_tokens`) add exactly zero.

## MoE models

Established 2026-12-03 on gemma-4-26B-A4B (2.54bpw, TP=1) and Ornith-1.5-35B-A3B (4.00bpw, TP=2).

**Most published MoE adapters never reach the routed experts.** A sample of the Hub's most downloaded adapters per MoE
base: Qwen3.6-35B-A3B's top three (`SurdAI/SPX-CD-Flash`, `nchapman/Qwen3.6-35B-A3B-Heretic-LoRA`,
`Oysiyl/qwen3.6-35b-a3b-unslop-good-lora-v1`) carry attention, `linear_attn` and shared-expert weights only;
`nchapman/Qwen3.8-Flash-Next-Swift-1.5-LoRA` likewise; gemma-4-26B-A4B's `Carchofa/...-Humanlike-Chat` attention and
the dense MLP beside the experts; `bipul22/Gemma-4-26B-A4B-Decision-LoRA`'s three adapters attention only. Transformers 5
stores Qwen3.5-family routed experts as fused 3D parameters, which plain `target_modules` cannot reach. Routed-expert
adapters exist in both on-disk forms -- per-expert 2D (`Indelwin/Qwen3-30B-A3B-ToolAgent-GRPO`) and PEFT's fused 3D
`target_parameters` (`guychuk/grains-*` for Ornith-1.5-35B-A3B) -- but none in the appliance catalog of 2026-12-03.

**Declining is not enough by itself: vLLM would drop the expert weights silently.** A module that matches the LoRA
target set but no LoRA class will wrap is logged ("could not be wrapped by any LoRA layer implementation. It will be
ignored") and skipped, and the adapter load check compares an adapter's expert tensors against the supported module
*names*, not what was wrapped. So `grains` would have loaded and served without its 80 expert deltas. The refusal walks
the live model's module names (aliases included), so it does not depend on a naming pattern. Warmup's dummy adapter is
built only for wrapped modules and never trips it. Declining also spares the stacked expert buffers, ~5 GB per adapter
slot on Ornith-1.5-35B-A3B at rank 64. The per-layer "will be ignored" warnings remain at startup, one per MoE layer:
accurate, and with the refusal behind them, harmless.

**Measured.** gemma-4-26B-A4B with Humanlike (r=64, alpha=128), per module (`LoraMoeEndToEndTest`): all 205 adapter
modules reach a wrapper, replay within 0.0031 of the file, applied within 0.0014 of the bf16 floor, the router and the
routed experts untouched. Ornith-1.5-35B-A3B at TP=2 with `grains` stripped of its expert tensors (attention,
`linear_attn`, shared expert): the adapter moves logprobs (mean 0.024, max 0.34 over 48 greedy tokens) without flipping
a token, identically eager and with CUDA graphs (which needed `gpu_memory_utilization` 0.95: LoRA-specialized capture
left no KV at 0.85).

**Where the refusal lands.** `vllm serve` validates `--lora-modules` at startup: with `grains` listed the server exits
with the refusal. `/v1/load_lora_adapter` at runtime returns HTTP 500 carrying it, `grains` stays unregistered (404 on
use), and the server keeps serving base and other adapters. Through the offline `LLM` with a `LoRARequest` naming the
adapter directly, the load happens mid-step and the refusal wedges the engine: every later request fails, base
included. That is vLLM's behaviour for any adapter load error, not this refusal's: an adapter whose rank exceeds
`max_lora_rank`, refused by vLLM itself, does the same.

**Two instrument corrections the MoE model forced.** The per-module check's base output is now the base layer's own
forward, not `quant_method.apply`: gemma-4's router is a `GateLinear` with its own GEMM dispatch and fp32 output, which
the LoRA wrapper keeps (wrapped and native bit-identical, the same top-8 experts on every token), and apply's bf16
output read as 0.0137 of phantom "delta". And a packed part with no adapter weights may carry a sibling's delta:
gemma-4's K=V global layers ship `k_proj` only, and vLLM's mapper stacks it into both the K and V slices, base and
adapter alike, so V gets K's delta. The check picks zero or a sibling, whichever the served slice matches, and records
it; on gemma-4 that is exactly layers 5, 11, 17, 23 and 29.

**Routed-expert LoRA, when an adapter needs it.** vLLM injects twice: the w13 delta into the gate/up output before
the activation, the w2 delta after it. vLLM's `FusedMoEWithLoRA` couples to the kernel only in `__init__` and
`set_mapping`; its weight stacking, `set_lora` and TP slicing are reusable from a subclass that hands the
`MoELoRAContext` to `EXL3MoEMethod`. The punica MoE kernels read `w1`/`w2` only for their shapes, and their per-slot,
token-major `y` layout is `_moe_per_row`'s. Decode and CUDA graphs (`_moe_per_row`) expose both points: `interm_g` and
`interm_u` exist before the activation, and the w2 delta is linear, so it can be added after `exl3_mgemm`'s fused
weighted reduction. Prefill (`_moe_grouped`) fuses gate, up, activation and down per expert tile, so LoRA-active
prefill would either route through `_moe_per_row` (4-11x slower per MoE layer) or need the grouped path split into
stages. Also to handle: Laguna-style `interm_div` scaling in the injected deltas, contiguous intermediate slicing under
TP against our sharding, the expert cache. The gate would be the per-module check extended to routed slots.

## The gate, and the one that looked like a gate

`tests/test_lora.py`. **The logprob-shift fit is a smoke test only.** It fails an adapter not applied (slope 0) or
mis-scaled (2x, 0.5x), but passed with all 72 `linear_attn` deltas zeroed in the adapter file (r=0.918, *higher* than
the intact adapter) and with all 32 `down_proj` ones (0.876): the shift is below quantization noise, so losing a
whole projection family hardly moves it. A dropped family is exactly the realistic failure -- packed-module mapping
is where one would get lost -- so the fit cannot be the gate.

**The gate is the per-module check** (`test_per_module`): hooks on every LoRA-wrapped linear, inside the engine,
comparing against the adapter file's A and B in fp32. The delta cannot be read off the output: it is added into a
bf16 output it is far smaller than (layer 3's `o_proj`: mean |delta| 6.5e-5 against |y| 0.023, under one ulp), and
`y - y_base` came out 0.488 off -- exactly the bf16 rounding floor, computed independently. So it checks two things
separately: vLLM's own LoRA kernels, rerun into a zero buffer through the wrapper's stacked weights, slices and
token mapping, must equal `x @ A^T @ B^T * alpha/r` (replay); and the output must be the base output plus that delta
as bf16 rounds it (applied). Plus coverage: every adapter module must reach a wrapper.

Shown to fail with serving-side faults injected after the adapter loads (`tests/test_lora.py --modules REV OUT -
FAULT`): `drop:in_proj_qkvz` (stacked B zeroed) and `drop:down_proj` fail exactly their family at replay error 1.0;
`skip:o_proj` (base output returned) fails applied error at 1.0; `swap:in_proj_qkvz` (first and last packed A
slices exchanged) fails at 1.09 mean. Swapping the first two slices changed nothing: `in_proj_qkvz`'s q, k and v
slices all carry `in_proj_qkv`'s A, so they are identical. `test_per_module_catches_dropped_family` keeps the first
fault in the suite. Broken adapter *files* do not test this check, since both sides read the file.

## Run-to-run variation, two sources

Found because two "identical" eager runs of the base arm disagreed by up to 0.35 in a logprob. Neither is a defect;
both made the harness unreproducible until handled.

**Batch composition, through the multiprocess engine.** `LLM.generate` with several prompts sends them to the
EngineCore over ZMQ, and a step can start before all have arrived, so which sequences share a prefill batch depends
on timing. Localized by elimination: FlashInfer autotune, LoRA, prefix caching, async scheduling and the GDN backend
(FlashInfer and Triton) all varied; the EXL3 GEMM is bit-deterministic in isolation (30 calls per shape, two
processes, six module types at m=1/64/2069); the in-process engine (`VLLM_ENABLE_V1_MULTIPROCESSING=0`, which queues
every request before stepping) was bit-identical in 6 of 6 passes. Forcing batch partitions in-process then reproduced
the multiprocess outcomes bit-exactly, sequence by sequence: all 24 multiprocess passes on the default (FlashInfer)
GDN kernel, five distinct outcomes among them, matched a partition tried. The four left over were the Triton-GDN
runs, a different kernel, themselves two outcomes.

What differs between formats is how often a batch change matters. bf16 at TP=2 was bit-identical across `all`,
`3+3` and a rerun, and moved only the tokens whose batch landed in another size bucket; EXL3 4.00bpw moved 99% of
tokens under every partition change. The EXL3 GEMM picks its partition per row-count bucket ("past 16 rows, buckets
follow the multi-row tile heights", `exl3_gemm.cu`), so nearly any batch is a new reduction order. Magnitude when it
moves is alike: mean |dlogprob| 0.0072 (bf16) vs 0.0075 (EXL3), max 0.13 vs 0.35. For scale, that is ~20% of
4.00bpw's distance from bf16 and ~40% of this adapter's whole effect.

Exposure in our own tools: none outside this test. The bench gate sends one prompt per `generate` (`bench/core.py`),
which fixes the batch; qbench scores through exllamav3, not vLLM. The harness now runs its arms in-process.

**vLLM's LoRA shrink kernel.** With the batch fixed, the base arm repeated bit for bit and the adapter arm did not
(max 0.18, first difference 11-29 tokens in). The shrink kernel splits K 8 or 64 ways and reduces with relaxed
`tl.atomic_add` (`vllm/lora/ops/triton_ops/kernel_utils.py`, configs in `utils.py`); only `VLLM_BATCH_INVARIANT` sets
split-K 1, and batch-invariant mode refuses GDN layers. A `VLLM_TUNED_CONFIG_FOLDER` holding the default shrink
config at `split_k: 1` made the adapter arm bit-identical across processes. The shift tests use one; the per-module
check keeps the default kernels, which is what serving runs.

## Open

- Routed-expert LoRA ("MoE models" above has the design), when an adapter worth serving needs it.
- Quantized LoRA: adapters trained against the EXL3 base, given the measurement above.
- The TP=1 arms aborted (SIGABRT) mid-load twice in the first full suite run, with no GPU or host-memory contention
  in telemetry, and not in any run since. The harness keeps a failed arm's full log (`test_lora-arm-*.log` in the
  temp directory).
