# [Qwen/Qwen3.8-Flash-Next](https://hf.co/Qwen/Qwen3.8-Flash-Next)

A larger MoE model, and the precursor to the anticipated Qwen4 line. With a combination of host RAM offload, more aggressive quantization, and potentially disk offload it is possible to run this 125B parameter model on a card as low as 16GiB. Reasoning is supported via the `qwen3` parser, and tool calling is supported by the `qwen3_coder` parser.

The KV cache requires 24KiB/token unquantized, and at the maximum model length (256K) this will require 6GiB unquantized or 3GiB for a `kv_cache_dtype` of `fp8`. vLLM does not support other KV data types at this time.

Available EXL3 quants include [turboderp/Qwen3.8-Flash-Next-exl3](https://hf.co/turboderp/Qwen3.8-Flash-Next-exl3)

Example yaml config (this can be supplied to vLLM via the `--config` argument):

## 16GiB

No vision, up to 24GiB of host RAM used to host experts. For more context length, set `max_model_len` to a specific value, at the cost of VRAM expert residency (and thus performance)

Note that the 1.66bpw checkpoint here includes a low-quality 3-bit engram table, and as this is streamed from disk this is not a constraint that binds just because of a smaller VRAM card. It is possible to direct the system to use the engram from a different checkpoint, such as the 8-bit table used in the 2.18bpw, by setting the following environment variable:

`EXL3_NGRAM_REVISION='2.18bpw_h6_ng8'`

```yaml
model: 'turboderp/Qwen3.8-Flash-Next-exl3'
revision: '1.66bpw_h4_ng3'
max_model_len: auto
max_num_seqs: 4
enable_auto_tool_choice: yes
tool_call_parser: qwen3_coder
reasoning_parser: qwen3
kv_cache_dtype: fp8
attention_config: '{"indexer_kv_dtype": "fp8"}'
cpu_offload_gb: 24
cpu_offload_params: experts
language_model_only: yes
```

## Benchmarks for Qwen3.8-Flash-Next

|Platform|Type|VRAM|Host RAM|Host Disk|KV|Req.|Prefill|Output|
|---|---|---|---|---|---|---|---|---|
|RTX 5060 Ti|1.66bpw_h4_ng3 <small>*(v15-h24)*</small>|15.6 GiB <small>*(20.0%)*</small>|18.8 GiB <small>*(80.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|259K <small>*(3.6 GiB fp8)*</small>|1|2409 t/s|35 t/s <small>*(99% at 65K)*</small>|
|RTX 5060 Ti|1.66bpw_h4_ng3 <small>*(v15-h24)*</small>|15.6 GiB <small>*(20.0%)*</small>|18.8 GiB <small>*(80.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|259K <small>*(3.6 GiB fp8)*</small>|4|2119 t/s|55 t/s |
|RTX 5070 Ti|1.66bpw_h4_ng3 <small>*(v15-h24)*</small>|15.6 GiB <small>*(32.0%)*</small>|15.0 GiB <small>*(63.0%)*</small>|1.1 GiB <small>*(5.0%)*</small>|33K <small>*(0.9 GiB fp8)*</small>|1|2060 t/s|37 t/s <small>*(87% at 32K)*</small>|
|RTX 5070 Ti|1.66bpw_h4_ng3 <small>*(v15-h24)*</small>|15.6 GiB <small>*(32.0%)*</small>|15.0 GiB <small>*(63.0%)*</small>|1.1 GiB <small>*(5.0%)*</small>|33K <small>*(0.9 GiB fp8)*</small>|4|172 t/s|69 t/s |
|RTX 5060 Ti x2|2.18bpw_h6_ng8 <small>*(v30-h24)*</small>|30.9 GiB <small>*(55.5%)*</small>|15.0 GiB <small>*(44.5%)*</small>|0.0 GiB <small>*(0.0%)*</small>|259K <small>*(1.9 GiB fp8)*</small>|1|3121 t/s|42 t/s <small>*(99% at 65K)*</small>|
|RTX 5060 Ti x2|2.18bpw_h6_ng8 <small>*(v30-h24)*</small>|30.9 GiB <small>*(55.5%)*</small>|15.0 GiB <small>*(44.5%)*</small>|0.0 GiB <small>*(0.0%)*</small>|259K <small>*(1.9 GiB fp8)*</small>|4|2784 t/s|89 t/s |
|RTX 5060 Ti x2|2.68bpw_h6_ng8 <small>*(v30-h24)*</small>|30.9 GiB <small>*(44.0%)*</small>|22.5 GiB <small>*(56.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|259K <small>*(1.9 GiB fp8)*</small>|1|2870 t/s|39 t/s <small>*(97% at 65K)*</small>|
|RTX 5060 Ti x2|2.68bpw_h6_ng8 <small>*(v30-h24)*</small>|30.9 GiB <small>*(44.0%)*</small>|22.5 GiB <small>*(56.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|259K <small>*(1.9 GiB fp8)*</small>|4|2501 t/s|77 t/s |
|RTX 5060 Ti x2|3.18bpw_h6_ng8 <small>*(v30-h24)*</small>|30.9 GiB <small>*(35.5%)*</small>|24.1 GiB <small>*(49.5%)*</small>|6.3 GiB <small>*(15.0%)*</small>|259K <small>*(1.9 GiB fp8)*</small>|1|1708 t/s|25 t/s <small>*(86% at 65K)*</small>|
|RTX 5060 Ti x2|3.18bpw_h6_ng8 <small>*(v30-h24)*</small>|30.9 GiB <small>*(35.5%)*</small>|24.1 GiB <small>*(49.5%)*</small>|6.3 GiB <small>*(15.0%)*</small>|259K <small>*(1.9 GiB fp8)*</small>|4|1496 t/s|49 t/s |

<small>

- **Platform**: The GPU(s) that generated the benchmark.
- **Type**: The configuration type: quantization, etc.
- **VRAM**: Total VRAM used per vLLM's accounting. For MoEs, the share of experts resident in VRAM is shown in percent.
- **Host RAM**: Total host RAM used for offload. For MoEs, the share of experts resident in host RAM is shown in percent.
- **Host Disk**: For MoEs which serve some experts from disk, the size and percent of this amount.
- **KV**: KV size in tokens as served, the data type, and the total VRAM used. Gives maximum context, or resident concurrency when above model max.
- **Req**: Number of concurrent requests.
- **Prefill**: The average prefill rate for each request, not including concurrency.
- **Output**: The total output rate, including concurrency. Output rate at longer context is shown as a percent.
- **Draft**: Details of draft model configuration and measured acceptance rate.

</small>

## SVGs

The following cat was produced by `Qwen3.8-Flash-Next` at 1.66bpw_h4_ng3 <small>*(v15-h24)*</small> on a RTX 5060 Ti in 393.43 seconds, using 13761 tokens (including thoughts, if any)

<img src="svgs/Qwen3.8-Flash-Next-1.66bpw_h4_ng3_NVIDIA-GeForce-RTX-5060-Tix1_15.5G_v15-h24-cat.svg" alt="Draw a picture of a cute cat using SVG" width="25%">

The following cat was produced by `Qwen3.8-Flash-Next` at 2.18bpw_h6_ng8 <small>*(v30-h24)*</small> on a RTX 5060 Ti x2 in 225.84 seconds, using 9505 tokens (including thoughts, if any)

<img src="svgs/Qwen3.8-Flash-Next-2.18bpw_h6_ng8_NVIDIA-GeForce-RTX-5060-Tix2_31G_v30-h24-cat.svg" alt="Draw a picture of a cute cat using SVG" width="25%">

The following cat was produced by `Qwen3.8-Flash-Next` at 2.68bpw_h6_ng8 <small>*(v30-h24)*</small> on a RTX 5060 Ti x2 in 309.74 seconds, using 11943 tokens (including thoughts, if any)

<img src="svgs/Qwen3.8-Flash-Next-2.68bpw_h6_ng8_NVIDIA-GeForce-RTX-5060-Tix2_31G_v30-h24-cat.svg" alt="Draw a picture of a cute cat using SVG" width="25%">

The following cat was produced by `Qwen3.8-Flash-Next` at 3.18bpw_h6_ng8 <small>*(v30-h24)*</small> on a RTX 5060 Ti x2 in 1352.02 seconds, using 33625 tokens (including thoughts, if any) -- note the model produced an SVG embedded in a full interactive web application:

[Draw a picture of a cute cat using SVG](svgs/Qwen3.8-Flash-Next-3.18bpw_h6_ng8_NVIDIA-GeForce-RTX-5060-Tix2_31G_v30-h24-cat.html)

The following cat was produced by `Qwen3.8-Flash-Next` at qwen/qwen3.8-flash via openrouter.ai in 85.20 seconds, using 12197 tokens (including thoughts, if any)

<img src="svgs/Qwen3.8-Flash-Next-openrouter.ai-qwen-qwen3.8-flash-cat.svg" alt="Draw a picture of a cute cat using SVG" width="25%">
