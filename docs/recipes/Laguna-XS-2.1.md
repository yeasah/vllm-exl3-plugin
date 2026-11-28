# [poolside/Laguna-XS-2.1](https://hf.co/poolside/Laguna-XS-2.1)

poolside's agentic-focused MoE. This is a 33B parameter model. Reasoning and tool calling are supported via the `poolside_v1` parsers.

The KV cache requires 42KiB/token unquantized, and at the maximum model length (256K) this will require 10.53GiB unquantized, 5.26GiB for a `kv_cache_dtype` of `fp8`, or 3.10GiB for `turboquant_4bit_nc` or `nvfp4`

Available EXL3 quants include [turboderp/Laguna-XS-2.1-exl3](https://hf.co/turboderp/Laguna-XS-2.1-exl3)

## 12GiB+

```yaml
model: 'turboderp/Laguna-XS-2.1-exl3'
revision: 4.00bpw
max_model_len: auto
max_num_seqs: 4
enable_auto_tool_choice: yes
tool_call_parser: poolside_v1
reasoning_parser: poolside_v1
kv_cache_dtype: nvfp4
cpu_offload_gb: 16
cpu_offload_params: experts
#speculative_config: '{"model":"poolside/Laguna-XS-2.1-DFlash","num_speculative_tokens":15,"method":"dflash"}'
```

## Benchmarks for Laguna-XS-2.1

|Platform|Type|VRAM|Host RAM|Host Disk|KV|Req.|Prefill|Output|
|---|---|---|---|---|---|---|---|---|
|RTX 3060|4.00bpw|10.1 GiB <small>*(27.0%)*</small>|11.8 GiB <small>*(73.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|256K <small>*(3.0 GiB nvfp4)*</small>|1|3176 t/s|36 t/s <small>*(102% at 65K)*</small>|
|RTX 3060|4.00bpw|10.1 GiB <small>*(27.0%)*</small>|11.8 GiB <small>*(73.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|256K <small>*(3.0 GiB nvfp4)*</small>|4|2921 t/s|59 t/s |
|RTX 5060 Ti|4.00bpw|15.6 GiB <small>*(59.0%)*</small>|7.1 GiB <small>*(41.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|256K <small>*(3.0 GiB nvfp4)*</small>|1|6270 t/s|70 t/s <small>*(87% at 65K)*</small>|
|RTX 5060 Ti|4.00bpw|15.6 GiB <small>*(59.0%)*</small>|7.1 GiB <small>*(41.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|256K <small>*(3.0 GiB nvfp4)*</small>|4|5773 t/s|144 t/s |
|RTX 5070 Ti|4.00bpw|15.6 GiB <small>*(57.0%)*</small>|7.2 GiB <small>*(43.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|256K <small>*(3.0 GiB nvfp4)*</small>|1|10902 t/s|99 t/s <small>*(90% at 65K)*</small>|
|RTX 5070 Ti|4.00bpw|15.6 GiB <small>*(57.0%)*</small>|7.2 GiB <small>*(43.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|256K <small>*(3.0 GiB nvfp4)*</small>|4|9906 t/s|190 t/s |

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

The following cat was produced by `Laguna-XS-2.1` at 4.00bpw on a RTX 5060 Ti in 13.07 seconds, using 908 tokens (including thoughts, if any)

<img src="svgs/Laguna-XS-2.1-4.00bpw_NVIDIA-GeForce-RTX-5060-Tix1_15.5G-cat.svg" alt="Draw a picture of a cute cat using SVG" width="25%">
