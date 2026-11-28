# [ornith-ai/Ornith-1.5-35B-A3B](https://hf.co/ornith-ai/Ornith-1.5-35B-A3B)

The ornith counterpart to the Qwen MoE. Same settings and caveats as the Qwen MoE on which it is based.

The KV cache requires 20KiB/token unquantized, and at the maximum model length (256K) this will require 5.14GiB unquantized, 2.64GiB for a `kv_cache_dtype` of `fp8`, or 1.51GiB for `turboquant_4bit_nc` or `nvfp4`

Available EXL3 quants include [yeasah/Ornith-1.5-35B-A3B-exl3](https://hf.co/yeasah/Ornith-1.5-35B-A3B-exl3)

## 12GiB+

Vision enabled + up to 16GiB of host RAM offload. To enable MTP, uncomment the `speculative_config` line.

```yaml
model: 'yeasah/Ornith-1.5-35B-A3B-exl3'
revision: 4.00bpw
max_model_len: auto
max_num_seqs: 4
enable_auto_tool_choice: yes
tool_call_parser: qwen3_coder
reasoning_parser: qwen3
kv_cache_dtype: nvfp4
cpu_offload_gb: 16
cpu_offload_params:
 - visual
 - experts
mm_processor_kwargs: '{"max_pixels": 1048576}'
mm_processor_cache_gb: 1
#speculative_config: '{"method":"mtp","num_speculative_tokens":2,"revision":"4.00bpw"}'
```

## Benchmarks for Ornith-1.5-35B-A3B

|Platform|Type|VRAM|Host RAM|Host Disk|KV|Req.|Prefill|Output|
|---|---|---|---|---|---|---|---|---|
|RTX 3060|4.00bpw|10.1 GiB <small>*(33.0%)*</small>|11.3 GiB <small>*(67.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|259K <small>*(1.6 GiB nvfp4)*</small>|1|3100 t/s|32 t/s <small>*(101% at 65K)*</small>|
|RTX 3060|4.00bpw|10.1 GiB <small>*(33.0%)*</small>|11.3 GiB <small>*(67.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|259K <small>*(1.6 GiB nvfp4)*</small>|4|2844 t/s|79 t/s |
|RTX 5060 Ti|4.00bpw|15.6 GiB <small>*(64.0%)*</small>|6.7 GiB <small>*(36.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|259K <small>*(1.6 GiB nvfp4)*</small>|1|6771 t/s|64 t/s <small>*(92% at 65K)*</small>|
|RTX 5060 Ti|4.00bpw|15.6 GiB <small>*(64.0%)*</small>|6.7 GiB <small>*(36.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|259K <small>*(1.6 GiB nvfp4)*</small>|4|5914 t/s|157 t/s |
|RTX 5070 Ti|4.00bpw|15.6 GiB <small>*(62.0%)*</small>|6.8 GiB <small>*(38.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|259K <small>*(1.6 GiB nvfp4)*</small>|1|10618 t/s|94 t/s <small>*(103% at 65K)*</small>|
|RTX 5070 Ti|4.00bpw|15.6 GiB <small>*(62.0%)*</small>|6.8 GiB <small>*(38.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|259K <small>*(1.6 GiB nvfp4)*</small>|4|9758 t/s|209 t/s |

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

The following cat was produced by `Ornith-1.5-35B-A3B` at 4.00bpw on a RTX 5060 Ti in 20.31 seconds, using 1290 tokens (including thoughts, if any)

<img src="svgs/Ornith-1.5-35B-A3B-4.00bpw_NVIDIA-GeForce-RTX-5060-Tix1_15.5G-cat.svg" alt="Draw a picture of a cute cat using SVG" width="25%">
