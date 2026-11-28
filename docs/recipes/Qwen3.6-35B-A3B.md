# [Qwen/Qwen3.6-35B-A3B](https://hf.co/Qwen/Qwen3.6-35B-A3B)

The most recent Qwen MoE available. Reasoning is supported via the `qwen3` reasoning parser, and tool calling via the `qwen3_coder` parser. The model card calls out different sampling parameters for different use cases, so make sure you are using the right settings.

The KV cache requires 20KiB/token unquantized, and at the maximum model length (256K) this will require 5.14GiB unquantized, 2.64GiB for a `kv_cache_dtype` of `fp8`, or 1.51GiB for `turboquant_4bit_nc` or `nvfp4`

Available EXL3 quants include [yeasah/Qwen3.6-35B-A3B-exl3](https://hf.co/yeasah/Qwen3.6-35B-A3B-exl3)

## 12GiB+

Vision enabled + up to 16GiB of host RAM offload. To enable MTP, uncomment the `speculative_config` line.

```yaml
model: 'yeasah/Qwen3.6-35B-A3B-exl3'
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

## Benchmarks for Qwen3.6-35B-A3B

|Platform|Type|VRAM|Host RAM|Host Disk|KV|Req.|Prefill|Output|Draft|
|---|---|---|---|---|---|---|---|---|---|
|RTX 3060|4.00bpw|10.1 GiB <small>*(33.0%)*</small>|11.3 GiB <small>*(67.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|259K <small>*(1.6 GiB nvfp4)*</small>|1|3194 t/s|32 t/s <small>*(99% at 65K)*</small>|-|
|RTX 3060|4.00bpw|10.1 GiB <small>*(33.0%)*</small>|11.3 GiB <small>*(67.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|259K <small>*(1.6 GiB nvfp4)*</small>|4|2866 t/s|82 t/s |-|
|RTX 3060|4.00bpw <small>*(MTP)*</small>|10.3 GiB <small>*(25.0%)*</small>|12.8 GiB <small>*(75.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|259K <small>*(1.9 GiB nvfp4)*</small>|1|2998 t/s|43 t/s <small>*(79% at 65K)*</small>|2 tok (68.1%)|
|RTX 3060|4.00bpw <small>*(MTP)*</small>|10.3 GiB <small>*(25.0%)*</small>|12.8 GiB <small>*(75.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|259K <small>*(1.9 GiB nvfp4)*</small>|4|2371 t/s|56 t/s |2 tok (68.4%)|
|RTX 5060 Ti|4.00bpw|15.6 GiB <small>*(63.0%)*</small>|6.7 GiB <small>*(37.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|259K <small>*(1.6 GiB nvfp4)*</small>|1|6894 t/s|64 t/s <small>*(92% at 65K)*</small>|-|
|RTX 5060 Ti|4.00bpw|15.6 GiB <small>*(63.0%)*</small>|6.7 GiB <small>*(37.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|259K <small>*(1.6 GiB nvfp4)*</small>|4|5979 t/s|165 t/s |-|
|RTX 5060 Ti|4.00bpw <small>*(MTP)*</small>|15.8 GiB <small>*(55.0%)*</small>|8.2 GiB <small>*(45.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|259K <small>*(1.9 GiB nvfp4)*</small>|1|6564 t/s|90 t/s <small>*(76% at 65K)*</small>|2 tok (70.1%)|
|RTX 5060 Ti|4.00bpw <small>*(MTP)*</small>|15.8 GiB <small>*(55.0%)*</small>|8.2 GiB <small>*(45.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|259K <small>*(1.9 GiB nvfp4)*</small>|4|4944 t/s|146 t/s |2 tok (69.1%)|
|RTX 5070 Ti|4.00bpw|15.6 GiB <small>*(62.0%)*</small>|6.8 GiB <small>*(38.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|259K <small>*(1.6 GiB nvfp4)*</small>|1|11155 t/s|94 t/s <small>*(101% at 65K)*</small>|-|
|RTX 5070 Ti|4.00bpw|15.6 GiB <small>*(62.0%)*</small>|6.8 GiB <small>*(38.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|259K <small>*(1.6 GiB nvfp4)*</small>|4|9872 t/s|219 t/s |-|
|RTX 5070 Ti|4.00bpw <small>*(MTP)*</small>|15.8 GiB <small>*(53.0%)*</small>|8.5 GiB <small>*(47.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|259K <small>*(1.9 GiB nvfp4)*</small>|1|10687 t/s|132 t/s <small>*(87% at 65K)*</small>|2 tok (69.4%)|
|RTX 5070 Ti|4.00bpw <small>*(MTP)*</small>|15.8 GiB <small>*(53.0%)*</small>|8.5 GiB <small>*(47.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|259K <small>*(1.9 GiB nvfp4)*</small>|4|8552 t/s|211 t/s |2 tok (68.6%)|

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

The following cat was produced by `Qwen3.6-35B-A3B` at 4.00bpw on a RTX 5060 Ti in 36.46 seconds, using 2345 tokens (including thoughts, if any)

<img src="svgs/Qwen3.6-35B-A3B-4.00bpw_NVIDIA-GeForce-RTX-5060-Tix1_15.5G-cat.svg" alt="Draw a picture of a cute cat using SVG" width="25%">

The following cat was produced by `Qwen3.6-35B-A3B` at qwen/qwen3.6-35b-a3b via openrouter.ai in 8.05 seconds, using 1806 tokens (including thoughts, if any)

<img src="svgs/Qwen3.6-35B-A3B-openrouter.ai-qwen-qwen3.6-35b-a3b-cat.svg" alt="Draw a picture of a cute cat using SVG" width="25%">
