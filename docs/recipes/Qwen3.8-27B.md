# [Qwen/Qwen3.8-27B](https://hf.co/Qwen/Qwen3.8-27B)

One of the current darlings of the community, a strong coder. Reasoning is supported via the `qwen3` parser, and tool calling is supported by the `qwen3_coder` parser. The sampling parameter situation is simpler than prior entries in the Qwen lineup, with only two configs recommended, one for thinking and one for non-thinking. Normally one would want to use this model in thinking mode, which is the default. However, note that this model supports different thinking effort levels, and the chat template's default is `xhigh`, which many find excessive (I certainly do, and I would recommend `medium` instead)

The KV cache requires 64KiB/token unquantized, and at the maximum model length (256K) this will require 16.32GiB unquantized, 8.33GiB for a `kv_cache_dtype` of `fp8`, or 4.8GiB for `turboquant_4bit_nc` or `nvfp4`

Available EXL3 quants include [yeasah/Qwen3.8-27B-exl3](https://hf.co/yeasah/Qwen3.8-27B-exl3) and [turboderp/Qwen3.8-27B-exl3](https://hf.co/turboderp/Qwen3.8-27B-exl3)

Example yaml config (this can be supplied to vLLM via the `--config` argument):

## 12-16GiB

No vision, 3.5bpw, NVFP4 KV cache. For 12GiB, or for longer contexts, use `2.5bpw-H5` or `3.0bpw-H5` instead.

```yaml
model: 'yeasah/Qwen3.8-27B-exl3'
revision: '3.50bpw-H5'
max_model_len: auto
max_num_seqs: 4
enable_auto_tool_choice: yes
tool_call_parser: qwen3_coder
reasoning_parser: qwen3
kv_cache_dtype: nvfp4
language_model_only: yes
```

## 24GiB+

Offloaded vision, 4.0bpw, NFVP4 KV cache. To enable MTP, uncomment the `speculative_config` line.

```yaml
model: 'yeasah/Qwen3.8-27B-exl3'
revision: '4.00bpw'
max_model_len: auto
max_num_seqs: 4
enable_auto_tool_choice: yes
tool_call_parser: qwen3_coder
reasoning_parser: qwen3
kv_cache_dtype: nvfp4
cpu_offload_gb: 2
cpu_offload_params: visual
mm_processor_kwargs: '{"max_pixels": 1048576}' 
mm_processor_cache_gb: 1
#speculative_config: '{"method":"mtp","num_speculative_tokens":2,"revision":"4.00bpw"}'
```

## Benchmarks for Qwen3.8-27B

|Platform|Type|VRAM|Host RAM|KV|Req.|Prefill|Output|
|---|---|---|---|---|---|---|---|
|RTX 3060|2.50bpw-H5|10.7 GiB|0.6 GiB|32K <small>*(0.9 GiB nvfp4)*</small>|1|609 t/s|22 t/s <small>*(93% at 30K)*</small>|
|RTX 3060|2.50bpw-H5|10.7 GiB|0.6 GiB|32K <small>*(0.9 GiB nvfp4)*</small>|4|35 t/s|54 t/s |
|RTX 5060 Ti|3.50bpw-H5|15.7 GiB|0.6 GiB|123K <small>*(2.6 GiB nvfp4)*</small>|1|1181 t/s|28 t/s <small>*(92% at 65K)*</small>|
|RTX 5060 Ti|3.50bpw-H5|15.7 GiB|0.6 GiB|123K <small>*(2.6 GiB nvfp4)*</small>|4|1048 t/s|83 t/s |
|RTX 5070 Ti|3.50bpw-H5|15.7 GiB|0.6 GiB|118K <small>*(2.5 GiB nvfp4)*</small>|1|2283 t/s|47 t/s <small>*(93% at 65K)*</small>|
|RTX 5070 Ti|3.50bpw-H5|15.7 GiB|0.6 GiB|118K <small>*(2.5 GiB nvfp4)*</small>|4|2023 t/s|139 t/s |
|RTX 5060 Ti x2|4.00bpw|31.0 GiB|0.6 GiB|726K <small>*(7.1 GiB nvfp4)*</small>|1|1974 t/s|43 t/s <small>*(94% at 65K)*</small>|
|RTX 5060 Ti x2|4.00bpw|31.0 GiB|0.6 GiB|726K <small>*(7.1 GiB nvfp4)*</small>|4|1754 t/s|131 t/s |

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

The following cat was produced by `Qwen3.8-27B` at 3.50bpw-H5 on a RTX 5060 Ti in 1315.60 seconds, using 35436 tokens (including thoughts, if any)

<img src="svgs/Qwen3.8-27B-3.50bpw-H5_NVIDIA-GeForce-RTX-5060-Tix1_15.5G-cat.svg" alt="Draw a picture of a cute cat using SVG" width="25%">

The following cat was produced by `Qwen3.8-27B` at 4.00bpw on a RTX 5060 Ti x2 in 448.19 seconds, using 18839 tokens (including thoughts, if any)

<img src="svgs/Qwen3.8-27B-4.00bpw_NVIDIA-GeForce-RTX-5060-Tix2_31G-cat.svg" alt="Draw a picture of a cute cat using SVG" width="25%">

The following cat was produced by `Qwen3.8-27B` at qwen/qwen3.8-27b via openrouter.ai in 112.49 seconds, using 26034 tokens (including thoughts, if any)

<img src="svgs/Qwen3.8-27B-openrouter.ai-qwen-qwen3.8-27b-cat.svg" alt="Draw a picture of a cute cat using SVG" width="25%">
