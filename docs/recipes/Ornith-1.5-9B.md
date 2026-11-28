# [ornith-ai/Ornith-1.5-9B](https://hf.co/ornith-ai/Ornith-1.5-9B)

A Qwen finetune oriented toward agentic work. Reasoning is supported via the `qwen3` reasoning parser, and tool calling via the `qwen3_coder` parser. There are no default sampling parameters defined in the base model, but the EXL3 quant linked below has this corrected so it will include the recommended sampling parameters by default.

The KV cache requires 32KiB/token unquantized, and at the maximum model length (256K) this will require 8.10GiB unquantized, 4.11GiB for a `kv_cache_dtype` of `fp8`, or 2.38GiB for `turboquant_4bit_nc` or `nvfp4`

Available EXL3 quants include [yeasah/Ornith-1.5-9B-exl3](https://hf.co/yeasah/Ornith-1.5-9B-exl3)

Example yaml config (this can be supplied to vLLM via the `--config` argument):

## 8GiB+

Offloaded vision enabled. To enable MTP, uncomment the `speculative_config` line.

```yaml
model: 'yeasah/Ornith-1.5-9B-exl3'
revision: '4.00bpw'
max_model_len: auto
max_num_seqs: 4
enable_auto_tool_choice: yes
tool_call_parser: qwen3_coder
reasoning_parser: qwen3
kv_cache_dtype: nvfp4
cpu_offload_gb: 1
cpu_offload_params: visual
mm_processor_kwargs: '{"max_pixels": 1048576}' 
mm_processor_cache_gb: 1
#speculative_config: '{"method":"mtp","num_speculative_tokens":2,"revision":"4.00bpw"}'
```

## Benchmarks for Ornith-1.5-9B

|Platform|Type|VRAM|Host RAM|KV|Req.|Prefill|Output|
|---|---|---|---|---|---|---|---|
|RTX 3060|4.00bpw|10.1 GiB|0.5 GiB|541K <small>*(5.0 GiB nvfp4)*</small>|1|2655 t/s|53 t/s <small>*(83% at 65K)*</small>|
|RTX 3060|4.00bpw|10.1 GiB|0.5 GiB|541K <small>*(5.0 GiB nvfp4)*</small>|4|2224 t/s|162 t/s |
|RTX 5060 Ti|4.00bpw|15.6 GiB|0.5 GiB|1019K <small>*(9.6 GiB nvfp4)*</small>|1|5015 t/s|73 t/s <small>*(90% at 65K)*</small>|
|RTX 5060 Ti|4.00bpw|15.6 GiB|0.5 GiB|1019K <small>*(9.6 GiB nvfp4)*</small>|4|4348 t/s|240 t/s |
|RTX 5070 Ti|4.00bpw|15.6 GiB|0.5 GiB|1005K <small>*(9.4 GiB nvfp4)*</small>|1|9585 t/s|117 t/s <small>*(92% at 65K)*</small>|
|RTX 5070 Ti|4.00bpw|15.6 GiB|0.5 GiB|1005K <small>*(9.4 GiB nvfp4)*</small>|4|8293 t/s|372 t/s |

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

The following cat was produced by `Ornith-1.5-9B` at 4.00bpw on a RTX 5060 Ti in 19.13 seconds, using 1387 tokens (including thoughts, if any)

<img src="svgs/Ornith-1.5-9B-4.00bpw_NVIDIA-GeForce-RTX-5060-Tix1_15.5G-cat.svg" alt="Draw a picture of a cute cat using SVG" width="25%">
