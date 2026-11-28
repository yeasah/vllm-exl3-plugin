# [Qwen/Qwen3.5-2B](https://hf.co/Qwen/Qwen3.5-2B)

A small, but still usefully sized entry in the Qwen lineup. 2B parameters, with vision. Systems that can run this might be better off considering the considerably more capable but still compact [Qwen3.5-4B](Qwen3.5-4B.md). Reasoning is supported via the `qwen3` reasoning parser, and tool calling via the `qwen3_coder` parser. There are no default sampling parameters defined in the base model, but the EXL3 quant linked below has this corrected so it will include the recommended sampling parameters by default.

The KV cache requires 12KiB/token unquantized, and at the maximum model length (256K) this will require 3.04GiB unquantized, 1.54GiB for a `kv_cache_dtype` of `fp8`, or 0.89GiB for `turboquant_4bit_nc` or `nvfp4`

Available EXL3 quants include [yeasah/Qwen3.5-2B-exl3](https://hf.co/yeasah/Qwen3.5-2B-exl3)

Example yaml config (this can be supplied to vLLM via the `--config` argument):

## 4GiB+

Offloaded vision enabled. To enable MTP, uncomment the `speculative_config` line.

```yaml
model: 'yeasah/Qwen3.5-2B-exl3'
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

## Benchmarks for Qwen3.5-2B

|Platform|Type|VRAM|Host RAM|KV|Req.|Prefill|Output|
|---|---|---|---|---|---|---|---|
|RTX 3060|4.00bpw|10.1 GiB|0.2 GiB|2368K <small>*(8.2 GiB nvfp4)*</small>|1|10082 t/s|131 t/s <small>*(87% at 65K)*</small>|
|RTX 3060|4.00bpw|10.1 GiB|0.2 GiB|2368K <small>*(8.2 GiB nvfp4)*</small>|4|8637 t/s|449 t/s |
|RTX 5060 Ti|4.00bpw|15.6 GiB|0.2 GiB|2098K <small>*(12.8 GiB fp8)*</small>|1|17192 t/s|211 t/s <small>*(84% at 65K)*</small>|
|RTX 5060 Ti|4.00bpw|15.6 GiB|0.2 GiB|2098K <small>*(12.8 GiB fp8)*</small>|4|15239 t/s|647 t/s |
|RTX 5070 Ti|4.00bpw|15.6 GiB|0.2 GiB|2076K <small>*(12.6 GiB fp8)*</small>|1|31169 t/s|275 t/s <small>*(89% at 65K)*</small>|
|RTX 5070 Ti|4.00bpw|15.6 GiB|0.2 GiB|2076K <small>*(12.6 GiB fp8)*</small>|4|27281 t/s|862 t/s |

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

The following cat was produced by `Qwen3.5-2B` at 4.00bpw on a RTX 5060 Ti in 6.41 seconds, using 1343 tokens (including thoughts, if any)

<img src="svgs/Qwen3.5-2B-4.00bpw_NVIDIA-GeForce-RTX-5060-Tix1_15.5G-cat.svg" alt="Draw a picture of a cute cat using SVG" width="25%">
