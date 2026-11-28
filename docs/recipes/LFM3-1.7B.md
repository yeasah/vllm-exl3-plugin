# [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B)

An extremely small model for its claimed agentic capabilities.

The KV cache requires 12KiB/token unquantized, and at the maximum model length (256K) this will require 3.05GiB unquantized, 1.53GiB for a `kv_cache_dtype` of `fp8`, or 0.90GiB for `turboquant_4bit_nc` or `nvfp4`

Available EXL3 quants include [Trisert/LFM3-1.7B-exl3](https://hf.co/Trisert/LFM3-1.7B-exl3)

## Just about anywhere

```yaml
model: 'Trisert/LFM3-1.7B-exl3'
revision: '4.0bpw-sc'
max_model_len: auto
max_num_seqs: 4
enable_auto_tool_choice: yes
tool_call_parser: qwen3_coder
reasoning_parser: qwen3
kv_cache_dtype: fp8
```

## Benchmarks for LFM3-1.7B

|Platform|Type|VRAM|Host RAM|KV|Req.|Prefill|Output|
|---|---|---|---|---|---|---|---|
|GTX 1650|4.0bpw-sc|3.3 GiB|0.1 GiB|77K <small>*(1.6 GiB auto)*</small>|1|216 t/s|11 t/s |
|GTX 1650|4.0bpw-sc|3.3 GiB|0.1 GiB|77K <small>*(1.6 GiB auto)*</small>|4|195 t/s|28 t/s |
|RTX 3060|4.0bpw-sc|10.1 GiB|0.1 GiB|1467K <small>*(8.1 GiB nvfp4)*</small>|1|8650 t/s|148 t/s <small>*(85% at 65K)*</small>|
|RTX 3060|4.0bpw-sc|10.1 GiB|0.1 GiB|1467K <small>*(8.1 GiB nvfp4)*</small>|4|8192 t/s|430 t/s |
|RTX 5060 Ti|4.0bpw-sc|15.6 GiB|0.1 GiB|1300K <small>*(12.8 GiB fp8)*</small>|1|21237 t/s|241 t/s <small>*(82% at 65K)*</small>|
|RTX 5060 Ti|4.0bpw-sc|15.6 GiB|0.1 GiB|1300K <small>*(12.8 GiB fp8)*</small>|4|18106 t/s|751 t/s |
|RTX 5070 Ti|4.0bpw-sc|15.6 GiB|0.1 GiB|1288K <small>*(12.7 GiB fp8)*</small>|1|38794 t/s|312 t/s <small>*(87% at 65K)*</small>|
|RTX 5070 Ti|4.0bpw-sc|15.6 GiB|0.1 GiB|1288K <small>*(12.7 GiB fp8)*</small>|4|33112 t/s|970 t/s |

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

The following cat was produced by `LFM3-1.7B` at 4.0bpw-sc on a RTX 5060 Ti in 16.63 seconds, using 3980 tokens (including thoughts, if any)

<img src="svgs/LFM3-1.7B-4.0bpw-sc_NVIDIA-GeForce-RTX-5060-Tix1_15.5G-cat.svg" alt="Draw a picture of a cute cat using SVG" width="25%">

The following cat was produced by `LFM3-1.7B` at liquid/lfm-3-1.7b via openrouter.ai in 11.01 seconds, using 5064 tokens (including thoughts, if any)

<img src="svgs/LFM3-1.7B-openrouter.ai-liquid-lfm-3-1.7b-cat.svg" alt="Draw a picture of a cute cat using SVG" width="25%">
