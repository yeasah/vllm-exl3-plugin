# [XHToken/Spark-X2.6-4B](https://huggingface.co/XHToken/Spark-X2.6-4B)

Small but mighty? A truly ridiculous maximum context for a 4B model.

This model requires an external vLLM plugin to add support: [Spark-plugin](https://github.com/XHToken/Spark-plugin.git). It pins vLLM v0.32, so it is important to not install with dependencies or it will downgrade vLLM. It runs well on the current fork or stock vLLM v0.34.

```
git clone https://github.com/XHToken/Spark-plugin.git
pip install --no-deps Spark-plugin
```

The `vllm-exl3-serve` docker image has this plugin pre-installed as of version 0.12.

The KV cache requires 40KiB/token unquantized, and at the maximum model length (1M) this will require 36.4GiB unquantized, 18.2GiB for a `kv_cache_dtype` of `fp8`, or 10.7GiB for `turboquant_4bit_nc` or `nvfp4`

vLLM builds this model's RoPE caches for the full 1M positions whatever `--max-model-len` is set to: 640 MiB of
VRAM, about a quarter of what the 4.00bpw quant loads. The plugin logs it at startup (`RoPE cos/sin caches`). Today a
shorter `--max-model-len` does not reduce it ([upstream.md](../upstream.md), "RoPE caches at the native length").

Available EXL3 quants include [UnstableLlama/Spark-X2.6-4B-exl3](https://hf.co/UnstableLlama/Spark-X2.6-4B-exl3)

## 4GiB+

Example yaml config (this can be supplied to vLLM via the `--config` argument):

```yaml
model: 'UnstableLlama/Spark-X2.6-4B-exl3'
revision: '4.00bpw'
max_model_len: auto
max_num_seqs: 4
enable_auto_tool_choice: yes
tool_call_parser: spark25
reasoning_parser: qwen3
```

## Benchmarks for Spark-X2.6-4B

|Platform|Type|VRAM|Host RAM|KV|Req.|Prefill|Output|
|---|---|---|---|---|---|---|---|
|RTX 3060|4.00bpw|10.1 GiB|0.2 GiB|609K <small>*(6.3 GiB nvfp4)*</small>|1|4105 t/s|88 t/s <small>*(73% at 65K)*</small>|
|RTX 3060|4.00bpw|10.1 GiB|0.2 GiB|609K <small>*(6.3 GiB nvfp4)*</small>|4|4049 t/s|287 t/s |
|RTX 5060 Ti|4.00bpw|15.6 GiB|0.2 GiB|600K <small>*(11.1 GiB fp8)*</small>|1|7875 t/s|122 t/s <small>*(74% at 65K)*</small>|
|RTX 5060 Ti|4.00bpw|15.6 GiB|0.2 GiB|600K <small>*(11.1 GiB fp8)*</small>|4|7653 t/s|375 t/s |
|RTX 5070 Ti|4.00bpw|15.6 GiB|0.2 GiB|593K <small>*(11.0 GiB fp8)*</small>|1|14830 t/s|169 t/s <small>*(81% at 65K)*</small>|
|RTX 5070 Ti|4.00bpw|15.6 GiB|0.2 GiB|593K <small>*(11.0 GiB fp8)*</small>|4|14378 t/s|496 t/s |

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

The following cat was produced by `Spark-X2.6-4B` at 4.00bpw on a RTX 5060 Ti in 558.05 seconds, using 58759 tokens (including thoughts, if any)

<img src="svgs/Spark-X2.6-4B-4.00bpw_NVIDIA-GeForce-RTX-5060-Tix1_15.5G-cat.svg" alt="Draw a picture of a cute cat using SVG" width="25%">
