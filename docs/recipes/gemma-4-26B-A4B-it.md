# [google/gemma-4-26B-A4B-it](https://hf.co/google/gemma-4-26B-A4B-it)

Gemma 4 may not be the strongest at coding, but it is quite strong as a conversational model. Reasoning and tool calling are supported via `gemma4` parsers. As compared to `gemma-4-12B-it`, this model has a more traditional multimodal setup with a separate vision encoder and no audio encoder, and is one of the smaller mixture-of-experts models in this class.

The KV cache requires 24KiB/token unquantized, and at the maximum model length (256K) this will require 5.98GiB unquantized, 2.99GiB for a `kv_cache_dtype` of `fp8`, or 1.76GiB for `turboquant_4bit_nc` or `nvfp4`

Available EXL3 quants include [turboderp/gemma-4-26B-A4B-it-exl3](https://hf.co/turboderp/gemma-4-26B-A4B-it-exl3)

## 8GiB+

```yaml
model: 'turboderp/gemma-4-26B-A4B-it-exl3'
revision: '4.10bpw'
max_model_len: auto
max_num_seqs: 4
max_num_batched_tokens: 2496
enable_auto_tool_choice: yes
tool_call_parser: gemma4
reasoning_parser: gemma4
kv_cache_dtype: fp8
cpu_offload_gb: 8
cpu_offload_params:
 - visual
 - experts
mm_processor_kwargs: '{"max_pixels": 1048576}' 
mm_processor_cache_gb: 1
#speculative_config: '{"model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":4}'
```

## Benchmarks for gemma-4-26B-A4B-it

|Platform|Type|VRAM|Host RAM|Host Disk|KV|Req.|Prefill|Output|
|---|---|---|---|---|---|---|---|---|
|RTX 3060|4.10bpw|10.1 GiB <small>*(36.0%)*</small>|7.9 GiB <small>*(55.0%)*</small>|1.0 GiB <small>*(9.0%)*</small>|32K <small>*(1.6 GiB auto)*</small>|1|2663 t/s|25 t/s <small>*(88% at 32K)*</small>|
|RTX 3060|4.10bpw|10.1 GiB <small>*(36.0%)*</small>|7.9 GiB <small>*(55.0%)*</small>|1.0 GiB <small>*(9.0%)*</small>|32K <small>*(1.6 GiB auto)*</small>|4|260 t/s|37 t/s |
|RTX 5060 Ti|4.10bpw|15.6 GiB <small>*(71.0%)*</small>|4.8 GiB <small>*(29.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|256K <small>*(3.0 GiB fp8)*</small>|1|6829 t/s|65 t/s <small>*(85% at 65K)*</small>|
|RTX 5060 Ti|4.10bpw|15.6 GiB <small>*(71.0%)*</small>|4.8 GiB <small>*(29.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|256K <small>*(3.0 GiB fp8)*</small>|4|6005 t/s|116 t/s |
|RTX 5070 Ti|4.10bpw|15.6 GiB <small>*(70.0%)*</small>|5.0 GiB <small>*(30.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|256K <small>*(3.0 GiB fp8)*</small>|1|11157 t/s|65 t/s <small>*(94% at 65K)*</small>|
|RTX 5070 Ti|4.10bpw|15.6 GiB <small>*(70.0%)*</small>|5.0 GiB <small>*(30.0%)*</small>|0.0 GiB <small>*(0.0%)*</small>|256K <small>*(3.0 GiB fp8)*</small>|4|9860 t/s|184 t/s |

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

The following cat was produced by `gemma-4-26B-A4B-it` at 4.10bpw on a RTX 5060 Ti in 17.38 seconds, using 1113 tokens (including thoughts, if any)

<img src="svgs/gemma-4-26B-A4B-it-4.10bpw_NVIDIA-GeForce-RTX-5060-Tix1_15.5G-cat.svg" alt="Draw a picture of a cute cat using SVG" width="25%"

The following cat was produced by `gemma-4-26B-A4B-it` at google/gemma-4-26b-a4b-it via openrouter.ai in 5.68 seconds, using 1048 tokens (including thoughts, if any)

<img src="svgs/gemma-4-26B-A4B-it-openrouter.ai-google-gemma-4-26b-a4b-it-cat.svg" alt="Draw a picture of a cute cat using SVG" width="25%">
