# [google/gemma-4-31B-it](https://hf.co/google/gemma-4-31B-it)

Gemma 4 may not be the strongest at coding, but it is quite strong as a conversational model. Reasoning and tool calling are supported via `gemma4` parsers. As compared to `gemma-4-12B-it`, this model is larger, and has a more traditional multimodal setup with a separate vision encoder and no audio encoder.

The KV cache requires 96KiB/token unquantized, and at the maximum model length (256K) this will require 23.92GiB unquantized, 11.96GiB for a `kv_cache_dtype` of `fp8`, or 7.04GiB for `turboquant_4bit_nc` or `nvfp4`

Available EXL3 quants include [turboderp/gemma-4-31B-it-exl3](https://hf.co/turboderp/gemma-4-31B-it-exl3)

Example yaml config (this can be supplied to vLLM via the `--config` argument):

## 24GiB+

```yaml
model: 'turboderp/gemma-4-31B-it-exl3'
revision: '4.00bpw_mul1'
max_model_len: auto
max_num_seqs: 4
max_num_batched_tokens: 2496
enable_auto_tool_choice: yes
tool_call_parser: gemma4
reasoning_parser: gemma4
kv_cache_dtype: fp8
cpu_offload_gb: 1
cpu_offload_params: visual
mm_processor_kwargs: '{"max_pixels": 1048576}' 
mm_processor_cache_gb: 1
#speculative_config: '{"model":"google/gemma-4-31B-it-assistant","num_speculative_tokens":4}'
```

## Benchmarks for gemma-4-31B-it

|Platform|Type|VRAM|Host RAM|KV|Req.|Prefill|Output|
|---|---|---|---|---|---|---|---|
|RTX 5060 Ti x2|4.00bpw_mul1|31.1 GiB|0.0 GiB|276K <small>*(6.5 GiB fp8)*</small>|1|2265 t/s|37 t/s <small>*(84% at 65K)*</small>|
|RTX 5060 Ti x2|4.00bpw_mul1|31.1 GiB|0.0 GiB|276K <small>*(6.5 GiB fp8)*</small>|4|1954 t/s|119 t/s |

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

The following cat was produced by `gemma-4-31B-it` at 4.00bpw_mul1 on a RTX 5060 Ti x2 in 25.57 seconds, using 948 tokens (including thoughts, if any)

<img src="svgs/gemma-4-31B-it-4.00bpw_mul1_NVIDIA-GeForce-RTX-5060-Tix2_31G-cat.svg" alt="Draw a picture of a cute cat using SVG" width="25%">

The following cat was produced by `gemma-4-31B-it` at google/gemma-4-31b-it via openrouter.ai in 13.82 seconds, using 940 tokens (including thoughts, if any)

<img src="svgs/gemma-4-31B-it-openrouter.ai-google-gemma-4-31b-it-cat.svg" alt="Draw a picture of a cute cat using SVG" width="25%">
