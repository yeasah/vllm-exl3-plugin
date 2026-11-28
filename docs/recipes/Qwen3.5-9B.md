# [Qwen/Qwen3.5-9B](https://hf.co/Qwen/Qwen3.5-9B)

A small, but still usefully sized entry in the Qwen lineup. 9B parameters, with vision.
Reasoning is supported via the `qwen3` reasoning parser, and tool calling via the `qwen3_coder` parser. There are no default sampling parameters defined in the model, so it is either necessary to set these at every client, or override these to the correct defaults via (for example) `--override-generation-config '{ "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0 }'` -- note that there are *four* different sampling parameter configurations recommended on the model card for different scenarios, so make sure you are using the right set.

The KV cache requires 32KiB/token unquantized, and at the maximum model length (256K) this will require 8.10GiB unquantized, 4.11GiB for a `kv_cache_dtype` of `fp8`, or 2.38GiB for `turboquant_4bit_nc` or `nvfp4`

Available EXL3 quants include [turboderp/Qwen3.5-9B-exl3](https://hf.co/turboderp/Qwen3.5-9B-exl3)

Example yaml config (this can be supplied to vLLM via the `--config` argument):

## 8GiB+

Offloaded vision enabled. To enable MTP, uncomment the `speculative_config` line.

```yaml
model: 'turboderp/Qwen3.5-9B-exl3'
revision: '4.00bpw'
max_model_len: auto
max_num_seqs: 4
enable_auto_tool_choice: yes
tool_call_parser: qwen3_coder
reasoning_parser: qwen3
kv_cache_dtype: nvfp4
override_generation_config: '{ "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0 }'
cpu_offload_gb: 1
cpu_offload_params: visual
mm_processor_kwargs: '{"max_pixels": 1048576}' 
mm_processor_cache_gb: 1
#speculative_config: '{"method":"mtp","num_speculative_tokens":2,"revision":"4.00bpw"}'
```

## Benchmarks for Qwen3.5-9B

|Platform|Type|VRAM|Host RAM|KV|Req.|Prefill|Output|
|---|---|---|---|---|---|---|---|
|RTX 3060|4.00bpw|10.1 GiB|0.5 GiB|548K <small>*(5.0 GiB nvfp4)*</small>|1|2636 t/s|46 t/s <small>*(85% at 65K)*</small>|
|RTX 3060|4.00bpw|10.1 GiB|0.5 GiB|548K <small>*(5.0 GiB nvfp4)*</small>|4|2225 t/s|169 t/s |
|RTX 5060 Ti|4.00bpw|15.6 GiB|0.5 GiB|1026K <small>*(9.6 GiB nvfp4)*</small>|1|5081 t/s|68 t/s <small>*(91% at 65K)*</small>|
|RTX 5060 Ti|4.00bpw|15.6 GiB|0.5 GiB|1026K <small>*(9.6 GiB nvfp4)*</small>|4|4413 t/s|252 t/s |
|RTX 5070 Ti|4.00bpw|15.6 GiB|0.5 GiB|1013K <small>*(9.5 GiB nvfp4)*</small>|1|9700 t/s|105 t/s <small>*(92% at 65K)*</small>|
|RTX 5070 Ti|4.00bpw|15.6 GiB|0.5 GiB|1013K <small>*(9.5 GiB nvfp4)*</small>|4|8394 t/s|396 t/s |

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

The following cat was produced by `Qwen3.5-9B` at 4.00bpw on a RTX 5060 Ti in 19.42 seconds, using 1316 tokens (including thoughts, if any)

<img src="svgs/Qwen3.5-9B-4.00bpw_NVIDIA-GeForce-RTX-5060-Tix1_15.5G-cat.svg" alt="Draw a picture of a cute cat using SVG" width="25%">

The following cat was produced by `Qwen3.5-9B` at qwen/qwen3.5-9b via openrouter.ai in 1.42 seconds, using 724 tokens (including thoughts, if any)

<img src="svgs/Qwen3.5-9B-openrouter.ai-qwen-qwen3.5-9b-cat.svg" alt="Draw a picture of a cute cat using SVG" width="25%">
