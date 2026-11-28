# [meta-models/Muse-Glimmer-30B](https://hf.co/meta-models/Muse-Glimmer-30B)

Meta's 30B dense model. Extremely efficient KV, but ironically only trained for 128K of it. It does, however, allow for much greater KV concurrency in vLLM. Reasoning and tool calling are supported by the `muse_glimmer` parsers.

The KV cache requires 14.8KiB/token unquantized, and at the maximum model length (128K) this will require 1.85GiB unquantized, 0.93GiB for a `kv_cache_dtype` of `fp8`, or 0.54GiB for `turboquant_4bit_nc` or `nvfp4`

NOTE: Currently multi-GPU use (tensor-parallel-size > 1) is not possible on this model.

Available EXL3 quants include [yeasah/Muse-Glimmer-30B-exl3](https://hf.co/yeasah/Muse-Glimmer-30B-exl3) and [turboderp/Muse-Glimmer-30B-exl3](https://hf.co/turboderp/Muse-Glimmer-30B-exl3)

Note that turboderp uses a quantized vision tower, which saves RAM, but may have a vision quality impact.

Example yaml config (this can be supplied to vLLM via the `--config` argument):

## 16GiB

No vision.

```yaml
model: 'yeasah/Muse-Glimmer-30B-exl3'
revision: '3.00bpw-H5'
max_model_len: auto
max_num_seqs: 4
enable_auto_tool_choice: yes
tool_call_parser: muse_glimmer
reasoning_parser: muse_glimmer
kv_cache_dtype: nvfp4
language_model_only: yes
```

## 24GiB+

Offloaded vision, 4bpw.

```yaml
model: 'yeasah/Muse-Glimmer-30B-exl3'
revision: '4.00bpw'
max_model_len: auto
max_num_seqs: 4
enable_auto_tool_choice: yes
tool_call_parser: muse_glimmer
reasoning_parser: muse_glimmer
kv_cache_dtype: nvfp4
cpu_offload_gb: 4
cpu_offload_params: visual
mm_processor_cache_gb: 1
#speculative-config '{"method": "dflash", "model": "turboderp/Muse-Glimmer-30B-assistant-exl3", "revision": "4.00bpw", "num_speculative_tokens": 15}'
```

## Benchmarks for Muse-Glimmer-30B

|Platform|Type|VRAM|Host RAM|KV|Req.|Prefill|Output|
|---|---|---|---|---|---|---|---|
|RTX 5060 Ti|3.00bpw-H5|15.6 GiB|0.7 GiB|971K <small>*(4.0 GiB nvfp4)*</small>|1|1572 t/s|29 t/s <small>*(98% at 65K)*</small>|
|RTX 5060 Ti|3.00bpw-H5|15.6 GiB|0.7 GiB|971K <small>*(4.0 GiB nvfp4)*</small>|4|1398 t/s|87 t/s |
|RTX 5070 Ti|3.00bpw-H5|15.6 GiB|0.7 GiB|940K <small>*(3.8 GiB nvfp4)*</small>|1|3057 t/s|49 t/s <small>*(98% at 65K)*</small>|
|RTX 5070 Ti|3.00bpw-H5|15.6 GiB|0.7 GiB|940K <small>*(3.8 GiB nvfp4)*</small>|4|2724 t/s|146 t/s |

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

The following cat was produced by `Muse-Glimmer-30B` at 3.00bpw-H5 on a RTX 5060 Ti in 63.54 seconds, using 1855 tokens (including thoughts, if any)

<img src="svgs/Muse-Glimmer-30B-3.00bpw-H5_NVIDIA-GeForce-RTX-5060-Tix1_15.5G-cat.svg" alt="Draw a picture of a cute cat using SVG" width="25%">

The following cat was produced by `Muse-Glimmer-30B` at meta/muse-glimmer-30b via openrouter.ai in 10.27 seconds, using 1136 tokens (including thoughts, if any)

<img src="svgs/Muse-Glimmer-30B-openrouter.ai-meta-muse-glimmer-30b-cat.svg" alt="Draw a picture of a cute cat using SVG" width="25%">
