# [openbmb/MiniCPM5-2B](https://hf.co/openbmb/MiniCPM5-2B)

A small, but reasonably capable model. No vision.

The KV cache requires 42KiB/token unquantized, and at the maximum model length (256K) this will require 5.25GiB unquantized, 2.63GiB for a `kv_cache_dtype` of `fp8`, or 1.54GiB for `turboquant_4bit_nc` or `nvfp4`

Available EXL3 quants include [yeasah/MiniCPM5-2B-exl3](https://hf.co/yeasah/MiniCPM5-2B-exl3)

## 4GiB+

Example yaml config (this can be supplied to vLLM via the `--config` argument):

```yaml
model: 'yeasah/MiniCPM5-2B-exl3'
revision: '4.00bpw'
max_model_len: auto
max_num_seqs: 4
enable_auto_tool_choice: yes
tool_call_parser: minicpm5
kv_cache_dtype: 'fp8'
```

## Benchmarks for MiniCPM5-2B

|Platform|Type|VRAM|Host RAM|KV|Req.|Prefill|Output|
|---|---|---|---|---|---|---|---|
|GTX 1650|4.00bpw|3.2 GiB|0.1 GiB|34K <small>*(1.4 GiB auto)*</small>|1|151 t/s|8 t/s <small>*(58% at 34K)*</small>|
|GTX 1650|4.00bpw|3.2 GiB|0.1 GiB|34K <small>*(1.4 GiB auto)*</small>|4|88 t/s|28 t/s |
|RTX 3060|4.00bpw|10.1 GiB|0.1 GiB|704K <small>*(8.1 GiB nvfp4)*</small>|1|6522 t/s|83 t/s <small>*(83% at 65K)*</small>|
|RTX 3060|4.00bpw|10.1 GiB|0.1 GiB|704K <small>*(8.1 GiB nvfp4)*</small>|4|4960 t/s|324 t/s |
|RTX 5060 Ti|4.00bpw|15.5 GiB|0.1 GiB|620K <small>*(12.7 GiB fp8)*</small>|1|14016 t/s|163 t/s <small>*(65% at 65K)*</small>|
|RTX 5060 Ti|4.00bpw|15.5 GiB|0.1 GiB|620K <small>*(12.7 GiB fp8)*</small>|4|10890 t/s|508 t/s |
|RTX 5070 Ti|4.00bpw|15.5 GiB|0.1 GiB|616K <small>*(12.6 GiB fp8)*</small>|1|25341 t/s|198 t/s <small>*(75% at 65K)*</small>|
|RTX 5070 Ti|4.00bpw|15.5 GiB|0.1 GiB|616K <small>*(12.6 GiB fp8)*</small>|4|19993 t/s|630 t/s |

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

The following cat was produced by `MiniCPM5-2B` at 4.00bpw on a RTX 5060 Ti in 20.73 seconds, using 3351 tokens (including thoughts, if any)

<img src="svgs/MiniCPM5-2B-4.00bpw_NVIDIA-GeForce-RTX-5060-Tix1_15.5G-cat.svg" alt="Draw a picture of a cute cat using SVG" width="25%">
