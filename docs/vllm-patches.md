# vLLM patches: what is vital, what is optimization

*Policy adopted at the v0.34 bump (2026-11-21).*

The plugin runs on our vLLM fork (`deps/vllm`, branch `appliance/v<version>`), and that stays the recommended setup:
the fork is the version the plugin has been tested against, and it carries the optimizations below. But the plugin
should also run on a **stock vLLM of a compatible version**, for anyone who does not want to trust or use the fork.
So the patches split into two kinds, by what happens without them.

**Vital: the plugin cannot load or serve correctly without it.** That includes model-specific fixes, and silently
wrong output counts the same as a failed load. Vital patches live in the plugin, as monkeypatches
(`vllm_exl3_plugin/stock_compat.py`, and the graph default in `plugin.py`), never in the fork. Each one is scoped to
EXL3 -- an EXL3 parameter, or a model built under an EXL3 config -- so stock vLLM's behaviour is untouched for
everything else, and each is harmless where vLLM already does the right thing. That makes the patch independent of
whether the fork, stock vLLM, or a future upstream with the fix is underneath. The generic forms these replace are in
the git history of the fork's branches, if vLLM ever becomes a place to send them.

**Optimization: everything else.** VRAM work above all, non-essential fixes, behaviour improvements. These live in
the fork. A stock vLLM serves EXL3 without them, worse.

## Vital, as of v0.35

| patch | what fails without it | where |
|---|---|---|
| an embedding built without `quant_config` takes the EXL3 config it is built under | a quantized embedding is unreachable on most model files (they never pass it): a load error for blockq, a silently dense embedding beside a quantized head on a tied model | `stock_compat._embedding_quant_config_default` (fork `be1219d32`) |
| a fused QKV / gate_up tensor reaches an EXL3 parameter whole, with its shard id | the merged and QKV loaders hand a fused tensor whole only to vLLM's own two parameter types; Qwen3.5 EXL3 checkpoints do not load | `stock_compat._fused_shard_loading` (fork `00896553c`) |
| an EXL3 parameter in a `ReplicatedLinear` loads whole through its own row loader | `ReplicatedLinear` has no v2 loader; quantized models through the Transformers backend do not load | `stock_compat._replicated_linear_loading` (fork `bacb74d98`) |
| a Transformers-backend model's `output_multiplier` folded into the soft cap (MuseGlimmer) | every logprob, temperature-sampled choice and, through bf16 rounding near the cap's saturation, greedy output wrong: 28 of 106 argmaxes flipped on the bench's Muse backend entry; turboderp's Muse checkpoints quantize the vision adapter, which the native implementation builds as `nn.Linear`, so the backend is their only path | `stock_compat._transformers_logit_multiplier` (fork `40fb01056`); **stands down on v0.35**, which runs the model's own output head (#61276) and applies the multiplier itself -- folding it in as well applied it twice (KL 1.5 on the bench's Muse entry, 0.004 with the patch standing down) |
| Spark-X2.6 (`Spark2_5ForCausalLM`, served by its maker's out-of-tree `vllm-spark2-5-plugin`): an EXL3 checkpoint's split `q_proj`/`k_proj`/`v_proj` mapped by shard id onto the plugin's fused `q_k_v_proj` | exllamav3 stores the q/k/v it split from the fused projection, and the plugin's loader maps only gate/up: `UnstableLlama/Spark-X2.6-4B-exl3` does not load. With it, 2.00bpw agrees with the bf16 reference on 75.8% of teacher-forced tokens (chat-formatted, 640 tokens) | `stock_compat._spark_exl3_names`, only when that plugin is installed and the model is built under an EXL3 config |
| vLLM's LoRA wrappers find an EXL3 layer's device, and the head's dtype, without `.weight`; vLLM's MoE LoRA classes decline EXL3 routed experts, and an adapter with routed-expert weights is refused at `add_adapter` | `--enable-lora` cannot start on any EXL3 model: `_get_lora_device` raises `Unsupported base layer` on `exl3_trellis_<n>`, and the embedding wrapper (built for `embed_tokens` whatever the adapter targets) and the head's logits wrapper read `.weight` directly. On an EXL3 MoE model vLLM wraps every MoE layer, which needs a modular kernel `exl3_mgemm` is not; declined but unguarded, an adapter's expert weights would load and be dropped silently | `stock_compat._lora_on_exl3`, `stock_compat._lora_moe_on_exl3`; docs/lora.md |
| an EXL3 Qwen4 MoE checkpoint that cannot supply Qwen's native chat encoder renders with its Jinja chat template (`tokenizer_mode` `qwen4` -> `hf`, only under `auto`) | vLLM picks `tokenizer_mode="qwen4"` for every `Qwen4MoeForConditionalGeneration`, which refuses any tokenizer without Qwen's remote-code `apply_chat_template`; turboderp's quants ship the compatibility `tokenizer_config.json` (no `auto_map`), so every chat request failed. Qwen notes the template can differ from the native encoding at the token level | `stock_compat._qwen4_tokenizer_mode` |
| an EXL3 checkpoint with no index loads only `model.safetensors` / `model-NNNNN-of-NNNNN.safetensors`, not exllamav3's other safetensors files (`cal_trace.safetensors`, `ngram_embedding.safetensors`, `mtpN.safetensors`) | without an index vLLM loads every `*.safetensors`; turboderp's Qwen3.8-27B SCP_2.20bpw failed with "no module or parameter named 'input_ids'" (its calibration trace), and a small enough Qwen4/HY4 quant would feed its n-gram table in as weights | `stock_compat._exl3_sidecar_safetensors` |
| padding rows' expert id -1 becomes expert 0 at weight 0 at the MoE op's entry (`ops._skip_padding_rows`) | v0.34 routers mark CUDA-graph, DP and dummy padding rows with expert id -1 (`VLLM_MOE_SKIP_PADDING`, on by default): the grouped path's bincount raised (Qwen3.5-35B-A3B at TP=2 could not start), the per-row kernels read the pointer tables out of bounds, and the expert cache counted them as the last expert | `vllm_exl3_plugin/ops.py`, not a patch to vLLM: the op adapts to the new contract |
| refuse to serve when expandable segments are on, torch lacks the #196258 fix and the process holds torch memory on two or more devices; checked after load and after warmup | PyTorch #196258: under expandable segments a freed page is unmapped on every device but only the current one is synchronized, so a kernel queued on another GPU writes into memory that is gone or remapped -- Xid 31, or silent corruption. vLLM's workers are one device each (measured at TP=2), so this checks an invariant; it is vital because nothing else stands between a broken one and corrupt output | `vllm_exl3_plugin/allocator_safety.py`, not a patch: a check in the plugin's load and warmup hooks |

Since v0.35 the branch also carries six upstream backports from after the tag (HY4 Flash capability 12, Qwen4 MoE); they are not patches of ours and go at the v0.36 rebase ([patches.md](../patches.md), "Backports").

Retired at v0.34: the Muse Glimmer vendored vision config (`1f3b03290`; upstream deleted the config, #60823).

Retired 2026-11-22: full decode graphs by default for EXL3 models with GDN layers (`plugin._patch_gdn_graph_default`).
Breakable capture failed for them because of the plugin's own stream guard, not vLLM (docs/upstream.md, "CUDA graphs
under breakable capture"); with that fixed, vLLM's breakable default stands.

## Optimization, carried on `appliance/v0.35.0`

- `gpu_memory_utilization` below 1.0 is a hard cap on what the process holds (`6089ff6ee`): pre-snapshot memory charged through NVML per-PID, torch capped at the budget from worker init and after sizing. An optimization by the policy's test -- the plugin serves without it -- but the appliance depends on it for shared cards and fractional splits ([memory-accounting.md](memory-accounting.md), "The budget is a hard cap").

- TurboQuant: `boundary:N` in `--kv-cache-dtype-skip-layers`; dtype conversion inside the continuation-prefill copy;
  slabbed continuation prefill (its invariant test, the slab dequant, the slabbing).
- The workspace floor (a discarded profiling phase no longer sets it; V2 runner only now).
- Vision towers: chunked MLP over tokens; no q/k/v copy in Qwen2.5-VL's attention preamble (GLM-4.1V's is upstream's
  own rework now).
- Checkpoint download progress in `weight_utils`.

- TurboQuant with a full-attention skip layer: `unify` scales a padded spec's pad with its block (`4d3b2c78`). What is
  left of `045b18123`; v0.34 fixed its load-bearing half (the primary page priced through the first layer's backend)
  itself, and `unify` now pads a non-divisible attention page directly.
- The extensible KV cache's margin floor scales with the device on CUDA (`78104318`): 2% of its memory between 256 MiB
  and upstream's 1 GiB, the non-torch share at most half of it; `VLLM_KV_CACHE_MARGIN_FLOOR_MB` overrides. On a 16 GiB
  card the flat 1 GiB went unused (Qwen3.8-27B 3.00bpw TurboQuant, a 260K-token prompt grew torch 0.16 GiB, inside the
  measured reserve; nothing outside torch grew).
- The extensible KV cache's margin goes on the allocated peak only; torch's reservation growth is kept at 1.1 x its
  measurement plus the non-torch share (`6b2557b4`). Qwen3.6-35B-A3B at 256K on 16 GiB: 3.69 GiB kept became 2.48.
  The measurements are in [memory-accounting.md](memory-accounting.md), "The extensible KV cache's margin".
- Expandable segments on by default where torch carries the PyTorch #196258 fix (the stamp `tools/torch-c10cuda-fix.sh`
  leaves), there is no tensor parallelism or the GPUs have no peer access (`f6f5443b`, `05344f95f`), and the host is not WSL
  (WDDM fails their mapping with "device not ready" on some models: gemma-4-12B on a 3060 never loaded); an explicit setting
  stands. Under TP with peer access they stay off because custom all-reduce cannot IPC-export expandable segments
  ([tensor-parallel.md](tensor-parallel.md)); without it (most consumer cards, where custom all-reduce is disabled anyway)
  they go on: Qwen3.6-35B-A3B 6.00bpw at TP=2 on 2x 5060 Ti, reservation growth 0.30 -> 0.16 GiB a rank. Qwen3.6 at 256K
  (TP=1) then keeps 1.51 GiB.

Not carried: backend workspace declarations (`82853c68e`, `abab1caed`). With the extensible KV cache on, the v0.34
default, the workspace is measured; they would matter only with it off, where the 27B TurboQuant config sizes 0.13 GiB
past what 0.32 did and runs out mid-prefill. Revisit if extensible-off ever needs to be a supported path.

## Checking it

A stock vLLM of the fork's version, in its own venv: the plugin's tests and the bench gate's fast tier. Tests that use
a fork-only optimization (TurboQuant's slabbing, `boundary:N`) skip on stock.
