"""Per-layer K/V statistics and NVFP4 error, captured from vLLM as served.

Hooks every Attention layer's inputs (Q/K/V after RoPE, what the cache stores)
during one prefill, in-process, with an unquantized cache; then per layer: K and
V range, how much one block's max dominates (amax over median block max), and
NVFP4's relative error on K, V, and the attention output of the last NQ queries.
Usage: layer_stats.py MODEL OUT.json [N_TOKENS]
"""
import json
import os
import sys

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch  # noqa: E402

from nvfp4_attn import attend  # noqa: E402
from nvfp4_scale import nvfp4  # noqa: E402

NQ = 256
cap = {"on": False, "layers": []}


def hook(model):
    from vllm.model_executor.layers.attention.attention import Attention

    def pre(mod, args, kwargs):
        if cap["on"]:
            q, k, v = (kwargs.get(n, a) for n, a in zip(("query", "key", "value"), args))
            cap["layers"].append((mod.layer_name, q.detach().to("cpu", torch.bfloat16),
                                  k.detach().to("cpu", torch.bfloat16),
                                  v.detach().to("cpu", torch.bfloat16),
                                  mod.num_heads, mod.num_kv_heads, mod.head_size))

    n = 0
    for m in model.modules():
        if isinstance(m, Attention):
            m.register_forward_pre_hook(pre, with_kwargs=True)
            n += 1
    return n


def main():
    model, outp = sys.argv[1], sys.argv[2]
    n_tok = int(sys.argv[3]) if len(sys.argv) > 3 else 4096
    from datasets import load_dataset
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, max_model_len=n_tok + 64, gpu_memory_utilization=0.85,
              enforce_eager=True, enable_prefix_caching=False,
              max_num_batched_tokens=n_tok + 64)
    print("hooked", llm.apply_model(hook), flush=True)
    tok = llm.get_tokenizer()
    wiki = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")["text"]
    ids = tok.encode("".join(wiki[:4000]))[:n_tok]
    cap["on"] = True
    llm.generate([{"prompt_token_ids": ids}], SamplingParams(max_tokens=1), use_tqdm=False)
    cap["on"] = False

    rows = []
    for i, (name, q, k, v, hq, hk, d) in enumerate(cap["layers"][: len(cap["layers"])]):
        q = q.cuda().float().reshape(-1, hq, d)
        k = k.cuda().float().reshape(-1, hk, d)
        v = v.cuda().float().reshape(-1, hk, d)
        row = {"layer": i, "name": name}
        for kind, x in (("k", k), ("v", v)):
            blk = x.reshape(-1, 16).abs().amax(-1)
            dq = nvfp4(x, 1.0)[0]
            row |= {f"{kind}_amax": x.abs().max().item(),
                    f"{kind}_blk_p50": blk.median().item(),
                    f"{kind}_dominance": (x.abs().max() / blk.median()).item(),
                    f"{kind}_relmse": (((dq - x) ** 2).sum() / (x ** 2).sum()).item()}
        ref = attend(q, k, v, NQ)
        o = attend(q, nvfp4(k, 1.0)[0], nvfp4(v, 1.0)[0], NQ)
        row["attn_err"] = ((o - ref).norm() / ref.norm()).item()
        rows.append(row)
    json.dump(rows, open(outp, "w"), indent=1)
    print(f"{'L':>3} {'K amax':>8} {'K dom':>7} {'K mse':>9} {'V amax':>8} {'V dom':>7} {'V mse':>9} {'attn err':>9}")
    for r in rows:
        print(f"{r['layer']:3} {r['k_amax']:8.1f} {r['k_dominance']:7.1f} {r['k_relmse']:9.2e} "
              f"{r['v_amax']:8.2f} {r['v_dominance']:7.1f} {r['v_relmse']:9.2e} {r['attn_err']:9.3f}")
    os._exit(0)


if __name__ == "__main__":
    main()
