"""Per-layer KV sensitivity: quantize one layer's K/V at a time, score teacher-forced damage.

One in-process vLLM engine with an unquantized cache. A pre-hook fake-quantizes
the chosen layer's K and V (post-RoPE) before attention, so the cache stores the
dequantized values and prefill attends over them -- the semantics of vLLM's
NVFP4 path, whose prefill reads the quantized cache. Prompts are niah_kv.py's
16-needle trials with the gold answer appended; per arm, the mean NLL change on
answer tokens and on context tokens against the unquantized arm, and the rate at
which the top-1 token differs from it.
Usage: layer_scan.py MODEL OUT.json [N_TRIALS] [CTX]
"""
import json
import os
import sys

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch  # noqa: E402

from needle_tf import trials  # noqa: E402
from nvfp4_scale import nvfp4  # noqa: E402

state = {"layer": None}


def hook(model):
    from vllm.model_executor.layers.attention.attention import Attention

    def pre(mod, args, kwargs):
        if state["layer"] not in (mod._scan_idx, "all"):
            return None
        a = list(args)
        hk, d = mod.num_kv_heads, mod.head_size
        for i, n in ((1, "key"), (2, "value")):
            x = kwargs[n] if n in kwargs else a[i]
            q = nvfp4(x.float().reshape(-1, hk, d), 1.0)[0].reshape(x.shape).to(x.dtype)
            if n in kwargs:
                kwargs[n] = q
            else:
                a[i] = q
        return tuple(a), kwargs

    n = 0
    for m in model.modules():
        if isinstance(m, Attention):
            m._scan_idx = n
            m.register_forward_pre_hook(pre, with_kwargs=True)
            n += 1
    return n


def main():
    model, outp = sys.argv[1], sys.argv[2]
    n_trials = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    ctx = int(sys.argv[4]) if len(sys.argv) > 4 else 8192
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, max_model_len=ctx + 512, gpu_memory_utilization=0.85,
              enforce_eager=True, enable_prefix_caching=False)
    n_layers = llm.apply_model(hook)[0]
    tok = llm.get_tokenizer()
    reqs, ans_pos = [], []
    for prompt, golds in trials(tok, n_trials, ctx):
        p = tok.encode(prompt)
        a = tok.encode(" " + ", ".join(golds))
        reqs.append({"prompt_token_ids": p + a})
        ans_pos.append(set(range(len(p), len(p) + len(a))))
    sp = SamplingParams(max_tokens=1, prompt_logprobs=1)

    def score():
        outs = llm.generate(reqs, sp, use_tqdm=False)
        res = []
        for o, req in zip(outs, reqs):
            ids = req["prompt_token_ids"]
            lp, top = [], []
            for i, d in enumerate(o.prompt_logprobs):
                if d is None:
                    lp.append(0.0)
                    top.append(-1)
                    continue
                lp.append(d[ids[i]].logprob)
                top.append(next(t for t, v in d.items() if v.rank == 1))
            res.append((lp, top))
        return res

    state["layer"] = None
    ref = score()
    rows = []
    # "rerun": unquantized again, the noise floor; "all": every layer, the ceiling.
    for L in ["rerun", "all"] + list(range(n_layers)):
        state["layer"] = None if L == "rerun" else L
        got = score()
        dn_a = dn_c = flips = n_a = n_c = 0
        for (rl, rt), (gl, gt), ap in zip(ref, got, ans_pos):
            for i in range(1, len(rl)):
                d = rl[i] - gl[i]  # NLL increase
                if i in ap:
                    dn_a += d
                    n_a += 1
                else:
                    dn_c += d
                    n_c += 1
                flips += rt[i] != gt[i]
        rows.append({"layer": L, "dnll_answer": dn_a / n_a, "dnll_context": dn_c / n_c,
                     "flip_rate": flips / (n_a + n_c)})
        r = rows[-1]
        print(f"{str(L):>4} dNLL answer {r['dnll_answer']:+.5f}  context {r['dnll_context']:+.5f}"
              f"  flips {r['flip_rate']:.4f}", flush=True)
    json.dump(rows, open(outp, "w"), indent=1)
    os._exit(0)


if __name__ == "__main__":
    main()
