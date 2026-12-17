"""NVFP4 KV quantization error at k_scale=1.0 vs calibrated, on real Qwen3-4B K/V.

Emulates csrc/nvfp4_kv_cache_kernels.cu: per 16-value block, SF = (vmax/q)/k_scale
rounded to E4M3, values scaled by 1/(SF*k_scale), rounded to E2M1, q in {6} or
{4,6} (4over6, lower block MSE wins). K is captured after k_norm and RoPE, as cached.
"""
import sys
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers.models.qwen3.modeling_qwen3 as mq

MODEL = "Qwen/Qwen3-4B"
GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def e2m1(x):
    g = GRID.to(x.device)
    mid = (g[1:] + g[:-1]) / 2
    idx = torch.bucketize(x.abs(), mid)
    return g[idx] * x.sign()


def quant(x, k_scale, q):
    b = x.float().reshape(*x.shape[:-1], -1, 16)
    vmax = b.abs().amax(-1, keepdim=True)
    sf = ((vmax / q) / k_scale).clamp(max=448).to(torch.float8_e4m3fn).float()
    inv = torch.where(sf != 0, 1.0 / (sf * k_scale), torch.zeros_like(sf))
    deq = e2m1((b * inv).clamp(-6, 6)) * sf * k_scale
    return deq, sf


def nvfp4(x, k_scale, four_over_six=False):
    d6, sf6 = quant(x, k_scale, 6.0)
    b = x.float().reshape(*x.shape[:-1], -1, 16)
    if four_over_six:
        d4, _ = quant(x, k_scale, 4.0)
        use4 = ((d4 - b) ** 2).sum(-1, keepdim=True) < ((d6 - b) ** 2).sum(-1, keepdim=True)
        d6 = torch.where(use4, d4, d6)
    return d6.reshape(x.shape), sf6


cap = {}


def capture(layers):
    orig = mq.apply_rotary_pos_emb

    def rope(q, k, cos, sin, *a, **kw):
        qe, ke = orig(q, k, cos, sin, *a, **kw)
        cap.setdefault("k", []).append(ke[0].transpose(0, 1).float().cpu())  # (T, Hk, D)
        return qe, ke

    mq.apply_rotary_pos_emb = rope
    for i, l in enumerate(layers):
        l.self_attn.v_proj.register_forward_hook(
            lambda m, inp, out: cap.setdefault("v", []).append(out[0].float().cpu())
        )


def kv_for(model, tok, text, n_tok):
    cap.clear()
    ids = tok(text, return_tensors="pt").input_ids[:, :n_tok].cuda()
    with torch.no_grad():
        model(ids)
    hk, d = model.config.num_key_value_heads, model.config.head_dim
    ks = cap["k"]
    vs = [v.reshape(v.shape[0], hk, d) for v in cap["v"]]
    return ks, vs


def main():
    n_tok = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    capture(model.model.layers)
    wiki = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")["text"]
    gsm = load_dataset("openai/gsm8k", "main", split="train")
    cal_text = "".join(wiki[:4000])
    eval_text = "".join(f"Question: {r['question']}\nAnswer: {r['answer']}\n\n" for r in gsm.select(range(200)))
    cal_k, cal_v = kv_for(model, tok, cal_text, n_tok)
    ev_k, ev_v = kv_for(model, tok, eval_text, n_tok)
    print(f"tokens/prompt {n_tok}; calibrated scale = per-layer amax(cal) / (6*448)")
    print(f"{'L':>3} {'kind':4} {'amax':>8} {'p50 blk':>8} | {'relMSE s=1':>10} {'cal':>9} {'4/6 s=1':>9} {'4/6 cal':>9} | {'SF<2^-6':>8} {'SF=0':>7}")
    tot = {}
    for L in range(len(ev_k)):
        for kind, cal, ev in (("K", cal_k[L], ev_k[L]), ("V", cal_v[L], ev_v[L])):
            cs = cal.abs().max().item() / (6 * 448)
            sig = (ev ** 2).sum()
            row = []
            for s, f46 in ((1.0, False), (cs, False), (1.0, True), (cs, True)):
                d, sf = nvfp4(ev, s, f46)
                row.append((((d - ev) ** 2).sum() / sig).item())
                if s == 1.0 and not f46:
                    sub = (sf < 2 ** -6).float().mean().item()
                    zero = (sf == 0).float().mean().item()
            for i, r in enumerate(row):
                tot.setdefault((kind, i), []).append(r)
            blk = ev.reshape(-1, 16).abs().amax(-1).median().item()
            print(f"{L:3} {kind:4} {ev.abs().max().item():8.2f} {blk:8.3f} | "
                  + " ".join(f"{r:9.2e}" for r in row) + f" | {sub:8.1%} {zero:7.1%}")
    for kind in ("K", "V"):
        m = [sum(tot[(kind, i)]) / len(tot[(kind, i)]) for i in range(4)]
        print(f"mean {kind}: s=1 {m[0]:.3e}  cal {m[1]:.3e}  4/6 s=1 {m[2]:.3e}  4/6 cal {m[3]:.3e}")


if __name__ == "__main__":
    main()
