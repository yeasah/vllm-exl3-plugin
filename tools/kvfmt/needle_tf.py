"""Teacher-forced needle retrieval with K/V quantized in every layer, as decode reads them.

Prompts are niah_kv.py's (16 same-key needles, same seed and haystack); the gold
answer is appended and scored. Each arm quantizes K (post-RoPE) and V in place
before attention, in all layers except its native ones.
Usage: needle_tf.py N_TRIALS CTX
"""
import random
import sys

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers.models.qwen3.modeling_qwen3 as mq

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from niah_kv import KEYS, NEEDLE, QUESTION_SAME  # noqa: E402
from nvfp4_attn import fp8, tq_roundtrip  # noqa: E402
from nvfp4_scale import nvfp4  # noqa: E402

MODEL = "Qwen/Qwen3-4B"
PROT = {0, 1, 34, 35}


def kq(k):  # (1, Hk, T, D) -> (T, Hk, D)
    return k[0].transpose(0, 1).float()


def back(x, like):
    return x.transpose(0, 1)[None].to(like.dtype)


ARMS = {
    "bf16": None,
    "fp8": (lambda k, v: (fp8(k), fp8(v)), set()),
    "tq4 (prot)": (lambda k, v: tq_roundtrip(k, v), PROT),
    "nvfp4": (lambda k, v: (nvfp4(k, 1.0)[0], nvfp4(v, 1.0)[0]), set()),
    "nvfp4 (prot)": (lambda k, v: (nvfp4(k, 1.0)[0], nvfp4(v, 1.0)[0]), PROT),
    "SABOTAGE K": (lambda k, v: (torch.randn_like(k) * k.std(), v), set()),
}
state = {"arm": None, "layer": 0}


def install(model):
    orig_attn = mq.eager_attention_forward if hasattr(mq, "eager_attention_forward") else None
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def wrapped(module, query, key, value, *a, **kw):
        L = module.layer_idx
        arm = ARMS[state["arm"]]
        if arm is not None and L not in arm[1]:
            k2, v2 = arm[0](kq(key), kq(value))
            key, value = back(k2, key), back(v2, value)
        return sdpa(module, query, key, value, *a, **kw)

    ALL_ATTENTION_FUNCTIONS["needle_tf"] = wrapped
    model.config._attn_implementation = "needle_tf"
    for layer in model.model.layers:
        layer.self_attn.config._attn_implementation = "needle_tf"


def trials(tok, n, ctx, k=16):
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    hay, i = "", 0
    while len(hay) < (ctx + 2000) * 4:
        hay += ds[i]["text"]
        i += 1
    hay_ids = tok.encode(hay)[:ctx]
    rng = random.Random(20260830)
    for _ in range(n):
        one = rng.choice(KEYS)
        picks = sorted((rng.random(), rng.randrange(100000, 999999), key) for key in [one] * k)
        text, prev = "", 0
        for depth, value, key in picks:
            cut = int(depth * len(hay_ids))
            text += tok.decode(hay_ids[prev:cut]) + "\n" + NEEDLE.format(key=key, value=value) + "\n"
            prev = cut
        text += tok.decode(hay_ids[prev:])
        yield text + QUESTION_SAME.format(k=k, key=one), [str(v) for _, v, _ in picks]


def main():
    n, ctx = int(sys.argv[1]), int(sys.argv[2])
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda().eval()
    install(model)
    res = {a: {"nll": 0.0, "tok": 0, "ok": 0, "vals": []} for a in ARMS}
    for t, (prompt, golds) in enumerate(trials(tok, n, ctx)):
        p_ids = tok.encode(prompt)
        ans, spans = [], []
        for j, g in enumerate(golds):
            piece = tok.encode((" " if j == 0 else ", ") + g)
            # The digits' tokens, excluding the leading separator token(s).
            start = len(p_ids) + len(ans)
            ans += piece
            spans.append([i for i in range(start, start + len(piece))
                          if tok.decode([ (p_ids + ans)[i] ]).strip(" ,")])
        ids = torch.tensor([p_ids + ans], device="cuda")
        for a in ARMS:
            state["arm"] = a
            with torch.no_grad():
                keep = len(ans) + 1
                logits = model(ids, logits_to_keep=keep).logits[0].float()
            lp = logits.log_softmax(-1)
            off = ids.shape[1] - keep  # logits row r predicts token off + r + 1
            for sp in spans:
                tgt = ids[0, sp]
                rows = [i - 1 - off for i in sp]
                pred = logits[rows].argmax(-1)
                res[a]["nll"] -= lp[rows, tgt].sum().item()
                res[a]["tok"] += len(sp)
                ok = bool((pred == tgt).all())
                res[a]["ok"] += ok
                res[a]["vals"].append(ok)
        print(f"trial {t}: " + "  ".join(f"{a} {res[a]['ok']}" for a in ARMS), flush=True)
    ref = res["bf16"]["vals"]
    print(f"\n{'arm':14} {'nll/tok':>8} {'values ok':>10} {'vs bf16 lost/gained':>20}")
    for a, r in res.items():
        lost = sum(1 for x, y in zip(ref, r["vals"]) if x and not y)
        gain = sum(1 for x, y in zip(ref, r["vals"]) if y and not x)
        print(f"{a:14} {r['nll']/r['tok']:8.4f} {r['ok']:5}/{len(r['vals']):<4} {lost:10}/{gain}")


if __name__ == "__main__":
    main()
