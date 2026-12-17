"""Free-generation needle probe with emulated KV formats, pairing with niah_kv.py's items.

Same prompts, decoding and scoring as niah_kv.py (16 same-key needles, greedy,
raw prompt, value-in-output per needle). Each arm quantizes K (post-RoPE) and V
in the layers it covers, either everywhere (prefill attends over quantized K/V,
as vLLM's FlashInfer nvfp4 path does) or at decode only (prefill attends over
fresh bf16, as TurboQuant's first prefill chunk does). Quantization is per
token, so re-quantizing the whole bf16 cache each step equals a quantized cache.
Usage: needle_gen.py OUT.json N_TRIALS CTX ARM [ARM...]
"""
import json
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from needle_tf import PROT, back, kq, trials
from nvfp4_attn import fp8, tq_roundtrip
from nvfp4_scale import nvfp4

MODEL = "Qwen/Qwen3-4B"
FMT = {
    "fp8": lambda k, v: (fp8(k), fp8(v)),
    "tq4": lambda k, v: tq_roundtrip(k, v),
    "nvfp4": lambda k, v: (nvfp4(k, 1.0)[0], nvfp4(v, 1.0)[0]),
}
# name: (format, native layers, decode_only)
ARMS = {
    "bf16": None,
    "tq4_dec_prot": ("tq4", PROT, True),
    "tq4_all_prot": ("tq4", PROT, False),
    "nvfp4_all": ("nvfp4", set(), False),
    "nvfp4_dec": ("nvfp4", set(), True),
    "fp8_all": ("fp8", set(), False),
}
state = {"arm": None}


def install(model):
    sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def wrapped(module, query, key, value, *a, **kw):
        arm = ARMS[state["arm"]]
        if arm is not None:
            fmt, native, dec_only = arm
            if module.layer_idx not in native and not (dec_only and query.shape[2] > 1):
                k2, v2 = FMT[fmt](kq(key), kq(value))
                key, value = back(k2, key), back(v2, value)
        return sdpa(module, query, key, value, *a, **kw)

    ALL_ATTENTION_FUNCTIONS["needle_gen"] = wrapped
    model.config._attn_implementation = "needle_gen"


def main():
    outp, n, ctx, arms = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda().eval()
    install(model)
    data = list(trials(tok, n, ctx))
    res = {}
    for a in arms:
        state["arm"] = a
        items, outs = [], []
        for t, (prompt, golds) in enumerate(data):
            ids = tok(prompt, return_tensors="pt").input_ids.cuda()
            with torch.no_grad():
                g = model.generate(ids, max_new_tokens=16 * 16 + 64, do_sample=False,
                                   stop_strings=["\n\n", "\nThe special magic"], tokenizer=tok,
                                   temperature=None, top_p=None, top_k=None)
            text = tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True)
            outs.append(text)
            items += [int(x in text) for x in golds]
        res[a] = {"items": items, "acc": sum(items) / len(items), "outs": outs}
        print(f"{a}: {sum(items)}/{len(items)}", flush=True)
        json.dump(res, open(outp, "w"))


if __name__ == "__main__":
    main()
