"""Attention-output error of KV formats on real Qwen3-4B Q/K/V (post-RoPE, as cached).

Does Hadamard rotation (TurboQuant's trick, UltraQuant's) close NVFP4's gap?
The last NQ positions attend causally over the whole prompt; error is
||o_q - o|| / ||o|| per layer, against bf16 K/V. Rotation: random-sign Hadamard
on the head dim, applied to Q, K and V and undone on the output (orthogonal, so
exact attention is unchanged).
"""
import sys
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers.models.qwen3.modeling_qwen3 as mq

from nvfp4_scale import nvfp4

MODEL = "Qwen/Qwen3-4B"
cap = {}


def install(layers):
    orig = mq.apply_rotary_pos_emb

    def rope(q, k, cos, sin, *a, **kw):
        qe, ke = orig(q, k, cos, sin, *a, **kw)
        cap.setdefault("q", []).append(qe[0].transpose(0, 1).float())  # (T, Hq, D)
        cap.setdefault("k", []).append(ke[0].transpose(0, 1).float())
        return qe, ke

    mq.apply_rotary_pos_emb = rope
    for l in layers:
        l.self_attn.v_proj.register_forward_hook(
            lambda m, i, o: cap.setdefault("v", []).append(o[0].float()))


def hadamard(d, dev):
    h = torch.ones(1, 1, device=dev)
    while h.shape[0] < d:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    g = torch.Generator().manual_seed(0)
    signs = (torch.randint(0, 2, (d,), generator=g) * 2 - 1).float().to(dev)
    return (h / d ** 0.5) * signs  # orthogonal


def fp8(x, s=1.0):
    return (x / s).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s


def tq_roundtrip(k, v, preset="turboquant_4bit_nc", bs=16):
    """Store into a real TurboQuant cache and read it back, with vLLM's kernels."""
    import math
    from vllm.model_executor.layers.quantization.turboquant.centroids import get_centroids
    from vllm.model_executor.layers.quantization.turboquant.config import TurboQuantConfig
    from vllm.triton_utils import triton
    from vllm.v1.attention.backends.turboquant_attn import _build_hadamard
    from vllm.v1.attention.ops.triton_turboquant_decode import _tq_full_dequant_kv, _use_fp8_e4b15
    from vllm.v1.attention.ops.triton_turboquant_store import triton_turboquant_store
    T, hk, d = k.shape
    cfg = TurboQuantConfig.from_cache_dtype(preset, d)
    H = _build_hadamard(d, "cuda")
    c = get_centroids(d, cfg.centroid_bits).cuda().float()
    mid = (c.sort()[0][:-1] + c.sort()[0][1:]) / 2
    nb = (T + bs - 1) // bs
    cache = torch.zeros(nb, bs, hk, cfg.slot_size_aligned, dtype=torch.uint8, device="cuda")
    slots = torch.arange(T, dtype=torch.int32, device="cuda")
    kb, vb = k.to(torch.bfloat16).contiguous(), v.to(torch.bfloat16).contiguous()
    triton_turboquant_store(kb, vb, cache, slots, H, mid, mse_bits=cfg.key_mse_bits,
                            key_packed_size=cfg.key_packed_size,
                            value_quant_bits=cfg.effective_value_quant_bits, key_fp8=cfg.key_fp8)
    bt = torch.arange(nb, dtype=torch.int32, device="cuda")[None]
    ko = torch.empty(1, hk, T, d, dtype=torch.float16, device="cuda")
    vo = torch.empty_like(ko)
    mse_bytes = d if cfg.key_fp8 else math.ceil(d * cfg.key_mse_bits / 8)
    _tq_full_dequant_kv[(T, hk)](
        cache, bt, c, ko, vo, ko.stride(0), ko.stride(1), ko.stride(2),
        vo.stride(0), vo.stride(1), vo.stride(2),
        cache.stride(0), cache.stride(1), cache.stride(2), bt.stride(0),
        HEAD_DIM=d, BLOCK_SIZE=bs, NUM_KV_HEADS=hk, MSE_BYTES=mse_bytes,
        KPS=cfg.key_packed_size, VQB=cfg.effective_value_quant_bits,
        VAL_DATA_BYTES=math.ceil(d * cfg.effective_value_quant_bits / 8),
        MSE_BITS=cfg.key_mse_bits, KEY_FP8=1 if cfg.key_fp8 else 0,
        BLOCK_D=triton.next_power_of_2(d), NORM_CORRECTION=1 if cfg.norm_correction else 0,
        FP8_E4B15=_use_fp8_e4b15(0), POS_OFFSET=0, num_warps=4)
    kq = (ko[0].float().transpose(0, 1) @ H) if not cfg.key_fp8 else ko[0].float().transpose(0, 1)
    return kq, vo[0].float().transpose(0, 1)


def attend(q, k, v, nq):
    T, hq, d = q.shape
    g = hq // k.shape[1]
    k = k.repeat_interleave(g, 1)
    v = v.repeat_interleave(g, 1)
    qs = q[-nq:].transpose(0, 1)  # (Hq, nq, D)
    s = qs @ k.permute(1, 2, 0) / d ** 0.5  # (Hq, nq, T)
    pos = torch.arange(T, device=q.device)
    mask = pos[None, :] <= (T - nq + torch.arange(nq, device=q.device))[:, None]
    s = s.masked_fill(~mask, float("-inf"))
    return (s.softmax(-1) @ v.transpose(0, 1)).transpose(0, 1)  # (nq, Hq, D)


def main():
    n_tok = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
    nq = 256
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    install(model.model.layers)
    wiki = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")["text"]
    ids = tok("".join(wiki[:4000]), return_tensors="pt").input_ids[:, :n_tok].cuda()
    with torch.no_grad():
        model(ids)
    hk, d = model.config.num_key_value_heads, model.config.head_dim
    H = hadamard(d, "cuda")
    arms = {
        "fp8 s=1": lambda k, v: (fp8(k), fp8(v), False),
        "nvfp4": lambda k, v: (nvfp4(k, 1.0)[0], nvfp4(v, 1.0)[0], False),
        "4over6": lambda k, v: (nvfp4(k, 1.0, True)[0], nvfp4(v, 1.0, True)[0], False),
        "rot nvfp4": lambda k, v: (nvfp4(k @ H, 1.0)[0], nvfp4(v @ H, 1.0)[0], True),
        "rot 4over6": lambda k, v: (nvfp4(k @ H, 1.0, True)[0], nvfp4(v @ H, 1.0, True)[0], True),
        "tq4": lambda k, v: (*tq_roundtrip(k, v), False),
        "tq4 K only": lambda k, v: (tq_roundtrip(k, v)[0], v, False),
        "nvfp4 K only": lambda k, v: (nvfp4(k, 1.0)[0], v, False),
    }
    print(f"tokens {n_tok}, last {nq} queries; relative attention-output error")
    print(f"{'L':>3} " + " ".join(f"{a:>11}" for a in arms))
    tot = {a: [] for a in arms}
    with torch.no_grad():
        for L in range(len(cap["k"])):
            q, k = cap["q"][L], cap["k"][L]
            v = cap["v"][L].reshape(-1, hk, d)
            ref = attend(q, k, v, nq)
            row = []
            for a, f in arms.items():
                kq, vq, rot = f(k, v)
                if rot is True:
                    o = attend(q @ H, kq, vq, nq) @ H.T
                elif rot == "k":
                    o = attend(q @ H, kq, vq, nq)
                else:
                    o = attend(q, kq, vq, nq)
                e = ((o - ref).norm() / ref.norm()).item()
                tot[a].append(e)
                row.append(e)
            print(f"{L:3} " + " ".join(f"{e:11.2e}" for e in row))
    print("mean " + " ".join(f"{sum(t)/len(t):11.2e}" for t in tot.values()))
    print("max  " + " ".join(f"{max(t):11.2e}" for t in tot.values()))


if __name__ == "__main__":
    main()
