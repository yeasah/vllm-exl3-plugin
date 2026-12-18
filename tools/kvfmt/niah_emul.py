"""niah_kv.py with NVFP4 KV emulated in-process on an unquantized cache, two ways.

MODE=pre   K/V are fake-quantized before attention, so prefill attends over
           quantized K/V -- what vLLM's FlashInfer NVFP4 path does (it reads the
           cache it just wrote).
MODE=post  attention runs over exact K/V and the slots this step wrote are then
           rewritten quantized, so each chunk attends over its own fresh K/V and
           everything older is read quantized -- a prefill that does not read
           its own quantization.
PROT       comma-separated layers left unquantized (by attention-layer index).
Everything else (prompts, decoding, scoring, env) is niah_kv.py's; arguments too.
"""
import os
import sys

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import niah_kv  # noqa: E402

from nvfp4_scale import nvfp4  # noqa: E402

MODE = os.environ.get("MODE", "pre")
PROT = {int(x) for x in os.environ.get("PROT", "").split(",") if x}


def _q(x, hk, d):
    return nvfp4(x.float().reshape(-1, hk, d), 1.0)[0].reshape(x.shape).to(x.dtype)


def install(model):
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.attention.attention import Attention

    def pre(mod, args, kwargs):
        a = list(args)
        for i, n in ((1, "key"), (2, "value")):
            if n in kwargs:
                kwargs[n] = _q(kwargs[n], mod.num_kv_heads, mod.head_size)
            else:
                a[i] = _q(a[i], mod.num_kv_heads, mod.head_size)
        return tuple(a), kwargs

    def post(mod, args, out):
        slots = get_forward_context().slot_mapping
        slots = slots.get(mod.layer_name) if isinstance(slots, dict) else None
        if slots is None:
            return
        slots = slots[slots >= 0].long()
        if slots.numel() == 0:
            return
        kv = mod.kv_cache[0] if isinstance(mod.kv_cache, (list, tuple)) else mod.kv_cache
        d = mod.head_size
        cache = kv.transpose(1, 2)  # (blocks, block_size, heads, 2*D)
        bs = cache.shape[1]
        b, p = slots // bs, slots % bs
        for lo, hi in ((0, d), (d, 2 * d)):
            part = cache[b, p, :, lo:hi]
            cache[b, p, :, lo:hi] = _q(part, part.shape[1], d)

    n = 0
    for m in model.modules():
        if isinstance(m, Attention):
            if n not in PROT:
                if MODE == "pre":
                    m.register_forward_pre_hook(pre, with_kwargs=True)
                else:
                    m.register_forward_hook(post)
            n += 1
    return n


_build = niah_kv.build_llm


def build_llm(model, kv):
    llm, skips = _build(model, kv)
    print("EMULATED NVFP4:", MODE, "native", sorted(PROT), "layers", llm.apply_model(install), flush=True)
    return llm, skips


niah_kv.build_llm = build_llm

if __name__ == "__main__":
    _, _, model, kv, boundary, n, outp, ctx = sys.argv[:8]
    niah_kv.run(model, kv, boundary, int(n), outp, int(ctx))
