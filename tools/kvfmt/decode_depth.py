"""Decode speed against context depth for one KV dtype, as served (CUDA graphs on).

For each depth: warm the prefix cache with a 1-token request, then time 256
decode tokens on the same prompt -- only the last partial block re-prefills, so
the time is decode. Best of REPEATS. Random token ids: speed does not depend on
content.
Usage: decode_depth.py MODEL[@REVISION] KV OUT.json DEPTH [DEPTH...]
"""
import json
import os
import random
import sys
import time


def main():
    spec, kv, outp, depths = sys.argv[1], sys.argv[2], sys.argv[3], [int(d) for d in sys.argv[4:]]
    model, _, rev = spec.partition("@")
    from vllm import LLM, SamplingParams

    kw = dict(model=model, revision=rev or None, max_model_len=max(depths) + 1024,
              gpu_memory_utilization=float(os.environ.get("UTIL", 0.90)),
              enable_prefix_caching=True, max_num_seqs=1,
              max_num_batched_tokens=int(os.environ.get("MAXBATCH", 8192)))
    if kv != "auto":
        kw["kv_cache_dtype"] = kv
    if os.environ.get("LANG_ONLY"):
        kw["language_model_only"] = True
    llm = LLM(**kw)
    vocab = llm.get_tokenizer().vocab_size
    n_out = 256
    rows = []
    for d in depths:
        rng = random.Random(d)
        ids = [rng.randrange(1000, vocab - 1000) for _ in range(d)]
        req = [{"prompt_token_ids": ids}]
        llm.generate(req, SamplingParams(max_tokens=1), use_tqdm=False)
        best = None
        for _ in range(int(os.environ.get("REPEATS", 2))):
            t = time.perf_counter()
            o = llm.generate(req, SamplingParams(max_tokens=n_out, ignore_eos=True, temperature=0),
                             use_tqdm=False)
            dt = time.perf_counter() - t
            assert len(o[0].outputs[0].token_ids) == n_out
            best = dt if best is None else min(best, dt)
        rows.append({"depth": d, "tok_s": n_out / best, "ms_per_tok": 1000 * best / n_out})
        print(f"{kv:22} depth {d:7}  {n_out / best:7.1f} tok/s  {1000 * best / n_out:6.2f} ms/tok", flush=True)
    json.dump({"model": spec, "kv": kv, "rows": rows}, open(outp, "w"), indent=1)
    sys.stdout.flush()
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from gsm8k_kv import hard_exit

    hard_exit()


if __name__ == "__main__":
    main()
