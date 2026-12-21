"""Capture one entry. Runs as a subprocess; `bench/run.py` is the entry point.

Standalone so each engine gets a clean process. It writes the measurement to
`--out` and leaves the weight-bytes number to its parent, which reads it off
vLLM's own log line rather than reaching into engine internals -- the model
lives in the EngineCore subprocess under v1, where there is nothing to reach
into from here.
"""

from __future__ import annotations

import argparse
import json
import os


def _attn_backends(worker) -> list[str]:
    """On a worker: the backend of every attention layer (not the mamba-style ones, which vLLM never logged)."""
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention

    layers = worker.vllm_config.compilation_config.static_forward_context.values()
    return sorted({l.get_attn_backend().get_name() for l in layers if isinstance(l, (Attention, MLAAttention))})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("entry")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--new-tokens", type=int, default=24)
    args = ap.parse_args()

    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from bench import core, fixtures, suite

    # Sampled before the model loads, so it describes the state the run *started*
    # from rather than the heat the run itself produced. That is the state
    # exllamav3's autotune times its candidate kernels against.
    _hardware_before = core.hardware_state()

    entry = suite.by_name(args.entry)

    # A fixture entry serves a checkpoint derived from `model@revision` rather
    # than that checkpoint itself, so the model argument becomes a local path
    # and the revision no longer applies -- vLLM rejects a revision alongside
    # one. The base repo/revision stay in the record: they are what the fixture
    # was derived *from*, and dropping them would lose what the entry covers.
    fixture = None
    if entry.fixture:
        model_arg = fixtures.ensure(entry.fixture, entry.model, entry.revision)
        revision_arg = None
        fixture = {
            "kind": entry.fixture,
            "base": f"{entry.model}@{entry.revision}",
            "digest": fixtures.digest(model_arg),
        }
    else:
        model_arg, revision_arg = entry.model, entry.revision

    # Set before vLLM starts its engine core.
    # Set, not inherited (suite.controlled_defaults): among them the compile cache, keyed on
    # things a version bump changes -- a gate that reads a stale cache is measuring the cache,
    # not the build.
    for key, value in entry.child_env().items():
        os.environ[key] = value

    # collective_rpc ships `_attn_backends` to the workers by pickle, which vLLM refuses without this
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    from vllm import LLM

    llm = LLM(
        model=model_arg,
        revision=revision_arg,
        model_impl=entry.model_impl,
        enforce_eager=entry.enforce_eager,
        tensor_parallel_size=entry.tensor_parallel_size,
        max_model_len=entry.max_model_len,
        gpu_memory_utilization=entry.gpu_memory_utilization,
        language_model_only=entry.language_model_only,
        **({"kv_cache_dtype": entry.kv_cache_dtype} if entry.kv_cache_dtype else {}),
        # A drafter's counters, which `get_metrics` reports only with stats on
        **({"speculative_config": entry.speculative_config, "disable_log_stats": False}
           if entry.speculative_config else {}),
        **entry.engine_args,
    )
    # The attention backend each layer got, in the form run.py's BACKEND_RE reads: vLLM logged its choice at INFO up to
    # 0.34 and at DEBUG from 0.35, so the log alone no longer says.
    for name in sorted(set(sum(llm.collective_rpc(_attn_backends), []))):
        print(f"Using {name} attention backend (asked the workers)")
    tok = llm.get_tokenizer()
    prompts = core.capture_prompts(llm, tok, k=args.k, new_tokens=args.new_tokens)
    # A drafter cannot change greedy output, so the tokens cannot tell a working one from one proposing garbage
    # (an EXL3 drafter silently built dense, say): what it got accepted can
    spec_decode = None
    if entry.speculative_config:
        spec_decode = {m.name.removeprefix("vllm:spec_decode_"): m.value for m in llm.get_metrics()
                       if m.name in ("vllm:spec_decode_num_drafts", "vllm:spec_decode_num_draft_tokens",
                                     "vllm:spec_decode_num_accepted_tokens")}
        print(f"BENCH_SPEC_DECODE {spec_decode}")

    with open(args.out, "w") as f:
        json.dump(
            {
                "entry": entry.name,
                "label": entry.label,
                "model": entry.model,
                "revision": entry.revision,
                # None for a plain entry. For a fixture entry this identifies
                # the derived checkpoint that was actually served, so `check`
                # can attribute a difference to the fixture rather than to the
                # build -- see bench/fixtures.py.
                "fixture": fixture,
                "model_impl": entry.model_impl,
                "enforce_eager": entry.enforce_eager,
                "tensor_parallel_size": entry.tensor_parallel_size,
                "k": args.k,
                # Correctness baselines are meant to be portable -- they are a
                # fact about this codebase, not about a machine -- so unlike perf
                # they are not filed per-platform. But "meant to be" is not
                # "are": fp16 accumulation depends on tile shapes, which depend
                # on the GPU, so a check run on different hardware can move
                # logprobs and occasionally an argmax. Recording this lets
                # `check` say so instead of reporting a phantom regression.
                "platform": os.environ.get("BENCH_PLATFORM"),
                "environment": core.environment(),
                # Recorded beside the environment rather than inside it: cache
                # state moves on every run by design, so it must not reach the
                # drift alarm. It is here so that a divergence the environment
                # cannot explain has somewhere to be attributed -- see
                # bench/README.md, "It is a finding now".
                "caches": core.cache_manifest(),
                "hardware": _hardware_before,
                "prompts": prompts,
                "spec_decode": spec_decode,
            },
            f,
            indent=1,
        )

    n = sum(len([s for s in p["steps"] if s]) for p in prompts)
    print(f"BENCH_CAPTURE_OK positions={n}")

    # Without this the still-running engine core outlives the caller's reference
    # and holds the GPU, which matters when the next entry is about to load.
    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception as exc:  # pragma: no cover - teardown is best-effort
        print(f"BENCH_CAPTURE_WARN shutdown failed: {exc}")


if __name__ == "__main__":
    main()
