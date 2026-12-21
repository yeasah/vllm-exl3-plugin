#!/usr/bin/env python3
"""The gate: does this build still serve what the committed baseline serves?

    bench/run.py list                 what the matrix covers, and why
    bench/run.py check [--tier fast]  compare a fresh capture to the baseline
    bench/run.py bless [--tier fast]  record the current build as the baseline
    bench/run.py capture <entry> OUT  one entry, for hand inspection
    bench/run.py verify               do the baselines agree on what built them
    bench/run.py perf-check  --platform TAG   throughput vs this machine
    bench/run.py perf-bless  --platform TAG   record this machine's throughput

`check` reads *what* is served and is blind to how fast; `perf-check` is the
other half, and a bump wants both.

The two are stored differently on purpose. A correctness baseline is a fact about
this codebase and its dependencies, so it lives flat in `expected/` and should
hold anywhere. A perf baseline is that *plus a machine*, so it lives under
`expected/perf/<platform>/` and is never compared across platforms -- see
`platform_tag` below for why identification is the operator's job.

Run `check` before and after a vLLM or exllamav3 bump. `bless` only after
reading a `check` failure and deciding the change is intended -- blessing is how
a real regression becomes the new normal, so it is deliberately a separate verb.

## Thresholds

Exact equality is the wrong gate. Benign changes upstream -- kernel selection,
fusion, accumulation order -- move logprobs slightly without changing what the
model does, and a gate that fires on those gets ignored, which is worse than no
gate. The defaults below sit in the gap between the two populations we have
actually measured:

- benign cross-implementation noise on this project is ~0.02-0.03 nats on top-1
  logprobs (native vLLM vs Transformers backend on MiniCPM5-1B and
  Muse-Glimmer; eager vs CUDA graphs at TP=1 on Laguna-XS)
- a real defect is orders of magnitude larger. The dropped MuseGlimmer logit
  transform moved top-1 logprobs by ~15 nats while changing no token at all.

Two floors were measured on this build rather than guessed, and they bracket the
budget:

- **Same build, re-run: exactly 0.0** on both metrics across all 388 scored
  positions of the fast tier. Teacher-forced decoding at fixed context is
  deterministic here, so a `check` that changes nothing reports nothing.
- **Same weights, different kernels: ~0.157 nats / 0.013 KL.** That is
  Qwen3-0.6B eager vs CUDA graphs with the embedding path taken out of the
  picture entirely (`EXL3_DENSE_EMBED=1`), which is the closest available proxy
  for what a benign upstream change does -- same arithmetic, different kernel
  selection and accumulation order.

So `dlogprob_max` at 0.25 sits above the kernel-drift floor and ~60x below the
one real defect we have numbers for, which moved logprobs by ~15 nats.

`argmax_disagreements` and the greedy continuation stay **exact**, and that is a
deliberate choice rather than an oversight: a kernel change large enough to flip
an argmax at fixed context is one a human should look at. It will occasionally
fire on something benign. Firing on something benign and making you read it is
the intended cost; the alternative is a gate that quietly absorbs the next
`embed_norm`.

`weight_bytes` is exact. It is vLLM's own "Model loading took N GiB", and it
does not drift for benign reasons -- if it moves, either the checkpoint changed
or a path like tied-embedding serving stopped working.
"""

from __future__ import annotations

import argparse
import json
import hashlib
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EXPECTED = os.path.join(HERE, "expected")

sys.path.insert(0, ROOT)
from bench import core, suite  # noqa: E402

DEFAULT_TOLERANCE = {
    "dlogprob_max": 0.25,
    "kl_max": 5e-2,
    "argmax_disagreements": 0,
    # A speculative entry's accepted tokens per draft, as a fraction of the baseline's. Greedy and deterministic, so
    # it barely moves across benign numerics; a drafter that broke (built dense from EXL3 storage, wrong names, a
    # stale placeholder) proposes noise and lands near zero.
    "spec_accept_ratio": 0.5,
}

#: vLLM reports this once per load, from model_runner. Two decimal places in
#: GiB is ~10 MiB of resolution, which is far finer than the ~1 GiB regression
#: this exists to catch.
WEIGHT_RE = re.compile(r"Model loading took ([\d.]+) GiB")

#: Which attention backend vLLM *chose*. Nothing in an entry names it: it is
#: derived from head dim, dtype, KV dtype, sliding window and what is installed,
#: so it can change silently under a bump or an environment difference and take
#: the meaning of the entry with it. `qwen3.8-27B ... MTP fp8` is the worked
#: example -- it served once, then stopped, because selection landed on
#: FlashInfer and FlashInfer was unreachable. Recorded, and compared.
BACKEND_RE = re.compile(
    r"Using (?:AttentionBackendEnum\.)?(\w+)(?: attention)? backend"
)

#: What was left for the KV cache after weights and activations. Reported rather
#: than gated: it is a graded VRAM-efficiency signal where `weight_gib` is exact,
#: and it is the number that moves when something upstream quietly inflates.
KVMEM_RE = re.compile(r"Available KV cache memory: ([-\d.]+) GiB")


#: Standard CUDA toolkit locations, searched only when `nvcc` is not already on
#: PATH. FlashInfer needs either the `flashinfer_cubin` package or `nvcc` to JIT,
#: and vLLM selects FlashInfer for some (model, KV dtype) combinations -- so
#: without this an entry's fate depends on the operator's shell rather than on
#: the build. The `qwen3.8-27B ... MTP fp8` entry is the case that found it.
_CUDA_BIN_CANDIDATES = ("/usr/local/cuda/bin", "/opt/cuda/bin")


#: Variable families that change what an entry computes or how its memory reads, removed from the inherited
#: environment so a run is a fact about the code and the entry rather than about the operator's shell. The bench
#: sets its own values (suite.controlled_defaults, then each entry's `env`). Found 2026-11-25: the dev shell's
#: VLLM_DISABLE_COMPILE_CACHE reached every child, and an unset PYTORCH_CUDA_ALLOC_CONF let the fork's
#: host-dependent allocator default move `weight_gib`. Credentials, paths and device selection pass through.
CONTROLLED_PREFIXES = ("VLLM_", "EXL3_", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF", "TORCHINDUCTOR_",
                       "TORCH_COMPILE_", "TRITON_")
#: The deliberate exception: comma-separated names to keep from the shell anyway (an experiment, a workaround
#: a host needs). Reported on every run, since a kept variable is an input no baseline was measured under.
PASS_ENV = "BENCH_PASS_ENV"


def _controlled_inherited_env() -> dict:
    keep = {v.strip() for v in os.environ.get(PASS_ENV, "").split(",") if v.strip()}
    env, dropped = {}, []
    # The cache stores are the bench's to point (cache_env); in ambient mode they stay the operator's
    caches = {var for var, _d, _k in core.CACHE_STORES.values()}
    for k, v in os.environ.items():
        if k.startswith(CONTROLLED_PREFIXES) and k not in keep and k not in caches:
            dropped.append(k)
        else:
            env[k] = v
    global _ENV_REPORTED
    if not _ENV_REPORTED:
        _ENV_REPORTED = True
        if dropped:
            print(f"bench: not inheriting {', '.join(sorted(dropped))} (set per entry; {PASS_ENV} to keep)")
        passed = sorted(k for k in keep if k in os.environ)
        if passed:
            print(f"bench: ! keeping {', '.join(passed)} from the shell ({PASS_ENV}); no baseline was "
                  "measured under them")
    return env


_ENV_REPORTED = False


def _env_with_nvcc() -> dict:
    """Child environment, with `nvcc` made discoverable if it is installed."""
    env = dict(_controlled_inherited_env(), PYTHONUNBUFFERED="1")
    if shutil.which("nvcc") is not None:
        return env
    for cand in _CUDA_BIN_CANDIDATES:
        if os.path.exists(os.path.join(cand, "nvcc")):
            env["PATH"] = cand + os.pathsep + env.get("PATH", "")
            return env
    return env


#: Where `check` keeps its caches when it is not running cold. Bench-owned rather
#: than the operator's home, so an ordinary `check` is at least insulated from
#: whatever else on the box has been compiling kernels.
PERSISTENT_CACHE_ROOT = os.path.expanduser("~/.cache/vllm-exl3-plugin/bench-caches")


def cache_policy(cold: bool, tmp: str) -> tuple[str, bool, str]:
    """(root, warmup, description) for a run.

    `bless` is always cold. It writes the reference every later run is judged
    against, and a reference taken against caches nobody can reconstruct is not a
    fact about the code -- the same reasoning that makes it refuse a dirty tree.
    `check` defaults to the persistent root because comparing work in progress is
    the normal way to use it, and doubling every iteration to chase a confound that
    `--cold` settles on demand is the wrong trade.
    """
    if cold:
        return os.path.join(tmp, "caches"), True, "cold (empty caches, warmup run per entry)"
    return PERSISTENT_CACHE_ROOT, False, f"persistent ({PERSISTENT_CACHE_ROOT})"


#: Committed autotune fixtures, one per GPU. Keyed on the device rather than on an
#: operator tag, unlike `perf/`: what a tuned blob encodes is which kernel shapes are
#: fastest, which is a property of the silicon and not of the chassis, its neighbours
#: or its cooling. A mis-key is caught rather than trusted -- see `tune_drift`.
TUNE_DIR = os.path.join(EXPECTED, "tune")
TUNE_FILE = "coop_autotune_v1.bin"


def tune_key() -> str:
    """Device identity for the tune fixture. `BENCH_TUNE_KEY` overrides."""
    override = os.environ.get("BENCH_TUNE_KEY")
    if override:
        return override
    try:
        import torch

        name = torch.cuda.get_device_name(0)
        cap = "".join(str(c) for c in torch.cuda.get_device_capability(0))
        return re.sub(r"[^A-Za-z0-9]+", "-", f"{name}-sm{cap}").strip("-").lower()
    except Exception:
        return "unknown"


def tune_fixture() -> str:
    return os.path.join(TUNE_DIR, tune_key(), TUNE_FILE)


def _blob_digest(path: str) -> str | None:
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:12]
    except OSError:
        return None


def _blob_keys(path: str) -> set[int]:
    """The record hashes in an exllamav3 autotune blob (coop_autotune_v1: a 16-byte
    header carrying the record size, then fixed-size records led by a u64 hash).
    A header embedded mid-file -- two processes' first appends racing, which the
    reader skips -- is skipped here too."""
    import struct
    try:
        with open(path, "rb") as f:
            b = f.read()
    except OSError:
        return set()
    if len(b) < 16:
        return set()
    magic, _, size = struct.unpack_from("<8sII", b, 0)
    keys, off = set(), 16
    while off + size <= len(b):
        if b[off:off + 8] == magic:
            off += 16
            continue
        keys.add(struct.unpack_from("<Q", b, off)[0])
        off += size
    return keys


def install_tune_fixture(root: str | None) -> tuple[str | None, str | None]:
    """Seed the run's autotune cache from the committed fixture.

    Emptying this cache does not make a run reproducible, it makes it *freshly
    nondeterministic*: three cold runs of one entry, same build and machine, spread
    0.156-0.230 nats with argmax flips and an intermittent greedy change -- as large
    as the upstream version difference the gate was asked to measure. Kernel choice
    is timed, so it follows the clocks. Seeding a frozen blob removes the timing step
    for every shape the blob covers, which is what makes the result a fact about the
    code. Returns (destination, digest-at-seed).
    """
    if root is None:
        return None, None
    dest = os.path.join(root, "exllamav3_autotune", TUNE_FILE)
    src = tune_fixture()
    if not os.path.exists(src):
        return dest, None
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    shutil.copyfile(src, dest)
    return dest, _blob_digest(dest)


def tune_drift(dest: str | None, before: str | None) -> str | None:
    """Whether the run tuned anything, which is whether it is reproducible.

    A write means some shape was missing from the fixture and got timed live, so
    that shape's kernel -- and the arithmetic downstream of it -- was chosen by the
    state of the card rather than by the fixture. Reported rather than corrected:
    the fix is to re-freeze deliberately, not to silently accept whichever kernel
    today's thermals preferred.
    """
    if dest is None:
        return None
    after = _blob_digest(dest)
    if before is None and after is None:
        return "no autotune fixture for this device; every shape was tuned live"
    if before is None:
        return "no autotune fixture for this device; the run tuned and wrote one"
    if after != before:
        return (f"autotune cache changed during the run ({before} -> {after}): the "
                f"fixture is missing shapes this entry needs, so the result is not "
                f"reproducible. Re-freeze with `bench/run.py freeze-tune`.")
    return None


def cache_env(env: dict, root: str | None) -> dict:
    """Point every cache this suite knows about at `root`, or leave them ambient.

    Ambient caches are an uncontrolled input the measurement cannot see: the same
    build, re-run with only exllamav3's 4 KB autotune file deleted, changed a greedy
    continuation this gate treats as exact. Redirecting them makes a run a fact about
    the code plus a *named* cache state instead of the operator's home directory.
    """
    if root is None:
        return env
    env = dict(env)
    os.makedirs(root, exist_ok=True)
    for name, (var, _default, _kind) in core.CACHE_STORES.items():
        path = os.path.join(root, name)
        os.makedirs(path, exist_ok=True)
        env[var] = path
    return env


def run_entry(entry: suite.Entry, out_path: str, timeout: int,
              cache_root: str | None = None, warmup: bool = False,
              report_drift: bool = True, seed_tune: bool = True) -> dict:
    """Capture one entry in its own process, returning the measurement.

    With `warmup`, the entry is run once and discarded before the run that counts.
    That is what makes a cold cache root measurable rather than merely empty: the
    first run pays every compile and every autotune, so the measured run sees the
    steady state a served deployment sees, reached from a known starting point.
    """
    cmd = [sys.executable, os.path.join(HERE, "capture.py"), entry.name,
           "--out", out_path]
    env = cache_env(_env_with_nvcc(), cache_root)
    # seed_tune=False is for freeze-tune, which accumulates one blob over many entries:
    # seeding there overwrote everything the earlier entries had tuned
    tune_dest, tune_before = install_tune_fixture(cache_root) if seed_tune else (None, None)
    print(f"  -- {entry.label}", flush=True)
    if warmup:
        print("     warming caches (discarded run)", flush=True)
        warm_out = out_path + ".warmup"
        subprocess.run([sys.executable, os.path.join(HERE, "capture.py"), entry.name,
                        "--out", warm_out], cwd=ROOT, env=env, timeout=timeout,
                       stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, text=True)
        # A warmup that fails is not fatal on its own: the measured run below will
        # fail the same way and report it properly, with the log the caller needs.
        if os.path.exists(warm_out):
            os.remove(warm_out)
    proc = subprocess.run(cmd, cwd=ROOT, env=env, timeout=timeout,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True)
    if proc.returncode != 0 or "BENCH_CAPTURE_OK" not in proc.stdout:
        # The whole log, not a tail. vLLM reports an engine-core failure in the
        # parent as "See root cause above", where "above" is the child's output
        # hundreds of lines earlier -- a tail truncates exactly the line needed.
        log_path = out_path + ".log"
        with open(log_path, "w") as f:
            f.write(proc.stdout)
        cause = [ln for ln in proc.stdout.splitlines()
                 if "ERROR" in ln and "core.py" in ln]
        detail = "\n".join(cause[-12:]) if cause else \
            "\n".join(proc.stdout.strip().splitlines()[-15:])
        raise SystemExit(f"capture failed for {entry.name!r} "
                         f"(exit {proc.returncode}); full log at {log_path}\n"
                         f"{detail}")

    drift = tune_drift(tune_dest, tune_before)
    if drift and report_drift:
        print(f"     ! {drift}")

    data = json.load(open(out_path))
    data["tune_drift"] = drift
    found = WEIGHT_RE.findall(proc.stdout)
    # Under TP there is one line per worker; they are shards of one model, so
    # the total is what corresponds to the single-GPU number.
    data["weight_gib"] = round(sum(float(v) for v in found), 2) if found else None
    if data["weight_gib"] is None:
        print("     ! no weight line found; weight gate inactive for this entry")
    backends = sorted(set(BACKEND_RE.findall(proc.stdout)))
    data["attn_backend"] = backends[0] if len(backends) == 1 else (backends or None)
    kvmem = KVMEM_RE.findall(proc.stdout)
    data["kv_cache_gib"] = round(float(kvmem[-1]), 2) if kvmem else None
    with open(out_path, "w") as f:
        json.dump(data, f, indent=1)
    return data


def check_entry(entry: suite.Entry, fresh: dict, base: dict) -> list[str]:
    """Threshold the fresh capture against the baseline. Returns failures."""
    tol = {**DEFAULT_TOLERANCE, **entry.tolerance}
    failures = []

    # Reported, never failed on. Different hardware is a legitimate thing to run
    # a correctness check on -- that is rather the point of a portable baseline
    # -- but it changes how a failure should be read, so it is surfaced first.
    core.report_environment_diff(base.get("environment", {}),
                                 fresh.get("environment", {}))

    # A fixture entry serves a checkpoint this run derived rather than one the
    # Hub pinned, so "the checkpoint changed" is a live possibility that it is
    # not for other entries -- and it looks exactly like a model regression if
    # not named. Reported before the logprob comparison for that reason; it is
    # the thing to read first when a fixture entry fails.
    fb, ff = base.get("fixture"), fresh.get("fixture")
    if (fb or ff) and fb != ff:
        if fb and ff and fb.get("digest") != ff.get("digest"):
            failures.append(
                f"fixture {ff.get('kind')} content changed: "
                f"{fb.get('digest')} -> {ff.get('digest')} (the derived "
                f"checkpoint differs, so every difference below follows from "
                f"it; re-bless if the producer change was intended)")
        else:
            failures.append(f"fixture record changed: {fb} -> {ff}")

    # The chosen backend is not something an entry asks for -- it is derived.
    # A change means this entry is measuring a different code path than the
    # baseline did, which invalidates the comparison rather than failing it on
    # numbers, so it is gated rather than reported.
    if base.get("attn_backend") and fresh.get("attn_backend") != base.get("attn_backend"):
        failures.append(
            f"attention backend {base['attn_backend']} -> {fresh['attn_backend']} "
            f"(selection is derived from head dim, dtypes, sliding window and "
            f"what is installed; this entry is no longer testing the same path)")
    # Reported, never failed on: a graded VRAM signal, noisy by nature.
    if base.get("kv_cache_gib") is not None and fresh.get("kv_cache_gib") is not None:
        delta = fresh["kv_cache_gib"] - base["kv_cache_gib"]
        if abs(delta) >= 0.05:
            print(f"     kv cache headroom {base['kv_cache_gib']:.2f} -> "
                  f"{fresh['kv_cache_gib']:.2f} GiB ({delta:+.2f})")

    if fresh.get("weight_gib") is not None and base.get("weight_gib") is not None:
        if fresh["weight_gib"] != base["weight_gib"]:
            failures.append(
                f"weight bytes {base['weight_gib']} -> {fresh['weight_gib']} GiB")

    if base.get("spec_decode"):
        def per_draft(record):
            sd = record.get("spec_decode") or {}
            return sd.get("num_accepted_tokens", 0) / sd["num_drafts"] if sd.get("num_drafts") else 0.0
        base_rate, fresh_rate = per_draft(base), per_draft(fresh)
        print(f"     drafter: {fresh_rate:.2f} accepted per draft (baseline {base_rate:.2f})")
        if fresh_rate < tol["spec_accept_ratio"] * base_rate:
            failures.append(
                f"drafter acceptance {base_rate:.2f} -> {fresh_rate:.2f} tokens per draft (below "
                f"{tol['spec_accept_ratio']:.0%} of baseline: the drafter is proposing noise, or not running)")

    for i, (pf, pb) in enumerate(zip(fresh["prompts"], base["prompts"])):
        m = core.compare_prompt(pb, pf)
        if not m["comparable"]:
            failures.append(f"prompt {i}: token ids differ from baseline "
                            f"(tokenizer or template changed)")
            continue
        if m["argmax_disagreements"] > tol["argmax_disagreements"]:
            failures.append(
                f"prompt {i}: {m['argmax_disagreements']}/{m['positions']} "
                f"argmax disagreements")
        if not m["generated_match"]:
            note = entry.near_ties.get(i)
            failures.append(f"prompt {i}: greedy continuation changed"
                            + (f" -- known near-tie: {note}" if note else ""))
        if m["dlogprob_max"] > tol["dlogprob_max"]:
            failures.append(
                f"prompt {i}: |dlogprob| max {m['dlogprob_max']:.3e} "
                f"> {tol['dlogprob_max']:.3e}")
        if m["kl_max"] > tol["kl_max"]:
            failures.append(
                f"prompt {i}: KL max {m['kl_max']:.3e} > {tol['kl_max']:.3e}")
        print(f"     prompt {i}: {m['positions']} pos, "
              f"argmax {m['argmax_disagreements']}, "
              f"|dlogprob| max {m['dlogprob_max']:.3e}, "
              f"KL max {m['kl_max']:.3e}, "
              f"greedy {'ok' if m['generated_match'] else 'CHANGED'}")
    return failures


#: A TP entry against its TP=1 sibling's committed baseline. Not the per-entry
#: tolerance: sharding changes the reduction order, so this is the regime of
#: eager vs CUDA graphs on one card, not of a rerun. That floor, measured from
#: the committed qwen3-0.6B 3.0bpw eager/graphs baselines: KL mean 0.0009 and
#: 0.0014, KL max 0.0034 and 0.0226, 2 argmax flips in 61 positions, and the
#: greedy continuation changed on the long prompt. So tokens cannot be required
#: to match; the bound is on the distribution, at ~7-10x the floor's mean KL and
#: ~4x its max. A real sharding bug (a wrong slice, a missing all-reduce, a
#: mis-split vocabulary) lands orders of magnitude above either.
SIBLING_TOLERANCE = {
    "kl_mean": 1e-2,
    "kl_max": 1e-1,
    "argmax_fraction": 0.1,
    # `weight_gib` is the sum over ranks, so a sharded model totals about what
    # TP=1 holds; replicated pieces (norms, a blockq embedding's small tensors)
    # add a little: 1.00-1.12 at TP=2 on the first bless. A rank that loads the
    # whole model instead of its shard doubles it.
    "weight_ratio": 1.25,
}


def check_sibling(entry: suite.Entry, fresh: dict) -> list[str]:
    """A TP entry against its TP=1 sibling's baseline. Returns failures."""
    if not entry.tp_reference:
        return []
    path = os.path.join(EXPECTED, f"{entry.tp_reference}.json")
    if not os.path.exists(path):
        return [f"TP=1 sibling {entry.tp_reference} has no baseline to answer to"]
    sib = json.load(open(path))
    tol = {**SIBLING_TOLERANCE, **entry.tp_tolerance}
    failures = []
    for i, (pf, ps) in enumerate(zip(fresh["prompts"], sib["prompts"])):
        m = core.compare_prompt(ps, pf)
        if not m["comparable"]:
            failures.append(f"prompt {i}: token ids differ from TP=1 sibling")
            continue
        frac = m["argmax_disagreements"] / max(1, m["positions"])
        print(f"     vs TP=1 {entry.tp_reference}, prompt {i}: KL mean "
              f"{m['kl_mean']:.2e}, max {m['kl_max']:.2e}, argmax "
              f"{m['argmax_disagreements']}/{m['positions']}, greedy "
              f"{'same' if m['generated_match'] else 'differs'}")
        if m["kl_mean"] > tol["kl_mean"]:
            failures.append(f"prompt {i}: KL mean vs TP=1 {m['kl_mean']:.3e} > {tol['kl_mean']:.1e}")
        if m["kl_max"] > tol["kl_max"]:
            failures.append(f"prompt {i}: KL max vs TP=1 {m['kl_max']:.3e} > {tol['kl_max']:.1e}")
        if frac > tol["argmax_fraction"]:
            failures.append(f"prompt {i}: {m['argmax_disagreements']}/{m['positions']} "
                            f"argmax flips vs TP=1 > {tol['argmax_fraction']:.0%}")
    # The same checkpoint split across ranks: `weight_gib` already sums them.
    if fresh.get("weight_gib") and sib.get("weight_gib"):
        ratio = fresh["weight_gib"] / sib["weight_gib"]
        print(f"     weights {fresh['weight_gib']} GiB over {entry.tensor_parallel_size} "
              f"ranks vs TP=1 {sib['weight_gib']} GiB ({ratio:.2f}x)")
        if ratio > tol["weight_ratio"]:
            failures.append(f"weights total {ratio:.2f}x TP=1 > {tol['weight_ratio']}x: "
                            f"ranks are holding more than their shard")
    return failures


#: One-sided, and generous. Throughput is not deterministic the way logprobs
#: are, but on the dev card it is far steadier than expected: repeated runs
#: inside one process spread ~1%, and medians *across* processes spread ~0.5%
#: (decode 2750.9 / 2738.9 / 2741.2 tok/s on three fresh runs). So -10% is about
#: 20x the observed noise while still catching anything worth the name.
#:
#: Only regressions fail. A large speedup with correct logits is good news, and
#: work being silently skipped is what the correctness gate is for.
PERF_REGRESSION_PCT = 10.0

PERF_EXPECTED = os.path.join(HERE, "expected", "perf")

#: The full package list behind `environment()`'s `pkg.digest`, written by
#: `bless`. A digest says something moved; this says what.
MANIFEST = os.path.join(HERE, "expected", "environment.txt")


def platform_tag(args) -> str:
    """The operator's name for the machine, and it is deliberately mandatory.

    A correctness baseline is a fact about this codebase and its dependencies. A
    perf baseline is that *plus a machine*, and the machine cannot be identified
    from inside it -- firmware, thermals, host contention and the hypervisor are
    all invisible and all move throughput. Trying to fingerprint it automatically
    would produce a key that looks authoritative and is not.

    So identification is the operator's job, which also makes it the operator's
    choice how coarse to be: `rtx5070ti-dev` if one box, `vast-8x3090-a` if
    several rentals need telling apart. There is no default on purpose. A
    baseline silently filed under "default" and later compared against a
    different machine is worse than having no baseline, because it reports a
    regression that is really a change of computer.
    """
    tag = args.platform or os.environ.get("BENCH_PLATFORM")
    if not tag:
        env = core.environment()
        guess = (env.get("gpu") or "unknown").lower().replace(" ", "-")
        raise SystemExit(
            "perf baselines are per-machine, so this needs a platform tag.\n"
            f"  --platform <tag>   or   BENCH_PLATFORM=<tag>\n"
            f"  this box looks like: {guess}  (gpu_count={env.get('gpu_count')}, "
            f"driver={env.get('driver')})\n"
            "The tag is yours to choose; it only has to mean the same machine "
            "next time.")
    return tag.strip().replace("/", "-").replace(" ", "-")


def run_perf_entry(entry: suite.Entry, out_path: str, timeout: int,
                   reps: int, tag: str) -> dict:
    cmd = [sys.executable, os.path.join(HERE, "perf.py"), entry.name,
           "--out", out_path, "--reps", str(reps)]
    # Forwarded explicitly: the tag may have come from --platform, which the
    # child has no other way to see.
    env = dict(_env_with_nvcc(), BENCH_PLATFORM=tag)
    print(f"  -- {entry.label}", flush=True)
    proc = subprocess.run(cmd, cwd=ROOT, env=env, timeout=timeout,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True)
    if proc.returncode != 0 or "BENCH_PERF_OK" not in proc.stdout:
        log_path = out_path + ".log"
        with open(log_path, "w") as f:
            f.write(proc.stdout)
        cause = [ln for ln in proc.stdout.splitlines()
                 if "ERROR" in ln and "core.py" in ln]
        detail = "\n".join(cause[-12:]) if cause else \
            "\n".join(proc.stdout.strip().splitlines()[-15:])
        raise SystemExit(f"perf failed for {entry.name!r} "
                         f"(exit {proc.returncode}); full log at {log_path}\n"
                         f"{detail}")
    data = json.load(open(out_path))
    print(f"     decode {data['decode']:.0f} tok/s (+-{data['decode_spread_pct']}%)"
          f"   prefill {data['prefill']:.0f} tok/s "
          f"(+-{data['prefill_spread_pct']}%)")
    return data


def cmd_perf_bless(args) -> int:
    if refuse_if_dirty(getattr(args, "allow_dirty", False)):
        return 1
    tag = platform_tag(args)
    target = os.path.join(PERF_EXPECTED, tag)
    os.makedirs(target, exist_ok=True)
    entries = suite.perf_by_tier(args.tier)
    for e in entries:
        run_perf_entry(e, os.path.join(target, f"{e.name}.json"),
                       args.timeout, args.reps, tag)
    print(f"\nblessed {len(entries)} perf entries into {target}")
    print(f"these numbers describe platform {tag!r} and nothing else; "
          "another machine needs its own bless")
    return 0


def cmd_perf_check(args) -> int:
    import tempfile

    tag = platform_tag(args)
    target = os.path.join(PERF_EXPECTED, tag)
    if not os.path.isdir(target):
        known = sorted(os.listdir(PERF_EXPECTED)) if os.path.isdir(PERF_EXPECTED) else []
        print(f"no perf baselines for platform {tag!r}.")
        print(f"  known platforms: {', '.join(known) or '(none)'}")
        print("  run perf-bless on this machine first -- comparing against "
              "another machine's numbers would measure the hardware, not the build.")
        return 1

    failed = {}
    entries = suite.perf_by_tier(args.tier)
    with tempfile.TemporaryDirectory() as tmp:
        for e in entries:
            baseline_path = os.path.join(target, f"{e.name}.json")
            if not os.path.exists(baseline_path):
                print(f"  -- {e.label}\n     ! no baseline for {tag!r}; "
                      "run perf-bless")
                failed[e.name] = [f"no baseline recorded for platform {tag!r}"]
                continue
            fresh = run_perf_entry(e, os.path.join(tmp, f"{e.name}.json"),
                                   args.timeout, args.reps, tag)
            base = json.load(open(baseline_path))
            problems = []
            # The tag says these are the same machine. If the machine disagrees,
            # say so -- a mislabelled baseline turns a hardware change into a
            # phantom regression, which is the failure this scoping prevents.
            core.report_environment_diff(base.get("environment", {}),
                                         fresh.get("environment", {}))
            # As for correctness entries: a fixture entry serves a checkpoint
            # this run derived, so "the checkpoint changed" has to be separable
            # from "throughput regressed".
            fb, ff = base.get("fixture"), fresh.get("fixture")
            if (fb or ff) and fb != ff:
                problems.append(f"fixture record changed: {fb} -> {ff}")
            for metric in ("decode", "prefill"):
                delta = (fresh[metric] - base[metric]) / base[metric] * 100
                verdict = "ok"
                if delta < -PERF_REGRESSION_PCT:
                    verdict = "REGRESSION"
                    problems.append(
                        f"{metric} {base[metric]:.0f} -> {fresh[metric]:.0f} "
                        f"tok/s ({delta:+.1f}%)")
                print(f"     {metric:8} {delta:+6.1f}% vs baseline  {verdict}")
            if problems:
                failed[e.name] = problems

    print()
    if not failed:
        print(f"PASS: {len(entries)} perf entries within "
              f"{PERF_REGRESSION_PCT:.0f}% of baseline")
        return 0
    print(f"FAIL: {len(failed)}/{len(entries)} perf entries regressed")
    for name, problems in failed.items():
        print(f"  {name}")
        for p in problems:
            print(f"    - {p}")
    return 1


#: Share of the allocator's room past startup (cap less what was allocated once the engine was up) that serving's
#: allocated peak may reach. Past it a shift upstream is eating the margin, even though nothing has OOMed yet.
#: Fragmentation fills the cap first, so the OOM comes well before 100%: with the keep squeezed to half it came
#: at 83% (Qwen3.6-35B, 2026-11-25). As shipped the worst entry reaches 69%.
MARGIN_USE_LIMIT = 0.8


def run_margin_entry(entry: suite.Entry, out_path: str, timeout: int) -> dict:
    cmd = [sys.executable, os.path.join(HERE, "margin.py"), entry.name, "--out", out_path]
    print(f"  -- {entry.label}", flush=True)
    proc = subprocess.run(cmd, cwd=ROOT, env=_env_with_nvcc(), timeout=timeout,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0 or "BENCH_MARGIN_OK" not in proc.stdout:
        log_path = out_path + ".log"
        with open(log_path, "w") as f:
            f.write(proc.stdout)
        detail = "\n".join(proc.stdout.strip().splitlines()[-15:])
        raise SystemExit(f"margin run failed for {entry.name!r} (exit {proc.returncode}); "
                         f"full log at {log_path}\n{detail}")
    return json.load(open(out_path))


def judge_margin(data: dict) -> list[str]:
    """What serving did with the room the keep left. An OOM is the failure the margin exists to prevent; an
    allocated peak near the cap is that failure arriving."""
    gib = 1 << 30
    start, cap = data["start"], data["cap"]
    room = cap - start["allocated"]
    problems = []
    for r in data["phases"]:
        used = r["allocated_peak"] - start["allocated"]
        share = used / room if room > 0 else float("inf")
        verdict = "ok"
        if r["error"] or r["ooms"]:
            verdict = "OOM" if r["ooms"] or "out of memory" in (r["error"] or "").lower() else "ERROR"
            problems.append(f"{r['phase']}: {r['error'] or str(r['ooms']) + ' OOMs'}")
        elif share > MARGIN_USE_LIMIT:
            verdict = "THIN"
            problems.append(f"{r['phase']}: allocated {used / gib:.2f} of {room / gib:.2f} GiB room "
                            f"({share:.0%} > {MARGIN_USE_LIMIT:.0%})")
        if r["nontorch_growth"] > data["nontorch_share"]:
            verdict = "NON-TORCH"
            problems.append(f"{r['phase']}: memory outside torch grew {r['nontorch_growth'] / gib:.2f} GiB, past "
                            f"the {data['nontorch_share'] / gib:.2f} kept for it")
        print(f"     {r['phase']:20} allocated {used / gib:5.2f} / {room / gib:5.2f} GiB ({share:4.0%})  "
              f"held {(r['allocated_after'] - start['allocated']) / gib:5.2f}  "
              f"reserved {(r['reserved_peak'] - start['reserved']) / gib:5.2f}  retries {r['alloc_retries']:3}  "
              f"non-torch {r['nontorch_growth'] / gib:+.2f}  {verdict}")
    return problems


def cmd_margin_check(args) -> int:
    import tempfile

    entries = [e for e in suite.MARGIN_ENTRIES if args.entry in (None, e.name)]
    if not entries:
        raise SystemExit(f"no such margin entry: {args.entry!r}")
    failed = {}
    with tempfile.TemporaryDirectory() as tmp:
        for e in entries:
            data = run_margin_entry(e, os.path.join(args.keep or tmp, f"{e.name}.json"), args.timeout)
            problems = judge_margin(data)
            if problems:
                failed[e.name] = problems
    print()
    if not failed:
        print(f"PASS: {len(entries)} margin entries served every phase within {MARGIN_USE_LIMIT:.0%} of the room")
        return 0
    print(f"FAIL: {len(failed)}/{len(entries)} margin entries")
    for name, problems in failed.items():
        print(f"  {name}")
        for p in problems:
            print(f"    - {p}")
    return 1


def environment_drift() -> tuple[bool, list[str]]:
    """Compare the live environment against the blessed manifest.

    Returns (differs, lines). Used by `env` to report and by `check` to decide
    whether to refuse -- the same comparison either way, so the two can never
    disagree about what "the environment moved" means.
    """
    if not os.path.exists(MANIFEST):
        return False, [f"no blessed manifest at {MANIFEST}; run bless"]
    with open(MANIFEST) as f:
        blessed = [ln.strip() for ln in f if ln.strip()]
    live = core.package_manifest()

    def as_map(rows):
        out = {}
        for r in rows:
            name, _, ver = r.partition("==")
            out[name.lower()] = ver
        return out

    b, lv = as_map(blessed), as_map(live)
    lines = []
    for name in sorted(set(b) | set(lv)):
        ov, nv = b.get(name), lv.get(name)
        if ov == nv:
            continue
        if ov is None:
            lines.append(f"  + {name} {nv}  (added since bless)")
        elif nv is None:
            lines.append(f"  - {name} {ov}  (removed since bless)")
        else:
            lines.append(f"  ~ {name} {ov} -> {nv}")
    return bool(lines), lines


def cmd_env(args) -> int:
    """What has moved in the environment since the baselines were blessed."""
    differs, lines = environment_drift()
    if not os.path.exists(MANIFEST):
        print(lines[0])
        return 1
    if not differs:
        print(f"environment matches the blessed manifest "
              f"({len(core.package_manifest())} packages)")
        return 0
    print(f"environment differs from {MANIFEST}:\n")
    for ln in lines:
        print(ln)
    print(f"\n{len(lines)} package(s) differ. This is reported, not fatal: a "
          f"check will still run and will\nsay so. Use `check --strict-env` to "
          f"refuse instead, or re-bless to accept the\ncurrent environment as "
          f"the reference.")
    return 1


def cmd_verify(args) -> int:
    """Do all baselines in a set agree about what produced them?

    A baseline set is meant to be one snapshot of one build. Nothing enforces
    that: `bless` writes entries one at a time over the better part of an hour,
    and anything that changes underneath it silently splits the set.

    This exists because the per-entry warning could not catch the real case. The
    suite dirtied its *own* tree -- baselines live inside the repo whose
    provenance is recorded, so the second entry saw the first one's output --
    and every entry disagreed with every other about the state it came from. No
    amount of operator discipline would have prevented that, and only comparing
    the finished set across entries revealed it.
    """
    import glob
    from collections import defaultdict

    fields = ("src.plugin", "src.vllm", "src.exllamav3")
    ok = True

    def check(paths, label) -> bool:
        if not paths:
            print(f"{label}: no baselines")
            return True
        groups, missing = defaultdict(list), []
        for p in sorted(paths):
            env = (json.load(open(p)).get("environment") or {})
            if not env:
                missing.append(os.path.basename(p))
                continue
            key = tuple(json.dumps(env.get(f), sort_keys=True) for f in fields)
            groups[key].append(os.path.basename(p))
        good = not missing and len(groups) == 1
        extra = f" + {len(missing)} with none" if missing else ""
        print(f"\n{label}: {len(paths)} baselines, {len(groups)} distinct "
              f"provenance(s){extra}  -> {'OK' if good else 'MIXED'}")
        for name in missing:
            print(f"   !! no provenance recorded: {name}")
        for key, names in groups.items():
            env = {f: json.loads(v) for f, v in zip(fields, key)}
            print("   " + "  ".join(
                f"{f.removeprefix('src.')}={(env[f] or {}).get('describe')}"
                f"/dirty={(env[f] or {}).get('dirty_files')}" for f in fields))
            if len(groups) > 1:
                for n in names:
                    print(f"      - {n}")
        return good

    ok &= check(glob.glob(os.path.join(EXPECTED, "*.json")), "correctness")
    for d in sorted(glob.glob(os.path.join(PERF_EXPECTED, "*"))):
        if os.path.isdir(d):
            ok &= check(glob.glob(os.path.join(d, "*.json")),
                        f"perf [{os.path.basename(d)}]")

    print("\n" + ("ALL CONSISTENT" if ok else
                  "INCONSISTENT -- this set is a mixture of builds, so a check "
                  "against it compares against no single thing. Re-bless."))
    return 0 if ok else 1


def cmd_list(args) -> int:
    for e in suite.by_tier(args.tier):
        print(f"{e.name}  [{e.tier}]")
        derived = f" fixture={e.fixture}" if e.fixture else ""
        if e.kv_cache_dtype:
            derived += f" kv={e.kv_cache_dtype}"
        if e.speculative_config:
            derived += f" spec={e.speculative_config.get('method')}"
        if e.language_model_only:
            derived += " lm-only"
        print(f"    {e.model}@{e.revision}  impl={e.model_impl} "
              f"{'eager' if e.enforce_eager else 'graphs'} "
              f"tp={e.tensor_parallel_size}{derived}")
        print(f"    {e.exercises}")
    return 0


def cmd_deps(args) -> int:
    """What a tier needs on disk: `repo@revision` per entry, and with --fetch the
    downloads, so a short-lived box finds a missing checkpoint before a bless
    does and not halfway through one."""
    from huggingface_hub import snapshot_download
    seen = {}
    for e in list(suite.by_tier(args.tier)) + list(suite.perf_by_tier(args.tier)):
        seen.setdefault((e.model, e.revision), []).append(e.name)
    for (model, rev), names in sorted(seen.items()):
        print(f"{model}@{rev}  ({len(names)} entr{'y' if len(names) == 1 else 'ies'})")
        if args.fetch:
            print(f"   -> {snapshot_download(model, revision=rev)}")
    return 0


def cmd_capture(args) -> int:
    run_entry(suite.by_name(args.entry), args.out, args.timeout)
    print(f"wrote {args.out}")
    return 0


def refuse_if_dirty(allow_dirty: bool = False) -> int:
    """A bless from a dirty tree records a state nobody can return to.

    `check` tolerates dirt -- comparing a work in progress against the baseline
    is the normal way to use it. `bless` is the opposite: it writes the
    reference every later run is judged against, so an uncommitted edit bakes a
    working state into `bench/expected/` that no checkout reproduces, and a
    later `check` cannot tell whether it disagrees with committed code or with
    a half-finished edit. Worse, editing *during* a long bless gives different
    entries different provenance, which is how this check first came to exist
    as a warning.

    It covers all three trees now, not just the plugin. A dirty vLLM used to be
    normal here, back when `patches/` lived in its working tree; both
    dependencies are pinned submodules since, so a dirty one means somebody
    edited a submodule without committing -- the drift that pinning them was
    meant to end, and precisely the state a durable baseline must not record.

    Only *tracked* modifications refuse. Untracked files are reported but do
    not block: an untracked `.py` inside a package really does change what a
    baseline means, but so does every scratch file, and this cannot tell the
    two apart without guessing. `--allow-dirty` overrides; provenance records
    the dirt either way, so the resulting baseline is at least self-describing.

    So the field to key on is `diff_sha`, which is `None` exactly when nothing
    tracked has been modified -- not `dirty_files`, which counts porcelain
    status lines and so includes untracked ones. bench/README.md has said that
    for as long as the fields have existed; this guard's first cut used the
    wrong one anyway, and refused on a tree whose only sin was a scratch file.
    """
    dirty, loose = {}, {}
    for name, path in core._source_trees().items():
        exclude = core._PROVENANCE_EXCLUDE if name == "plugin" else ()
        prov = core.source_provenance(path, exclude) or {}
        if prov.get("diff_sha") is not None:
            dirty[name] = prov
        elif prov.get("untracked"):
            loose[name] = prov

    for name, prov in loose.items():
        print(f"  ! {name}: {prov['untracked']} untracked file(s) at "
              f"{prov.get('describe')} -- not blocking, but an untracked .py "
              f"inside a package still changes what this records.")

    if not dirty:
        return 0

    for name, prov in dirty.items():
        extra = (f", plus {prov['untracked']} untracked"
                 if prov.get("untracked") else "")
        print(f"  ! {name} tree has uncommitted changes at "
              f"{prov.get('describe')}: diff_sha {prov['diff_sha']}{extra}")

    if allow_dirty:
        print("    Blessing anyway (--allow-dirty). These baselines record a "
              "working state\n    that cannot be recovered later; do not edit "
              "the trees while this runs.")
        return 0

    print("\n  refusing to bless from a dirty tree. Commit first -- a baseline "
          "is a durable\n  reference, and one blessed from uncommitted code "
          "names a state no checkout\n  can return to. Pass --allow-dirty if "
          "you really mean it.")
    return 1


def cmd_freeze_tune(args) -> int:
    """Populate and commit the autotune fixture for this device.

    Deliberate and rare, like a bless: it decides which kernels every later run
    will use, so it should happen when someone chose to, not as the side effect of
    a cache that happened to be cold. Runs each entry once against an empty cache so
    the blob covers exactly the shapes the gate needs -- no more, since an unused
    entry is dead weight, and no less, since a missing one is tuned live and
    reintroduces the nondeterminism this exists to remove.
    """
    import tempfile

    key = tune_key()
    dest = tune_fixture()
    print(f"freezing autotune for {key}\n  -> {dest}")
    print("  every entry below tunes from empty; that is what is being captured\n")
    with tempfile.TemporaryDirectory() as tmp:
        root = os.path.join(tmp, "caches")
        blob = os.path.join(root, "exllamav3_autotune", TUNE_FILE)
        for e in suite.by_tier(args.tier):
            if e.known_broken:
                print(f"  -- {e.label}\n     ! known broken, skipped")
                continue
            try:
                # No fixture seeded: this run *is* the tuning pass.
                # Warmup on, so the freeze performs the same sequence `--cold`
                # measures. Note what this does *not* fix, since the comment here
                # first claimed it did: turning warmup on produced a byte-identical
                # blob, and the entry it was meant to help then tuned live anyway,
                # writing a different blob on each of two runs. The requested shapes
                # are not stable between runs -- vLLM sizing profiling batches from
                # free memory is the likeliest reason -- so no freeze from any fixed
                # sequence can be guaranteed complete. Warmup is kept because
                # matching the measured sequence is still the right shape for this
                # to have; tune_drift is what makes the residue visible.
                #
                # Drift is not reported here: nothing is seeded during a freeze, so
                # every entry tunes by construction. Saying so per entry would be an
                # alarm that always fires, which is how one stops being read.
                before = _blob_keys(blob)
                run_entry(e, os.path.join(tmp, f"{e.name}.json"), args.timeout,
                          cache_root=root, warmup=True, report_drift=False, seed_tune=False)
                # The blob only ever grows: an entry that loses records an earlier one
                # tuned means something rewrote it. Until this check existed, every
                # re-freeze copied the committed fixture over the blob at each entry's
                # start, so a "freeze" kept the old fixture plus the last entry's shapes
                lost = before - _blob_keys(blob)
                if lost:
                    print(f"\n{len(lost)} autotune record(s) from earlier entries vanished during "
                          f"{e.name}; the blob is being overwritten, refusing to freeze it")
                    return 1
            except SystemExit as exc:
                print(f"     ! capture failed, its shapes will be missing: {exc}")
        blob = os.path.join(root, "exllamav3_autotune", TUNE_FILE)
        if not os.path.exists(blob):
            print("\nno autotune cache was produced; nothing to freeze")
            return 1
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copyfile(blob, dest)
    print(f"\nfroze {os.path.getsize(dest)} bytes at {_blob_digest(dest)}")
    print("commit it: this is now what every check and bless will run.")
    return 0


def cmd_bless(args) -> int:
    import tempfile

    if refuse_if_dirty(getattr(args, "allow_dirty", False)):
        return 1
    os.makedirs(EXPECTED, exist_ok=True)
    blessed, refused = 0, []
    with tempfile.TemporaryDirectory() as tmp:
        # Always cold. A baseline is supposed to be reproducible somewhere other
        # than this machine, and a warm ambient cache is neither recorded by it nor
        # reconstructible from it.
        root, warmup, how = cache_policy(True, tmp)
        print(f"caches: {how}\n")
        for e in suite.by_tier(args.tier):
            if e.known_broken:
                print(f"  -- {e.label}\n     ! known broken, not blessed: "
                      f"{e.known_broken.splitlines()[0]}")
                continue
            if e.tp_reference:
                # Captured aside and installed only if it answers to its TP=1
                # sibling: a TP baseline is exactly where a bug gets recorded
                tmp_out = os.path.join(tmp, f"{e.name}.json")
                try:
                    fresh = run_entry(e, tmp_out, args.timeout, cache_root=root, warmup=warmup)
                except SystemExit:
                    # one entry that cannot capture must not hide the rest of the tier
                    print(f"     ! not blessed: capture failed (log printed above)")
                    refused.append(e.name)
                    continue
                problems = check_sibling(e, fresh)
                if problems:
                    print(f"     ! not blessed: diverges from TP=1 sibling")
                    for p in problems:
                        print(f"       - {p}")
                    refused.append(e.name)
                    continue
                shutil.copyfile(tmp_out, os.path.join(EXPECTED, f"{e.name}.json"))
            else:
                run_entry(e, os.path.join(EXPECTED, f"{e.name}.json"), args.timeout,
                          cache_root=root, warmup=warmup)
            blessed += 1
    # The manifest behind `environment()`'s pkg.digest: a digest says something
    # moved, this says what. One per bless, since a bless is one snapshot.
    try:
        with open(MANIFEST, "w") as f:
            f.write("\n".join(core.package_manifest()) + "\n")
    except Exception as exc:  # pragma: no cover
        print(f"     ! could not write environment manifest: {exc}")

    print(f"\nblessed {blessed} entries into {EXPECTED}")
    if refused:
        print(f"REFUSED {len(refused)}: {', '.join(refused)} -- no baseline written; "
              f"a TP entry that leaves its TP=1 sibling is a bug until shown otherwise")
    print("review the diff before committing -- blessing a real regression "
          "is how a gate stops working")
    return 1 if refused else 0


def cmd_check(args) -> int:
    import tempfile

    # Checked once, before anything loads: the environment is the same for every
    # entry, and discovering it after a 15-minute tier is a waste.
    differs, lines = environment_drift()
    if differs:
        print(f"environment differs from the blessed manifest "
              f"({len(lines)} package(s)):")
        for ln in lines[:8]:
            print(ln)
        if len(lines) > 8:
            print(f"  ... {len(lines) - 8} more; run `bench/run.py env` for all")
        if getattr(args, "strict_env", False):
            print("\nrefusing: --strict-env is set. Restore the environment, or "
                  "re-bless to accept\nthis one as the reference.")
            return 1
        print("  (reported, not fatal -- pass --strict-env to refuse)\n")

    failed = {}
    known = []
    entries = suite.by_tier(args.tier)
    with tempfile.TemporaryDirectory() as tmp:
        root, warmup, how = cache_policy(getattr(args, "cold", False), tmp)
        print(f"caches: {how}\n")
        for e in entries:
            if e.known_broken:
                # Still run it: the cheapest way to learn a known defect is
                # fixed is for its entry to stop failing.
                try:
                    run_entry(e, os.path.join(tmp, f"{e.name}.json"), args.timeout,
                              cache_root=root, warmup=warmup)
                except SystemExit:
                    known.append(e.name)
                    print(f"     known broken, as expected")
                    continue
                failed[e.name] = ["known_broken entry now captures cleanly -- "
                                  "clear known_broken and bless it"]
                continue
            baseline = os.path.join(EXPECTED, f"{e.name}.json")
            if not os.path.exists(baseline):
                print(f"  -- {e.label}\n     ! no baseline; run bless")
                failed[e.name] = ["no baseline recorded"]
                continue
            fresh = run_entry(e, os.path.join(tmp, f"{e.name}.json"), args.timeout,
                              cache_root=root, warmup=warmup)
            problems = check_entry(e, fresh, json.load(open(baseline))) + check_sibling(e, fresh)
            if problems:
                failed[e.name] = problems

    print()
    if known:
        print(f"known broken, not gated: {', '.join(known)}")
    if not failed:
        print(f"PASS: {len(entries) - len(known)} entries match baseline")
        return 0
    print(f"FAIL: {len(failed)}/{len(entries)} entries diverged from baseline")
    for name, problems in failed.items():
        print(f"  {name}")
        for p in problems:
            print(f"    - {p}")
    return 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--timeout", type=int, default=1800,
                    help="per-entry seconds; a hung EngineCore is contained here")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list"); p.add_argument("--tier", default="all")
    p.set_defaults(func=cmd_list)
    p = sub.add_parser("verify")
    p.set_defaults(func=cmd_verify)
    p = sub.add_parser("env")
    p.set_defaults(func=cmd_env)

    p = sub.add_parser("check"); p.add_argument("--tier", default="fast")
    p.add_argument("--cold", action="store_true",
                   help="empty caches plus a warmup run per entry, as bless always "
                        "does; slower, and the only mode whose result does not "
                        "depend on this machine's cache state")
    p.add_argument("--strict-env", action="store_true",
                   help="refuse to run if the environment differs from the "
                        "blessed manifest")
    p.set_defaults(func=cmd_check)
    p = sub.add_parser("freeze-tune"); p.add_argument("--tier", default="all")
    p.set_defaults(func=cmd_freeze_tune)
    p = sub.add_parser("bless"); p.add_argument("--tier", default="fast")
    p.add_argument("--allow-dirty", action="store_true",
                   help="bless even though a source tree has uncommitted "
                        "changes; the baselines will name a state no checkout "
                        "can return to")
    p.set_defaults(func=cmd_bless)
    p = sub.add_parser("deps"); p.add_argument("--tier", default="all")
    p.add_argument("--fetch", action="store_true", help="download what is listed")
    p.set_defaults(func=cmd_deps)
    p = sub.add_parser("capture"); p.add_argument("entry"); p.add_argument("out")
    p.set_defaults(func=cmd_capture)
    for name, fn in (("perf-check", cmd_perf_check), ("perf-bless", cmd_perf_bless)):
        p = sub.add_parser(name)
        p.add_argument("--tier", default="fast")
        p.add_argument("--reps", type=int, default=5)
        p.add_argument("--platform", default=None,
                       help="operator's name for this machine; perf baselines "
                            "are per-machine. Or set BENCH_PLATFORM.")
        p.add_argument("--allow-dirty", action="store_true",
                       help="bless even though a source tree has uncommitted "
                            "changes (ignored by perf-check)")
        p.set_defaults(func=fn)

    p = sub.add_parser("margin-check")
    p.add_argument("--entry", default=None, help="one margin entry by name; default all")
    p.add_argument("--keep", default=None, help="directory to keep the per-entry JSON in")
    p.set_defaults(func=cmd_margin_check)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
