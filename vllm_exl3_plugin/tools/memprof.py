#!/usr/bin/env python3
"""Attribute a torch CUDA memory snapshot's *peak* to the call sites that formed it.

`torch.cuda.memory._dump_snapshot()` writes every allocation with its stack, but
pytorch.org/memory_viz is built for finding leaks in a flat profile: it cannot exclude the
static weights that dominate the scale, its default filtering hides exactly the small
transients of interest, and at a million entries it stops being usable at all.

What actually matters for sizing a serving margin is narrower: at the moment of peak
usage, what was live, and which code allocated it. This walks the trace once, finds that
moment, and attributes it -- then separately ranks call sites by the largest single
allocation each ever made, which is what a margin has to cover.

    exl3-memprof snapshot.pickle [--device N] [--depth 2] [--top 15] [--json]

The snapshot is a pickle: only point this at snapshots you produced yourself.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import defaultdict

#: Frames to step over when naming a call site. The snapshot interleaves C++ unwind
#: entries (filename "??") with Python ones, and the C++ ones are always on top -- naming a
#: site by frame 0 labels every allocation in the process
#: `torch::CapturedTraceback::gather`, which is how this first ran. Python frames only.
SKIP = ("torch/_ops.py", "torch/_dynamo", "torch/_inductor", "torch/nn/modules/module.py",
        "torch/_subclasses", "torch/utils/_", "torch/_compile.py", "torch/_library")


def site(frames, depth):
    """First few *Python* frames that are not allocator/dispatch plumbing."""
    out = []
    for f in frames or ():
        fn = f.get("filename", "")
        if not fn.endswith(".py"):
            continue
        if any(s in fn for s in SKIP):
            continue
        short = fn.rsplit("/", 2)
        short = "/".join(short[-2:]) if len(short) > 1 else fn
        out.append(f"{short}:{f.get('line')} {f.get('name')}")
        if len(out) >= depth:
            break
    return " <- ".join(out) or "<no frames>"


def analyze(snap: dict, device: int = 0, depth: int = 2) -> dict:
    """Peak of one device's trace and what formed it.

    Returns `entries`, `peak` (bytes), `peak_index`, `live_at_peak` (block count), `at_peak`
    ({site: bytes live at the peak}) and `biggest` ({site: (largest single allocation, count)}).
    """
    traces = snap["device_traces"]
    if not 0 <= device < len(traces):
        raise ValueError(f"snapshot has traces for {len(traces)} device(s), not device {device}")
    trace = traces[device]
    live, cur, peak, peak_i = {}, 0, 0, 0
    biggest = defaultdict(int)   # call site -> largest single allocation
    count = defaultdict(int)
    for i, e in enumerate(trace):
        a = e["action"]
        if a == "alloc":
            live[e["addr"]] = e
            cur += e["size"]
            if cur > peak:
                peak, peak_i = cur, i
            s = site(e.get("frames"), depth)
            biggest[s] = max(biggest[s], e["size"])
            count[s] += 1
        elif a in ("free_completed", "free_requested"):
            v = live.pop(e["addr"], None)
            if v is not None:
                cur -= v["size"]

    # replay to the peak to see what was live there
    live = {}
    for e in trace[: peak_i + 1]:
        if e["action"] == "alloc":
            live[e["addr"]] = e
        elif e["action"] in ("free_completed", "free_requested"):
            live.pop(e["addr"], None)
    at_peak = defaultdict(int)
    for v in live.values():
        at_peak[site(v.get("frames"), depth)] += v["size"]
    return {
        "entries": len(trace),
        "peak": peak,
        "peak_index": peak_i,
        "live_at_peak": len(live),
        "at_peak": dict(sorted(at_peak.items(), key=lambda kv: -kv[1])),
        "biggest": {s: (b, count[s]) for s, b in sorted(biggest.items(), key=lambda kv: -kv[1])},
    }


def report(r: dict, top: int, min_mib: float) -> None:
    M = 1024 ** 2
    print(f"trace entries      {r['entries']:,}")
    print(f"peak live          {r['peak'] / 1024**3:.3f} GiB  (entry {r['peak_index']:,})")
    print(f"live blocks there  {r['live_at_peak']:,}\n")

    print(f"=== composition of the peak (top {top}) ===")
    for s, b in list(r["at_peak"].items())[:top]:
        print(f"{b/M:9.1f} MiB  {s}")

    print(f"\n=== largest single allocation per call site (top {top}, >= {min_mib} MiB) ===")
    rows = [(b, n, s) for s, (b, n) in r["biggest"].items() if b >= min_mib * M]
    for b, n, s in rows[:top]:
        print(f"{b/M:9.1f} MiB  x{n:<7d} {s}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("snapshot", help="pickle from torch.cuda.memory._dump_snapshot()")
    ap.add_argument("--device", type=int, default=0, help="which device's trace to read")
    ap.add_argument("--depth", type=int, default=2, help="stack frames per call site")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--min-mib", type=float, default=1.0,
                    help="ignore allocations smaller than this when ranking")
    ap.add_argument("--json", action="store_true", help="emit the full attribution as JSON")
    args = ap.parse_args(argv)

    with open(args.snapshot, "rb") as f:
        snap = pickle.load(f)
    try:
        r = analyze(snap, args.device, args.depth)
    except ValueError as e:
        ap.exit(2, f"{ap.prog}: {e}\n")
    if args.json:
        print(json.dumps(r, indent=2))
    else:
        report(r, args.top, args.min_mib)
    return 0


if __name__ == "__main__":
    sys.exit(main())
