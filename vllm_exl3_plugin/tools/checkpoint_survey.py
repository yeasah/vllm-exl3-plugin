#!/usr/bin/env python3
"""What is in this checkpoint, and what will it cost to serve — before downloading it.

    exl3-checkpoint-survey <snapshot-dir-or-hf-repo>
    exl3-checkpoint-survey <hf-repo> --remote --revision 4.00bpw

Reads safetensors headers only — no weights, no GPU, no vLLM — and sorts every stored
tensor into what this plugin knows how to serve, what it deliberately never loads, and
**what it does not recognize at all**. That last bucket is the point: an unfamiliar tensor
family is a reliable predictor of real work, and finding it before spending the bandwidth
is worth more than finding it afterwards.

`--remote` answers the same question for a checkpoint that is not downloaded, via
`HfApi.get_safetensors_metadata` — the Hub's supported call for reading tensor metadata
without fetching weights.

**It screens storage, not architecture.** A clean report means nothing here is stored in a
way the plugin cannot read. It says nothing about whether vLLM implements the architecture,
whether hybrid or MoE layers need handling, or whether the attention head dim has a flash
path. A dirty report reliably predicts format work; a clean one only rules that class out.

Exit status: 0 if every stored tensor is recognized, 1 if some substantial tensor is not.
"""

from __future__ import annotations

import argparse
import json
import sys

from vllm_exl3_plugin import format, parts
from vllm_exl3_plugin.tools import _checkpoint

#: Stored for a model this plugin serves text-only; real bytes that never reach VRAM.
NEVER_LOADED = frozenset({parts.Part.VISION, parts.Part.AUDIO, parts.Part.DRAFTER})

#: Below this, an unrecognized tensor is a curiosity rather than a workload: state-space
#: layers carry a handful of per-head scalars that no quantization format touches. Above
#: it, something substantial is stored in a way this plugin cannot read.
NOTEWORTHY = 1 << 20

#: Tiny and kept at full precision by every format.
SMALL_FRY = (".bias", "_bias", "norm", "router", "gate_inp")

BUCKETS = {
    "exl3": "EXL3-quantized modules",
    "blockq": "block-quantized embedding",
    "dense": "dense (unquantized) tensors",
    "small": "norms, biases, router gates",
    "never_loaded": "never loaded when serving text",
    "unrecognized": "NOT RECOGNIZED",
}

#: bpw of a blockq embedding (4-bit codes plus scales), for the recoverable-bytes estimate
_BLOCKQ_BPW = 4.53


def module_of(name: str) -> tuple[str, str | None]:
    for suf in format.EXL3_SUFFIXES + format.BLOCKQ_SUFFIXES + (".weight",):
        if name.endswith(suf):
            return name[: -len(suf)], suf.lstrip(".")
    return name, None


def survey(tensors: dict) -> dict:
    """Group `_checkpoint` tensor metadata by module and sort the modules into `BUCKETS`."""
    modules: dict[str, dict] = {}
    for name, (shape, dtype, nbytes) in tensors.items():
        key, suffix = module_of(name)
        m = modules.setdefault(key, {"bytes": 0, "suffixes": set(), "shape": None,
                                     "unknown": []})
        m["bytes"] += nbytes
        if suffix:
            m["suffixes"].add(suffix)
            if suffix in ("weight", "bq_q"):
                m["shape"] = shape
        else:
            # No recognized suffix at all. Common and harmless for state-space layers,
            # whose parameters *are* the tensor (`A_log`, `D`, `dt_bias`, `conv1d`),
            # so judge these by size rather than by name.
            m["unknown"].append((name, shape, nbytes))
    buckets = {k: {"bytes": 0, "modules": []} for k in BUCKETS}

    def put(b, key, nbytes):
        buckets[b]["bytes"] += nbytes
        buckets[b]["modules"].append(key)

    for key, m in modules.items():
        if parts.part_of(key) in NEVER_LOADED:
            put("never_loaded", key, m["bytes"])
        elif "trellis" in m["suffixes"]:
            put("exl3", key, m["bytes"])
        elif "bq_q" in m["suffixes"]:
            put("blockq", key, m["bytes"])
        elif any(k in key for k in SMALL_FRY) or (m["shape"] and len(m["shape"]) < 2):
            put("small", key, m["bytes"])
        elif m["unknown"] and m["bytes"] >= NOTEWORTHY:
            put("unrecognized", key, m["bytes"])
        elif m["unknown"]:
            put("small", key, m["bytes"])
        elif "weight" in m["suffixes"]:
            put("dense", key, m["bytes"])
        else:
            put("unrecognized", key, m["bytes"])
    return {"modules": modules, "buckets": buckets}


def summarize(tensors: dict, config: dict | None = None) -> dict:
    """The survey reduced to plain data: what the report prints, and what `--json` emits.

    `buckets` maps each `BUCKETS` key to bytes, module count and the largest modules; `embedding`
    says whether the embedding is dense, packed or tied and what quantizing it would recover;
    `unrecognized_families` totals tensors with no suffix this plugin knows, by final name part;
    `clean` is False when a substantial tensor is stored in a way this plugin cannot read.
    """
    config = config or {}
    s = survey(tensors)
    mods = s["modules"]
    total = sum(b["bytes"] for b in s["buckets"].values())
    buckets = {
        k: {"bytes": b["bytes"], "modules": len(b["modules"]),
            "largest": [(key, mods[key]["bytes"]) for key in
                        sorted(b["modules"], key=lambda x: -mods[x]["bytes"])[:6]]}
        for k, b in s["buckets"].items()
    }

    # The embed/head tax this project exists to remove
    embed = next((k for k in mods if k.endswith("embed_tokens")), None)
    head = next((k for k in mods if k.endswith("lm_head")), None)
    tied = bool(config.get("tie_word_embeddings",
                           (config.get("text_config") or {}).get("tie_word_embeddings")))
    embedding = None
    if embed:
        m = mods[embed]
        packed = "bq_q" in m["suffixes"]
        is_exl3 = bool(s["buckets"]["exl3"]["modules"])
        embedding = {
            "module": embed, "bytes": m["bytes"], "share": m["bytes"] / total if total else 0.0,
            "packed": packed, "tied": tied, "exl3_body": is_exl3,
            # Only worth quantizing if the body is something this plugin serves and nothing
            # else already stands in for it (a tied model serves it from the quantized head)
            "recoverable": (m["bytes"] * (1 - _BLOCKQ_BPW / 16)
                            if is_exl3 and not packed and not tied else 0),
            "head_bytes": mods[head]["bytes"] if head and tied else None,
        }

    families: dict[str, list[int]] = {}
    for m in mods.values():
        for name, _shape, nbytes in m["unknown"]:
            e = families.setdefault(name.split(".")[-1], [0, 0])
            e[0] += 1
            e[1] += nbytes
    return {
        "tensors": len(tensors),
        "bytes": total,
        "buckets": buckets,
        "embedding": embedding,
        "unrecognized_families": {
            fam: {"count": n, "bytes": b, "negligible": b < NOTEWORTHY}
            for fam, (n, b) in sorted(families.items(), key=lambda kv: -kv[1][1])},
        "clean": not s["buckets"]["unrecognized"]["modules"],
    }


def report(where: str, r: dict) -> None:
    G = 2**30
    print(f" -- {where}")
    print(f" -- {r['tensors']} tensors, {r['bytes'] / G:.2f} GiB\n")

    for k, label in BUCKETS.items():
        b = r["buckets"][k]
        if not b["modules"]:
            continue
        print(f"{b['bytes'] / G:8.3f} GiB  {b['modules']:5d} modules  {label}")
        if k in ("dense", "never_loaded", "unrecognized"):
            for key, nbytes in b["largest"]:
                print(f"{nbytes / G:8.3f} GiB          {key}")

    e = r["embedding"]
    if e:
        print(f"\n embedding: {e['bytes'] / G:.3f} GiB ({e['share'] * 100:.1f}% of the checkpoint), "
              f"{'block-quantized already' if e['packed'] else 'DENSE'}"
              f"{', tied' if e['tied'] else ''}")
        # Only advise on the embedding if the body is something this plugin serves;
        # otherwise it reads as a plan for a checkpoint that will not load at all.
        if not e["exl3_body"]:
            print("            -> not an EXL3 body, so the embedding is moot here")
        elif e["recoverable"]:
            print("            -> the plugin repo's tools/quantize_embedding.py applies "
                  f"(~{e['recoverable'] / G:.2f} GiB recoverable)")
        elif not e["packed"] and e["tied"]:
            print("            -> served from the quantized lm_head, no tooling needed")
        if e["head_bytes"] is not None:
            print(f" lm_head:   {e['head_bytes'] / G:.3f} GiB, redundant (tied model; never loaded)")

    if r["unrecognized_families"]:
        print("\n unrecognized tensor families (no suffix this plugin knows):")
        for fam, f in r["unrecognized_families"].items():
            note = "  (negligible)" if f["negligible"] else ""
            print(f"   {fam:24s} x{f['count']:<5d} {f['bytes'] / 2**20:8.2f} MiB{note}")

    bad = r["buckets"]["unrecognized"]
    print()
    if not r["clean"]:
        print(f" !! {bad['bytes'] / G:.3f} GiB across {bad['modules']} modules is "
              "stored in a way this plugin does not recognize.")
        print("    Expect real work before this checkpoint serves.")
    else:
        print(" -- every stored tensor is recognized. Note this screens *storage* only:")
        print("    architecture support, hybrid/MoE handling and attention head dims are")
        print("    separate questions. See exl3-tp-preflight for splittability.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", help="snapshot directory, or HF repo id (local cache, or --remote)")
    ap.add_argument("--remote", action="store_true", help="read metadata from the Hub")
    ap.add_argument("--revision", default=None,
                    help="branch, tag or commit: of the Hub repo, or of the local cache (EXL3 repos "
                    "keep one branch per bit rate)")
    ap.add_argument("--json", action="store_true", help="emit the summary as JSON")
    args = ap.parse_args(argv)

    try:
        tensors, where, config = _checkpoint.tensors_for(args.target, args.remote, args.revision)
    except (_checkpoint.SnapshotNotFound, ValueError) as e:
        ap.exit(2, f"{ap.prog}: {e}\n")
    r = summarize(tensors, config)
    if args.json:
        print(json.dumps({"target": args.target, "where": where, **r}, indent=2))
    else:
        report(where, r)
    return 0 if r["clean"] else 1


if __name__ == "__main__":
    sys.exit(main())
