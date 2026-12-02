#!/usr/bin/env python3
"""Which tensor-parallel degrees can this checkpoint actually be split at?

EXL3's Hadamard transform is block-diagonal in blocks of 128, so a tensor may
only be cut on a multiple of 128 *per rank*. Whether that holds is a property of
the checkpoint's stored dimensions, which are not the model's: exllamav3 pads
before quantizing (gemma-4-26B stores a 768-wide expert intermediate where the
config says 704). So the answer differs per checkpoint in ways config.json does
not predict, and a bigger model is not a more divisible one.

This reads safetensors headers only -- no GPU, no weights, no vLLM -- so it can
be run before renting anything.

    exl3-tp-preflight <snapshot-dir-or-hf-repo-name> [tp ...]
    exl3-tp-preflight <hf-repo> --remote --revision 3.0bpw

`--remote` answers the question for a checkpoint that is not downloaded, via
`HfApi.get_safetensors_metadata`, the Hub's own supported call for reading
tensor metadata without fetching weights. It is deliberately *less* hub traffic
than the alternative: today the only way to learn whether a checkpoint is
TP-viable is to download all of it, so this replaces gigabytes with a few
kilobytes of header reads per model.

It takes one repo per invocation on purpose. Do not wrap it in an enumeration
over the Hub -- vetting a shortlist you already have is a different thing from
crawling, and only the first is intended here. Authentication is whatever
`huggingface_hub` already has (`HF_TOKEN`, or a stored `hf auth login`).

Exit status: 0 if every listed degree is usable, 1 if any is blocked, 2 if the
checkpoint has no EXL3 tensors to judge.
"""

from __future__ import annotations

import argparse
import json
import re
import sys

from vllm_exl3_plugin import format
from vllm_exl3_plugin.tools import _checkpoint

#: How each quantized module is split. Column = output dimension (the tensor's
#: `out_features`); row = input dimension. Anything unmatched is reported rather
#: than assumed, since guessing wrong here is exactly the silent-corruption case.
COLUMN = re.compile(
    r"\.(q_proj|k_proj|v_proj|gate_proj|up_proj|in_proj_qkv|in_proj_z|in_proj_qkvz)$"
    r"|(^|\.)lm_head$")
ROW = re.compile(r"\.(o_proj|down_proj|out_proj)$")

#: Stored tensors that vLLM hands over as a *tuple* of output shards, because it
#: merges them into a wider parameter than the checkpoint has (Qwen3.5's linear
#: attention fuses `in_proj_qkv` + `in_proj_z` into `in_proj_qkvz`, so the single
#: stored `in_proj_qkv` covers shards 0, 1 and 2).
#:
#: `EXL3Parameter._load_fused` composes that split with the tensor-parallel one
#: (`format.fused_shard_bounds`), so these no longer block TP. The path is
#: verified on hardware for Qwen3.5-35B-A3B at TP=2 and TP=4
#: (docs/tensor-parallel.md), but that is one checkpoint, so it is still called out
#: rather than passed over silently. It cannot be derived from the safetensors
#: headers, hence a list of known cases.
FUSED_MULTI_SHARD = re.compile(r"\.in_proj_qkv$")

DEFAULT_DEGREES = (2, 4, 8)


def trellis_shapes(tensors: dict) -> dict[str, list[int]]:
    """Every `<module>.trellis` shape, keyed by module, from `_checkpoint` tensor metadata."""
    return {name[: -len(".trellis")]: list(shape)
            for name, (shape, _, _) in tensors.items() if name.endswith(".trellis")}


def preflight(shapes: dict[str, list[int]], degrees=DEFAULT_DEGREES) -> dict:
    """Judge every distinct quantized shape at each degree.

    Returns `{"tensors", "shapes": [...], "degrees": {tp: {"usable", "blocked"}}, "fused"}`.
    Each shape row has `module` (layer and expert indices collapsed to N), `count`, `in`, `out`
    and `axis`: "col" or "row" with `size` (the width split) and `verdicts` ({tp: "ok" | "no"}),
    "fused" for a fused-output-shard tensor, or "unclassified" for one this tool does not know
    how vLLM splits.
    """
    # Collapse layer/expert indices: every layer has the same shapes, and a
    # 256-expert model would otherwise print 30k identical lines.
    groups: dict[tuple, int] = {}
    for name, shape in shapes.items():
        generic = re.sub(r"\.\d+\.", ".N.", re.sub(r"\.\d+\.", ".N.", name))
        in_f, out_f = format.dims_from_trellis_shape(shape)
        key = (generic, in_f, out_f)
        groups[key] = groups.get(key, 0) + 1

    rows = []
    blocked = {tp: 0 for tp in degrees}
    fused = 0
    for (generic, in_f, out_f), count in sorted(groups.items()):
        row = {"module": generic, "count": count, "in": in_f, "out": out_f}
        rows.append(row)
        if FUSED_MULTI_SHARD.search(generic):
            row["axis"] = "fused"
            fused += count
            continue
        if COLUMN.search(generic):
            row["axis"], row["size"] = "col", out_f
        elif ROW.search(generic):
            row["axis"], row["size"] = "row", in_f
        else:
            row["axis"] = "unclassified"
            continue
        row["verdicts"] = {}
        for tp in degrees:
            try:
                format.check_tp_split(row["size"], tp, generic)
                row["verdicts"][tp] = "ok"
            except format.EXL3FormatError:
                row["verdicts"][tp] = "no"
                blocked[tp] += count
    return {
        "tensors": len(shapes),
        "shapes": rows,
        "degrees": {tp: {"usable": not blocked[tp], "blocked": blocked[tp]} for tp in degrees},
        "fused": fused,
    }


def report(target: str, where: str, result: dict) -> None:
    print(f"{target}\n  {where}\n  {result['tensors']} quantized tensors, "
          f"{len(result['shapes'])} distinct shapes\n")
    for row in result["shapes"]:
        generic = row["module"]
        if row["axis"] == "fused":
            print(f"  fus {generic:<52} {row['out']:>6}  fused output shards, "
                  "TP path verified on one checkpoint only")
        elif row["axis"] == "unclassified":
            print(f"  ?   {generic}  in={row['in']} out={row['out']}  UNCLASSIFIED")
        else:
            cells = "  ".join(f"tp{tp}:{'ok' if v == 'ok' else 'NO'}" for tp, v in row["verdicts"].items())
            print(f"  {row['axis']} {generic:<52} {row['size']:>6}  {cells}")

    print()
    for tp, d in result["degrees"].items():
        verdict = f"BLOCKED ({d['blocked']} tensors cannot split)" if d["blocked"] else "USABLE"
        print(f"  TP={tp}: {verdict}")
    if result["fused"]:
        print(f"\n  {result['fused']} tensors carry fused output shards -- a vLLM packing"
              "\n  property, not a dimension one. _load_fused composes that split"
              "\n  with the TP split; verified token-identical to TP=1 at TP=2 and"
              "\n  TP=4 for Qwen3.5-35B-A3B (see docs/tensor-parallel.md), but that is one"
              "\n  checkpoint -- treat a TP verdict above as provisional until this"
              "\n  checkpoint specifically has been run.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", help="snapshot directory, or HF repo id (local cache, or --remote)")
    ap.add_argument("degrees", nargs="*", type=int, help=f"TP degrees to judge (default "
                    f"{' '.join(map(str, DEFAULT_DEGREES))})")
    ap.add_argument("--remote", action="store_true", help="read metadata from the Hub")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--json", action="store_true", help="emit the verdicts as JSON")
    args = ap.parse_args(argv)

    try:
        tensors, where, _ = _checkpoint.tensors_for(args.target, args.remote, args.revision)
    except _checkpoint.SnapshotNotFound as e:
        ap.exit(2, f"{ap.prog}: {e}\n")
    shapes = trellis_shapes(tensors)
    if not shapes:
        ap.exit(2, f"{ap.prog}: no EXL3 trellis tensors under {where}\n")
    result = preflight(shapes, args.degrees or DEFAULT_DEGREES)
    if args.json:
        print(json.dumps({"target": args.target, "where": where, **result}, indent=2))
    else:
        report(args.target, where, result)
    return 0 if all(d["usable"] for d in result["degrees"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
