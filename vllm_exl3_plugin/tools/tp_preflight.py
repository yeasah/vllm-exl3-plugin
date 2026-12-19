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

Widths are judged where the plugin judges them: a routed expert by its stored
width, which the plugin slices itself; a dense MLP and the vocabulary by vLLM's
width (config.json's, when its padding matches what is stored), since vLLM sizes
those layers. An MLP intermediate that is whole blocks but does not split into
equal ones is dealt out unevenly (`tp-uneven-blocks`): exact, with the busiest
rank setting the latency. A dense MLP only splits that way under an activation
that pairs channels alone, which the plugin checks at load; config.json names
the activation but not vLLM's layer for it, so an unfamiliar one is provisional.

Exit status: 0 if every listed degree is usable, 1 if any is blocked, 3 if none
is blocked but one depends on an activation config.json does not settle, 2 if
the checkpoint has no EXL3 tensors to judge.
"""

from __future__ import annotations

import argparse
import json
import re
import sys

from vllm_exl3_plugin import format, parts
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

#: Routed experts: the plugin's MoE op slices the stored intermediate itself, unevenly where it must
#: (`fused_moe._tp_shard`), and nothing in vLLM sees the per-rank width.
ROUTED_EXPERT = re.compile(r"\.experts\.N\.(gate_proj|up_proj|down_proj)$")

#: A dense (or shared-expert) MLP: vLLM builds gate_up and down from config.json's width, and the plugin
#: deals that width out unevenly when equal shards would cut a block (`EXL3LinearMethod._uneven_mlp`)
MLP = re.compile(r"\.(gate_proj|up_proj|down_proj)$")

#: config.json activations vLLM runs as one of `linear.UNEVEN_SAFE_ACTIVATIONS` (SiluAndMul, GeluAndMul):
#: each acts on a (gate, up) channel pair alone, so an uneven split gives the same values
UNEVEN_SAFE_HF_ACTIVATIONS = frozenset({"silu", "swish", "gelu", "gelu_pytorch_tanh"})

#: Key/value projections: at a degree of at least the KV head count, vLLM replicates whole heads instead
#: of splitting them (`QKVParallelLinear`), so each rank holds one head however many ranks there are
KV_PROJ = re.compile(r"\.(k_proj|v_proj)$")

DEFAULT_DEGREES = (2, 4, 8)


def _text_config(config: dict) -> dict:
    return {**config, **(config.get("text_config") or {})}


def mlp_activation(config: dict) -> str:
    """Whether a dense MLP may split unevenly under this config: "safe", "unsafe" (Gemma3n's activation
    sparsity takes a top-k across the whole intermediate) or "unknown"."""
    c = _text_config(config)
    if any(c.get("activation_sparsity_pattern") or ()):
        return "unsafe"
    act = c.get("hidden_activation") or c.get("hidden_act")
    return "safe" if act in UNEVEN_SAFE_HF_ACTIVATIONS else "unknown"


def _vllm_width(stored: int, candidate) -> int:
    """vLLM's width for a dimension stored `stored` wide: config.json's `candidate` when exllamav3's padding
    of it is what was stored, else the stored width (the config describes some other tensor)."""
    if isinstance(candidate, int) and format.pad_dim(candidate) == stored:
        return candidate
    return stored


def trellis_shapes(tensors: dict) -> dict[str, list[int]]:
    """Every `<module>.trellis` shape, keyed by module, from `_checkpoint` tensor metadata."""
    return {name[: -len(".trellis")]: list(shape)
            for name, (shape, _, _) in tensors.items() if name.endswith(".trellis")}


def preflight(shapes: dict[str, list[int]], degrees=DEFAULT_DEGREES, config: dict | None = None) -> dict:
    """Judge every distinct quantized shape at each degree.

    Returns `{"tensors", "shapes": [...], "degrees": {tp: {...}}, "fused", "activation"}`.
    Each shape row has `module` (layer and expert indices collapsed to N), `count`, `in`, `out`
    and `axis`: "col" or "row" with `size` (the width split, vLLM's where it sizes the layer),
    `stored` (the stored width) and `verdicts` ({tp: "ok" | "uneven" | "uneven?" | "no"}, where
    "uneven?" waits on the activation), "fused" for a fused-output-shard tensor, "replicated" for a
    vision tower's (`parts.Part.VISION`), or "unclassified"
    for one this tool does not know how vLLM splits. `tables` lists trellis-coded embedding tables,
    which are looked up by row and not judged. Each degree has `usable`, `blocked` (tensors
    that cannot split), `uneven` (tensors dealt out unevenly), `busiest` (the busiest rank's width
    over an equal share, the latency an uneven split costs: 1.2 for 640 at TP=2) and `provisional`.
    """
    config = config or {}
    c = _text_config(config)
    activation = mlp_activation(config)

    # Collapse layer/expert indices: every layer has the same shapes, and a
    # 256-expert model would otherwise print 30k identical lines.
    groups: dict[tuple, int] = {}
    tables = []
    for name, shape in shapes.items():
        if len(shape) == 2:
            # A trellis-coded embedding table (`trellis_embed`): one code row per token, looked up rather
            # than multiplied, so no Hadamard block spans rows and the 128 rule does not apply
            tables.append(name)
            continue
        generic = re.sub(r"\.\d+\.", ".N.", re.sub(r"\.\d+\.", ".N.", name))
        in_f, out_f = format.dims_from_trellis_shape(shape)
        key = (generic, in_f, out_f)
        groups[key] = groups.get(key, 0) + 1

    rows = []
    degree = {tp: {"usable": True, "blocked": 0, "uneven": 0, "busiest": 1.0, "provisional": False}
              for tp in degrees}
    fused = 0
    for (generic, in_f, out_f), count in sorted(groups.items()):
        row = {"module": generic, "count": count, "in": in_f, "out": out_f}
        rows.append(row)
        if FUSED_MULTI_SHARD.search(generic):
            row["axis"] = "fused"
            fused += count
            continue
        if parts.part_of(generic, config) is parts.Part.VISION:
            # The plugin replicates a vision tower on every rank (`plugin._wants_encoder_dp`), so it never splits
            row["axis"] = "replicated"
            continue
        if COLUMN.search(generic):
            row["axis"], row["stored"] = "col", out_f
        elif ROW.search(generic):
            row["axis"], row["stored"] = "row", in_f
        else:
            row["axis"] = "unclassified"
            continue

        size, uneven = row["stored"], False
        if ROUTED_EXPERT.search(generic):
            uneven = True
        elif MLP.search(generic):
            key = "shared_expert_intermediate_size" if "shared_expert" in generic else "intermediate_size"
            size = _vllm_width(size, c.get(key))
            uneven = activation != "unsafe"
        elif generic.endswith("lm_head"):
            size = _vllm_width(size, c.get("vocab_size"))
        row["size"] = size

        row["verdicts"] = {}
        for tp in degrees:
            d = degree[tp]
            try:
                kv = c.get("num_key_value_heads")
                if generic.endswith("lm_head"):
                    format.check_vocab_split(format.vllm_vocab_width(size, tp), tp)
                    kind = "even"
                elif KV_PROJ.search(generic) and isinstance(kv, int) and tp >= kv and size % kv == 0:
                    if tp % kv:
                        raise format.EXL3FormatError(f"{kv} KV heads do not replicate evenly over {tp} ranks")
                    kind = format.split_kind(size // kv * tp, tp, generic)    # one whole head per rank
                else:
                    kind = format.split_kind(size, tp, generic, uneven=uneven)
            except format.EXL3FormatError:
                row["verdicts"][tp] = "no"
                d["usable"] = False
                d["blocked"] += count
                continue
            if kind == "even":
                row["verdicts"][tp] = "ok"
                continue
            provisional = not ROUTED_EXPERT.search(generic) and activation == "unknown"
            row["verdicts"][tp] = "uneven?" if provisional else "uneven"
            d["provisional"] |= provisional
            d["uneven"] += count
            first, last = format.uneven_bounds(size, 0, tp)       # rank 0 takes the extra blocks
            d["busiest"] = max(d["busiest"], (last - first) * tp / size)
    return {"tensors": len(shapes), "shapes": rows, "degrees": degree, "fused": fused,
            "tables": sorted(tables), "activation": activation}


_CELL = {"ok": "ok", "no": "NO", "uneven": "unev", "uneven?": "unev?"}


def report(target: str, where: str, result: dict) -> None:
    print(f"{target}\n  {where}\n  {result['tensors']} quantized tensors, "
          f"{len(result['shapes'])} distinct shapes\n")
    for row in result["shapes"]:
        generic = row["module"]
        if row["axis"] == "fused":
            print(f"  fus {generic:<52} {row['out']:>6}  fused output shards, "
                  "TP path verified on one checkpoint only")
        elif row["axis"] == "replicated":
            print(f"  rep {generic:<52} {row['out']:>6}  vision tower, replicated on every rank: not split")
        elif row["axis"] == "unclassified":
            print(f"  ?   {generic}  in={row['in']} out={row['out']}  UNCLASSIFIED")
        else:
            cells = "  ".join(f"tp{tp}:{_CELL[v]}" for tp, v in row["verdicts"].items())
            note = f"  (stored {row['stored']})" if row["size"] != row["stored"] else ""
            print(f"  {row['axis']} {generic:<52} {row['size']:>6}  {cells}{note}")

    for name in result["tables"]:
        print(f"  tbl {name}  embedding table, looked up by row: not judged")

    print()
    for tp, d in result["degrees"].items():
        if d["blocked"]:
            verdict = f"BLOCKED ({d['blocked']} tensors cannot split)"
        elif d["provisional"]:
            verdict = ("PROVISIONAL: an MLP splits unevenly, which needs an activation that pairs "
                       "channels alone; config.json's is unfamiliar, the load decides")
        elif d["uneven"]:
            verdict = (f"USABLE, uneven ({d['uneven']} tensors dealt by whole blocks; the busiest "
                       f"rank carries {d['busiest']:.2f}x an equal share)")
        else:
            verdict = "USABLE"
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
    ap.add_argument("--revision", default=None,
                    help="branch, tag or commit: of the Hub repo, or of the local cache (EXL3 repos "
                    "keep one branch per bit rate)")
    ap.add_argument("--json", action="store_true", help="emit the verdicts as JSON")
    args = ap.parse_args(argv)

    try:
        tensors, where, config = _checkpoint.tensors_for(args.target, args.remote, args.revision)
    except (_checkpoint.SnapshotNotFound, ValueError) as e:
        ap.exit(2, f"{ap.prog}: {e}\n")
    shapes = trellis_shapes(tensors)
    if not shapes:
        ap.exit(2, f"{ap.prog}: no EXL3 trellis tensors under {where}\n")
    result = preflight(shapes, args.degrees or DEFAULT_DEGREES, config)
    if args.json:
        print(json.dumps({"target": args.target, "where": where, **result}, indent=2))
    else:
        report(args.target, where, result)
    degrees = result["degrees"].values()
    if not all(d["usable"] for d in degrees):
        return 1
    return 3 if any(d["provisional"] for d in degrees) else 0


if __name__ == "__main__":
    sys.exit(main())
