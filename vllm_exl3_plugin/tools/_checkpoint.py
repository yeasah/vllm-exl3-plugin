"""Checkpoint metadata without weights: find the snapshot, read safetensors headers, local or from the Hub."""

from __future__ import annotations

import glob
import json
import os

#: Bytes per element, for sizing tensors the Hub describes by shape and dtype alone
DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I8": 1, "U8": 1,
               "I16": 2, "I32": 4, "I64": 8, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1}


class SnapshotNotFound(LookupError):
    """No local snapshot of the requested repo holds weights."""


def hub_cache() -> str:
    """The HF hub cache directory, honouring HF_HUB_CACHE and HF_HOME the way huggingface_hub does."""
    try:
        from huggingface_hub import constants

        return constants.HF_HUB_CACHE
    except ImportError:
        pass
    if os.environ.get("HF_HUB_CACHE"):
        return os.environ["HF_HUB_CACHE"]
    home = os.environ.get("HF_HOME") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "huggingface")
    return os.path.join(home, "hub")


def resolve(target: str, revision: str | None = None) -> str:
    """A directory as given, or the local snapshot of HF repo `target` at `revision` (a branch or
    tag the cache has a ref for, or a commit hash or unique prefix of one).

    Without `revision`, the snapshot that actually holds weights. A repo often has several
    snapshots: fetching one file at a different revision (a `processor_config.json`, say) leaves
    a snapshot directory containing only that file. Choosing by name would pick it about half
    the time, so choose by weight count instead. EXL3 repos publish one branch per bit rate,
    though, so with more than one cached that is an arbitrary pick: pass `revision`.
    """
    if os.path.isdir(target):
        if revision:
            raise ValueError(f"{target!r} is a directory; a revision applies to a repo id")
        return target
    repo = os.path.join(hub_cache(), "models--" + target.replace("/", "--"))
    if revision:
        try:
            with open(os.path.join(repo, "refs", revision)) as f:
                revision = f.read().strip()
        except OSError:
            pass                    # not a ref the cache knows, so a commit hash or prefix
        hits = glob.glob(os.path.join(repo, "snapshots", glob.escape(revision) + "*"))
        if len(hits) != 1:
            raise SnapshotNotFound(
                f"{'no' if not hits else 'ambiguous'} local snapshot of {target!r} at revision "
                f"{revision!r} under {hub_cache()}")
        if not glob.glob(os.path.join(hits[0], "*.safetensors")):
            raise SnapshotNotFound(f"the local snapshot of {target!r} at {revision!r} contains no safetensors")
        return hits[0]
    hits = sorted(glob.glob(os.path.join(repo, "snapshots", "*")))
    if not hits:
        raise SnapshotNotFound(f"no local snapshot for {target!r} under {hub_cache()}")
    n, best = max((len(glob.glob(os.path.join(h, "*.safetensors"))), h) for h in hits)
    if not n:
        raise SnapshotNotFound(f"no snapshot of {target!r} contains safetensors")
    return best


def local_tensors(d: str) -> dict[str, tuple[list[int], str, int]]:
    """Every tensor of the model in directory `d` as name -> (shape, dtype, bytes), from the headers alone: its
    weights and its n-gram tables, not other safetensors files beside them (`format.checkpoint_files`)."""
    from ..format import checkpoint_files

    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(d, "*.safetensors")))
    indexed = None
    try:
        with open(os.path.join(d, "model.safetensors.index.json")) as f:
            indexed = set(json.load(f)["weight_map"].values())
    except (OSError, ValueError, KeyError):
        pass
    out = {}
    for path in (os.path.join(d, n) for n in checkpoint_files(names, indexed)):
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(n))
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            a, b = meta["data_offsets"]
            out[name] = (meta["shape"], meta["dtype"], b - a)
    return out


def remote_tensors(repo: str, revision: str | None = None) -> dict[str, tuple[list[int], str, int]]:
    """`local_tensors` for a checkpoint that is not downloaded, via `HfApi.get_safetensors_metadata`:
    the Hub's supported call for reading tensor metadata without fetching weights. EXL3 repos publish
    one branch per bit rate and `main` often carries no weights at all, so `revision` usually matters.
    """
    from huggingface_hub import HfApi

    from ..format import NGRAM_FILE

    api = HfApi()
    meta = api.get_safetensors_metadata(repo, revision=revision)
    files = list(meta.files_metadata.values())
    # The Hub reads the index (or model.safetensors) only; the n-gram tables are the model's too
    try:
        if NGRAM_FILE in api.list_repo_files(repo, revision=revision):
            files.append(api.parse_safetensors_file_metadata(repo, NGRAM_FILE, revision=revision))
    except Exception:  # noqa: BLE001 - sizing without them beats failing the survey
        pass
    out = {}
    for f in files:
        for name, t in f.tensors.items():
            n = 1
            for s in t.shape:
                n *= s
            out[name] = (list(t.shape), t.dtype, n * DTYPE_BYTES.get(t.dtype.upper(), 2))
    return out


def load_config(d: str) -> dict:
    """config.json of directory `d`, or {} if there is none."""
    try:
        with open(os.path.join(d, "config.json")) as f:
            return json.load(f)
    except OSError:
        return {}


def remote_config(repo: str, revision: str | None = None) -> dict:
    """config.json of a Hub repo (one small file), or {} if it cannot be fetched."""
    try:
        from huggingface_hub import hf_hub_download

        with open(hf_hub_download(repo, "config.json", revision=revision)) as f:
            return json.load(f)
    except Exception:
        return {}


def tensors_for(target: str, remote: bool = False, revision: str | None = None):
    """(tensors, description of where they came from, config) for a local snapshot or a Hub repo."""
    if remote:
        return (remote_tensors(target, revision), f"{target}@{revision or 'main'} (hub metadata)",
                remote_config(target, revision))
    d = resolve(target, revision)
    return local_tensors(d), d, load_config(d)
