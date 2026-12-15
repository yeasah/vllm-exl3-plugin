#!/usr/bin/env python3
"""Evaluation sets: the card's qbench data for every quant of a base model the appliance catalogs, not just ours.

One repo (`-r`, default yeasah/exl3-evals, a model repo) holds a directory per base model, <org>/<model>/, and an
index.json naming them. Each directory is the card's evaluation without the card: the same eval traces, the same
qb_<slice>.json rows, provenance for every scored checkpoint, and no analysis. Every scored quant is a member,
labelled ref:<repo>@<revision> (an EXL3 branch, a GGUF quant type, or a transformers checkpoint's revision), plus
baseline:<rev> where an uncalibrated sweep exists. Composite weights, ladders and thresholds are the reader's call.

The steps that need no ladder are quant.py's own (eval-traces, recall-slice, baseline). qbench differs:
  - members accumulate: a member scored once stays without being named again, and only the (member, slice)
    pairs without a row are scored. A row is never rescored because qbench's cache keying changed; only
    --rescore, --rescore-moved, or a new eval (docs/evalset.md "Fingerprint") replaces one.
  - the reference pass and noise floor run first, then the members in batches of --batch, every slice each.
    Weights a batch had to download are flagged and removed from the HF cache once no outstanding work needs
    them (after a failure they stay flagged, and a later successful run removes them), so a large model's
    catalog never holds more than one batch of checkpoints.
`import` seeds a set from a published card, `fetch` resumes one from the repo on another host, `status` reports
what is missing, stale or moved, `clean` removes what is rebuildable. See docs/evalset.md.
"""

import argparse
import datetime
import fnmatch
import hashlib
import json
import os
import re
import shutil
import socket
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import quant as Q   # noqa: E402
from huggingface_hub import HfApi, hf_hub_download, snapshot_download   # noqa: E402
from huggingface_hub import constants as hf_constants   # noqa: E402

#: The evaluation's structure: which slices, their sizes and seeds (quant.EVAL_SLICES, DIAG_SLICES, DIAG_N, EVAL_SEED),
#: the recall slice, RAW_SPEC. Bump it when any of those change in a way that makes old rows incomparable; a set
#: recorded under another version is refused rather than mixed (rescore it under the new one: a new eval)
EVALSET_VERSION = 1
EVAL_REPO = "yeasah/exl3-evals"
REFERENCE = "HF BF16"
NOISE_FLOOR = "Noise floor"
REF_GROUPS = ("reference", "noise_floor")
#: Files a configs-only resolve brings, and that eviction leaves: provenance and sizing read them, and they are small
KEEP_FILES = Q.TOKENIZER_FILES
WEIGHT_EXT = (".safetensors", ".bin", ".gguf", ".pt", ".pth")


class EvalJob(Q.Job):
    """quant.Job's paths for an evaluation set, <workdir>/<model>-evals: the same layout (main/, _traces/,
    _baseline/, logs/, base.json), so quant.py's eval-traces, recall-slice and baseline run on it unchanged.
    main/ is what is published, as <org>/<model>/ of the evaluation repo."""
    def __init__(self, args):
        super().__init__(args)
        self.name = f"{args.model.split('/')[1]}-evals"
        self.repo = args.repo
        self.path_in_repo = args.model
        self.dir = os.path.join(args.workdir, self.name)
        self.main = os.path.join(self.dir, "main")
        self.traces = os.path.join(self.dir, "_traces")
        self.cal_data = os.path.join(self.traces, "cal.safetensors")
        self.baseline = os.path.join(self.dir, "_baseline")
        self.generator = os.path.join(self.traces, "gen-8bpw-uncal")
        self.uncal_repo = None
        self.measure = self.hess = self.ownvoice = None
        self.members_file = os.path.join(self.main, "members.json")
        self.eval_file = os.path.join(self.main, "eval.json")
        self.evict_file = os.path.join(self.dir, "_evict.json")      # local only: what this host downloaded

    def revisions(self):
        return []           # no ladder of its own: everything scored is a member

    def qb(self, sl):
        return os.path.join(self.main, f"qb_{sl}.json")


def load(path, default):
    if os.path.isfile(path):
        with open(path) as f:
            return json.load(f)
    return default

def save(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)

def gib(n):
    return f"{(n or 0) / 2**30:.1f} GiB"

def short_key(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]


# ---- the evaluation's identity

def trace_sha(path):
    """What makes two eval traces the same eval: the token rows and the vocabulary they index. Not the file's bytes:
    publishing rewrites a trace's paths and indentation (quant.stage_main), and its `model` names a local path."""
    with open(path) as f:
        t = json.load(f)
    blob = json.dumps({"vocab_size": t.get("vocab_size"), "rows": t["rows"]}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()

def trace_rows(path):
    with open(path) as f:
        return len(json.load(f)["rows"])

def metrics_tag(x):
    """qbench's metrics version as its cache keys carry it, read from the source (importing it needs torch)"""
    src = open(os.path.join(x, "eval", "qbench", "measure.py")).read()
    m, r = (re.search(rf"^{k} = (\d+)", src, re.M) for k in ("METRICS_VERSION", "PER_ROW_VERSION"))
    return f"m{m.group(1)}r{r.group(1)}"

def present_slices(job):
    return [sl for sl in list(Q.EVAL_SLICES) + list(Q.DIAG_SLICES) + [Q.RECALL_SLICE]
            if os.path.isfile(job.eval_trace(sl))] + ["raw"]

def member_slices(label, slices):
    """The baseline enters only the scored slices, as on the card (it normalizes the composite)"""
    return [sl for sl in slices if not label.startswith("baseline:") or sl in Q.EVAL_SLICES]

def check_eval(job, x, write=True):
    """eval.json against what is on disk: the eval version, the base commit, and every recorded slice's trace. A new
    slice (the recall slice chosen after the first series) joins; a changed one is a new eval, refused. Returns the
    record, or None after saying why."""
    ev = load(job.eval_file, None)
    base = job.base_revision()
    shas = {sl: trace_sha(job.eval_trace(sl)) for sl in present_slices(job) if sl != "raw"}
    if ev is None:
        ev = {"evalset_version": EVALSET_VERSION, "base": {"repo": job.base_repo, "revision": base},
              "raw": Q.RAW_SPEC, "slices": [], "traces": {}, "reference_passes": {}, "created": Q.stamp()}
    problems = []
    if ev["evalset_version"] != EVALSET_VERSION:
        problems.append(f"recorded under eval version {ev['evalset_version']}, this is {EVALSET_VERSION}")
    if ev["base"]["revision"] != base:
        problems.append(f"base commit {ev['base']['revision'][:12]} recorded, {base[:12]} pinned (base.json)")
    if ev.get("raw") != Q.RAW_SPEC:
        problems.append(f"raw slice {ev.get('raw')} recorded, {Q.RAW_SPEC} now")
    # the version's structure, checked rather than assumed: cards published under earlier slice sizes (swe was 40
    # conversations) must not enter as this version. The recall slice's size is each model's own selection
    for sl in shas:
        want = Q.EVAL_SLICES[sl][0] if sl in Q.EVAL_SLICES else Q.DIAG_N if sl in Q.DIAG_SLICES else None
        rows = trace_rows(job.eval_trace(sl))
        if want is not None and rows != want:
            problems.append(f"eval trace {sl} has {rows} rows; eval version {EVALSET_VERSION} has {want}")
    for sl, sha in ev["traces"].items():
        if sl not in shas:
            problems.append(f"eval trace {sl} recorded but absent (fetch the set, or import its card)")
        elif shas[sl] != sha:
            problems.append(f"eval trace {sl} differs from the one recorded")
    if problems:
        print("=== this is not the evaluation the set was scored on:\n    " + "\n    ".join(problems) +
              "\n    A new eval rescores everything: start a fresh set (docs/evalset.md, \"Fingerprint\") ===")
        return None
    new = [sl for sl in shas if sl not in ev["traces"]]
    ev["traces"].update(shas)
    ev["slices"] = [sl for sl in present_slices(job)]
    ev["metrics_now"] = metrics_tag(x)
    if new:
        print(f"=== eval: slice(s) {', '.join(new)} join the set ===")
    if write:
        save(job.eval_file, ev)
    return ev

def note_reference_pass(ev, sl, row, origin):
    """The id of the reference pass a slice's rows were scored against: its self-score row, which a recomputed
    reference reproduces exactly only on the same numerics. One slice with several ids is reported, not refused."""
    pid = short_key({k: v for k, v in row.items() if k not in ("label", "group")})
    passes = ev.setdefault("reference_passes", {}).setdefault(sl, {})
    if pid not in passes:
        # an imported pass ran wherever the card was made: its host is unknown, its origin says where it came from
        passes[pid] = {"at": Q.stamp(), "host": socket.gethostname() if origin == "scored" else None, "origin": origin}
    return pid


# ---- members

def label_repo(label):
    """ref:<repo>@<revision> -> (repo, revision)"""
    repo, _, rev = label[4:].partition("@")
    return repo, rev

def weights_commit(api, repo, commit, file=None):
    """The last commit that touched a checkpoint's weights at `commit`: what tells a republished quant from a branch
    that only gained a README (quant.scored_provenance's lookup)"""
    try:
        found = api.get_paths_info(repo, [file] if file else list(Q.PROVENANCE_FILES), revision=commit, expand=True)
        found = sorted(found, key=lambda x: Q.PROVENANCE_FILES.index(x.path) if x.path in Q.PROVENANCE_FILES else -1)
        return found[0].last_commit.oid if found and found[0].last_commit else commit
    except Exception as e:
        print(f"=== {repo}@{commit[:12]}: no weights commit ({type(e).__name__}: {e}) ===")
        return None

def snapshot_dir(repo, commit):
    return os.path.join(hf_constants.HF_HUB_CACHE, f"models--{repo.replace('/', '--')}", "snapshots", commit)

def configs_snapshot(repo, commit):
    """A checkpoint resolved for its configs only: qbench fetches the weights itself (ensure_weights) only if it has
    to run the model, so a series that hits the cache downloads nothing"""
    return snapshot_download(repo, revision=commit, allow_patterns=KEEP_FILES)

def gguf_files(api, repo, quant, revision=None):
    """The files of one quant type in a GGUF repo -- one, or a split set (-00001-of-0000N), in any folder (unsloth
    keeps large ones under <QUANT>/) -- by exact type, as quant.gguf_pick reads one ("IQ3_XXS" is not "UD-IQ3_XXS").
    [] when absent; several sets is an error."""
    files = [f for f in api.list_repo_files(repo, revision=revision)
             if f.endswith(".gguf") and not os.path.basename(f).startswith("mmproj")]
    pat = re.compile(rf"(?<![A-Za-z0-9])(?<!UD-){re.escape(quant)}(-\d{{5}}-of-\d{{5}})?\.gguf$", re.I)
    hits = sorted(f for f in files if pat.search(os.path.basename(f)))
    sets = {re.sub(r"-\d{5}-of-\d{5}\.gguf$", "", f) for f in hits}
    if len(sets) > 1:
        raise SystemExit(f"=== {repo}: {quant} matches {sorted(sets)}; name the file's own quant suffix ===")
    return hits

def gguf_quants(api, repo):
    """Every quant type a GGUF repo carries, by file suffix (the --gguf-quants all case)"""
    out = set()
    for f in api.list_repo_files(repo):
        b = os.path.basename(f)
        if b.endswith(".gguf") and not b.startswith("mmproj"):
            b = re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", b)
            m = re.search(r"((?:UD-)?(?:I?Q\d[A-Z0-9_]*|BF16|F16|F32|MXFP4[A-Z0-9_]*))$", b, re.I)
            if m:
                out.add(m.group(1))
    return sorted(out)

def download_bytes(api, repo, commit, files=None):
    """What resolving a member's weights fetches: the GGUF files named, or every file in the commit (ensure_weights
    is an unfiltered snapshot_download)"""
    try:
        tree = api.list_repo_tree(repo, revision=commit, recursive=True)
        return sum(getattr(t, "size", 0) or 0 for t in tree
                   if hasattr(t, "size") and (f"{t.path}" in files if files else True))
    except Exception:
        return None

def new_member(api, label, repo, revision, commit, engine, files=None, origin="added"):
    from huggingface_hub.utils import disable_progress_bars, enable_progress_bars
    disable_progress_bars()
    try:
        return _new_member(api, label, repo, revision, commit, engine, files, origin)
    finally:
        enable_progress_bars()

def _new_member(api, label, repo, revision, commit, engine, files, origin):
    m = {"repo": repo, "revision": revision, "commit": commit, "engine": engine, "origin": origin, "added": Q.stamp()}
    if files:
        m["files"] = files
    m["weights_commit"] = weights_commit(api, repo, commit, files[0] if files else None)
    m["download_bytes"] = download_bytes(api, repo, commit, files)
    if engine == "exllamav3":
        try:
            names = [n for f in api.get_safetensors_metadata(repo, revision=commit).files_metadata.values()
                     for n in f.tensors]
            m["embed_stored_quantized"] = any(n.endswith((".embed_tokens.trellis", ".embed_tokens.bq_q")) for n in names)
        except Exception:
            m["embed_stored_quantized"] = None
    return m

def member_sizes(job, label, m, path=None):
    """The card's size record for a member (quant.quant_size), from the Hub's headers where it can: GGUF needs the
    file, so its sizes arrive when it is first scored"""
    try:
        if m["engine"] == "llamacpp":
            return gguf_sizes(path) if path else None
        p = path or member_path(job, label, m, fetch_gguf=False)
        if m["engine"] == "exllamav3":
            return Q.quant_size(p)
        return {**Q.tensor_survey_local(p), "bits": None, "head_bits": None}
    except Exception as e:
        print(f"=== {label}: sizes unavailable ({type(e).__name__}: {e}) ===")
        return None

def gguf_sizes(path):
    """quant.gguf_tensor_survey over every shard of a split GGUF"""
    from gguf import GGUFReader
    m = re.match(r"(.*)-\d{5}-of-(\d{5})\.gguf$", path)
    shards = [f"{m.group(1)}-{i:05d}-of-{m.group(2)}.gguf" for i in range(1, int(m.group(2)) + 1)] if m else [path]
    out = {'total': 0, 'embed': 0, 'encoder': 0, 'head': 0, 'mtp': 0}
    body_bytes = body_n = head_bytes = head_n = 0
    for s in shards:
        for t in GGUFReader(s).tensors:
            out['total'] += t.n_bytes
            if t.name == "token_embd.weight":
                out['embed'] += t.n_bytes
            elif t.name == "output.weight":
                out['head'] += t.n_bytes; head_bytes += t.n_bytes; head_n += t.n_elements
            elif ".nextn." in t.name:
                out['mtp'] += t.n_bytes
            elif len(t.shape) >= 2:
                body_bytes += t.n_bytes; body_n += t.n_elements
    out['bits'] = round(8 * body_bytes / body_n, 2) if body_n else None
    out['head_bits'] = round(8 * head_bytes / head_n, 2) if head_n else None
    return out

def member_path(job, label, m, fetch_gguf=True):
    """A member's source for qbench, at the commit recorded: a local baseline rung, a configs-only snapshot, or the
    GGUF's first shard (downloaded here, every shard: llama.cpp needs the files, there is no lazy fetch)"""
    if label.startswith("baseline:"):
        p = os.path.join(job.baseline, label.split(":", 1)[1])
        return p if os.path.isfile(os.path.join(p, "quantization_config.json")) else None
    if m["engine"] == "llamacpp":
        if not fetch_gguf:
            return None
        paths = [hf_hub_download(m["repo"], f, revision=m["commit"]) for f in m["files"]]
        return paths[0]
    return configs_snapshot(m["repo"], m["commit"])

def add_members(job, args, members):
    """Members named on the command line (quant.py qbench's selection: --reference, --reference-gguf with
    --gguf-quants, and --reference-hf for what the card calls a threshold), plus every local baseline rung. A label
    already a member keeps its recorded commit."""
    api = HfApi()
    cand = []      # (label, repo, revision, commit, engine, files)
    for ref in args.reference or []:
        (repo, *patterns) = ref.split(":")
        refs = {b.name: b.target_commit for b in api.list_repo_refs(repo).branches}
        rate = lambda b: float(m.group(1)) if (m := re.search(r"(\d+(?:\.\d+)?)bpw", b)) else None
        for bs in Q.ladders_of(list(refs)).values():
            for b in bs:
                r = rate(b)
                if r is None or not args.reference_max_bits >= r >= args.reference_min_bits:
                    continue
                if patterns and not any(re.search(p, b) for p in patterns):
                    continue
                cand.append((Q.ref_label(repo, b), repo, b, refs[b], "exllamav3", None))
    for repo in args.reference_gguf or []:
        head = api.repo_info(repo).sha
        quants = gguf_quants(api, repo) if args.gguf_quants == "all" else args.gguf_quants.split(",")
        for q in quants:
            files = gguf_files(api, repo, q, revision=head)
            if not files:
                print(f"=== {repo} has no {q} GGUF: left out ===")
                continue
            cand.append((Q.ref_label(repo, q), repo, q, head, "llamacpp", files))
    for spec in args.reference_hf or []:
        repo, _, rev = spec.partition("@")
        rev = rev or "main"
        commit = api.repo_info(repo, revision=rev).sha
        cand.append((Q.ref_label(repo, rev), repo, rev, commit, "transformers", None))
    added = []
    for label, repo, rev, commit, engine, files in cand:
        if label in members:
            if members[label]["commit"] != commit:
                print(f"=== {label}: a member at {members[label]['commit'][:12]}; the branch is at {commit[:12]} now "
                      f"(`status` checks whether its weights moved, --rescore-moved replaces it) ===")
            continue
        members[label] = new_member(api, label, repo, rev, commit, engine, files)
        added.append(label)
    for rev in job.baseline_revisions():
        label = Q.baseline_label(rev)
        if label not in members:
            members[label] = {"engine": "exllamav3", "local": True, "origin": "baseline", "added": Q.stamp()}
            added.append(label)
    for label in added:
        if members[label].get("sizes") is None and members[label]["engine"] != "llamacpp":
            members[label]["sizes"] = member_sizes(job, label, members[label])
    if added:
        print(f"=== {len(added)} new member(s): {', '.join(added)} ===")
    return added


# ---- results

def rows_of(job, sl):
    return load(job.qb(sl), [])

def missing_pairs(job, members, slices):
    """{label: [slices without its row]}, in member order"""
    have = {sl: {r["label"] for r in rows_of(job, sl)} for sl in slices}
    out = {}
    for label in members:
        miss = [sl for sl in member_slices(label, slices) if label not in have[sl]]
        if miss:
            out[label] = miss
    return out

def reference_missing(job, slices):
    return [sl for sl in slices if REFERENCE not in {r["label"] for r in rows_of(job, sl)}]

def drop_rows(job, labels, slices, members):
    for sl in slices:
        rows = rows_of(job, sl)
        keep = [r for r in rows if r["label"] not in labels]
        if len(keep) != len(rows):
            save(job.qb(sl), keep)
    for label in labels:
        members.get(label, {}).pop("scored", None)

def merge_new(job, ev, sl, tmp, scored_labels, members, tag):
    """A series' results into qb_<slice>.json: new member rows added, existing rows (references included) kept; each
    new row records the reference pass and qbench metrics it was scored with"""
    with open(tmp) as f:
        new = json.load(f)
    ref = next((r for r in new if r["label"] == REFERENCE), None)
    pid = note_reference_pass(ev, sl, ref, "scored") if ref else None
    Q.merge_results(job.qb(sl), tmp)
    os.remove(tmp)
    for r in new:
        if r["label"] in scored_labels:
            members[r["label"]].setdefault("scored", {})[sl] = {"at": Q.stamp(), "metrics": tag, "ref_pass": pid,
                                                                "host": socket.gethostname()}


# ---- downloads: what this host fetched for the set, and when it may go

class Downloads:
    """_evict.json: files a phase downloaded into the HF cache, by member (REFERENCE for the bf16), removed once no
    outstanding work needs that member. A phase opens a scan (the snapshot's files before) and closes it (what is
    new); a scan a crash left open is closed by the next run, so nothing downloaded goes unrecorded."""
    def __init__(self, job, enabled=True, recover=True):
        self.job, self.enabled = job, enabled
        self.state = load(job.evict_file, {"pending": {}, "scans": {}})
        # a scan still open is a run that died mid-phase (one run per set at a time); readers leave it be
        for label in list(self.state["scans"]) if recover else []:
            self.close(label)

    def _files(self, snap):
        out = set()
        for root, _, files in os.walk(snap):
            out.update(os.path.relpath(os.path.join(root, f), snap) for f in files)
        return out

    def open(self, label, repo, commit, only=None):
        """`only`: the member's own files, where members share a snapshot (a GGUF repo's quants, one commit), so one
        member's download is not flagged as another's"""
        if not self.enabled or label in self.state["scans"]:
            return
        snap = snapshot_dir(repo, commit)
        self.state["scans"][label] = {"snapshot": snap, "before": sorted(self._files(snap)), "only": only}
        save(self.job.evict_file, self.state)

    def close(self, label):
        scan = self.state["scans"].pop(label, None)
        if scan is None:
            return
        new = [f for f in self._files(scan["snapshot"]) - set(scan["before"])
               if not any(fnmatch.fnmatch(os.path.basename(f), p) for p in KEEP_FILES)
               and (scan.get("only") is None or f in scan["only"])]
        if new:
            p = self.state["pending"].setdefault(label, {"snapshot": scan["snapshot"], "files": []})
            p["files"] = sorted(set(p["files"]) | set(new))
            print(f"=== {label}: {len(new)} downloaded file(s) flagged for removal from the HF cache ===")
        save(self.job.evict_file, self.state)

    def close_all(self):
        for label in list(self.state["scans"]):
            self.close(label)

    def evict(self, needed, force=False, dry_run=False):
        """Remove each flagged member's files unless `needed(label)`: the snapshot's link, and its blob unless another
        snapshot of the repo links to it. Returns bytes freed."""
        freed = 0
        for label, p in list(self.state["pending"].items()):
            if not force and needed(label):
                continue
            snap = p["snapshot"]
            repo_dir = os.path.dirname(os.path.dirname(snap))
            others = {}
            for root, _, files in os.walk(os.path.join(repo_dir, "snapshots")):
                for f in files:
                    q = os.path.join(root, f)
                    if os.path.islink(q):
                        others.setdefault(os.path.realpath(q), set()).add(q)
            n = 0
            for rel in p["files"]:
                link = os.path.join(snap, rel)
                if not os.path.lexists(link):
                    continue
                linked = os.path.islink(link)
                blob = os.path.realpath(link)
                size = os.path.getsize(blob) if os.path.exists(blob) else 0
                shared = others.get(blob, set()) - {link}
                if not dry_run:
                    os.remove(link)
                    if linked and not shared and os.path.exists(blob):
                        os.remove(blob)
                if not shared:
                    n += size
            freed += n
            print(f"=== {label}: {'would remove' if dry_run else 'removed'} {len(p['files'])} file(s), {gib(n)} "
                  f"from the HF cache ===")
            if not dry_run:
                for root, dirs, _ in os.walk(snap, topdown=False):
                    for d in dirs:
                        try:
                            os.rmdir(os.path.join(root, d))
                        except OSError:
                            pass
                del self.state["pending"][label]
        if not dry_run:
            save(self.job.evict_file, self.state)
        return freed

    def pending_bytes(self, label):
        p = self.state["pending"].get(label)
        if not p:
            return 0
        return sum(os.path.getsize(os.path.realpath(os.path.join(p["snapshot"], f)))
                   for f in p["files"] if os.path.exists(os.path.join(p["snapshot"], f)))

def needed_fn(job, members, slices):
    """What outstanding work still needs a member's weights: a missing row; for the bf16, a slice without its
    reference rows, or a recall slice not yet chosen from its pool"""
    miss = missing_pairs(job, members, slices)
    ref_miss = reference_missing(job, slices)
    recall_pending = os.path.isfile(job.eval_trace(Q.RECALL_POOL)) and not os.path.isfile(job.eval_trace(Q.RECALL_SLICE))
    return lambda label: bool(ref_miss or recall_pending) if label == REFERENCE else label in miss


# ---- qbench

def reference_source(job):
    """The bf16 by its configs-only snapshot: as `repo:` in a project, qbench resolves it with a full snapshot_download
    every time the project loads, cached logits or not (qbench/data.py resolve_hf). The same snapshot directory, so
    the same cache keys"""
    return snapshot_download(job.base_repo, revision=job.base_revision(), allow_patterns=KEEP_FILES)

def project_builder(members, ref_path):
    def build(job, args, sl, arms, results=None):
        rc = lambda repo: Q.remote_code(args, repo)
        models = [{"label": REFERENCE, "group": "reference", "engine": "transformers", "source": ref_path,
                   "options": {"streaming": True, **rc(job.base_repo)}}]
        for label, path in arms:
            m = members[label]
            if m["engine"] == "llamacpp":
                models.append({"label": label, "group": "GGUF", "engine": "llamacpp", "source": os.path.abspath(path),
                               "options": {"n_gpu_layers": 999}})
            elif m["engine"] == "transformers":
                models.append({"label": label, "group": "transformers", "engine": "transformers",
                               "source": os.path.abspath(path), "options": {"streaming": True, **rc(m.get("repo"))}})
            else:
                # served as vLLM serves it (quant.served_embedding), from the Hub's tensor names where the snapshot
                # holds configs only, so the options -- and the cache key -- do not change once weights arrive
                opts = {} if m.get("embed_stored_quantized") else Q.served_embedding(path)
                models.append({"label": label, "group": "EXL3", "engine": "exllamav3",
                               "source": os.path.abspath(path), **opts})
        project = {"title": f"{job.base_repo}: {sl}",
                   "logit_cache": {"dir": Q.logit_cache_dir(job, args), "max_size_gb": args.logit_cache_size},
                   "models": models,
                   "output": {"results": os.path.abspath(results or job.qb(sl))}}
        if sl == "raw":
            project["test_data"] = dict(Q.RAW_SPEC)
            project["tokenizer"] = {"source": ref_path, "template": False}
        else:
            project["test_trace"] = os.path.abspath(job.eval_trace(sl))
        return project
    return build

def logit_budget(job, slices, ref_path):
    """Bytes of reference logits a series over `slices` holds at once: every scored position, full vocabulary, fp16
    (qbench/measure.py save_reference_row). Each batch scores every slice, so all of them must fit the cache's cap
    together, or the cache evicts one slice's logits for the next and the bf16 runs (and downloads) again."""
    total = 0
    for sl in slices:
        if sl == "raw":
            cfg = load(os.path.join(ref_path, "config.json"), {})
            vocab = (cfg.get("text_config") or cfg).get("vocab_size", 0)
            scored = Q.trace_stats(job, sl)[2]
        else:
            # counted from the rows: not every trace records its token counts (the recall trace does not)
            t = load(job.eval_trace(sl), {})
            vocab = t.get("vocab_size", 0)
            scored = sum(len(r.get("response_ids") or []) for r in t.get("rows", []))
        total += scored * vocab * 2
    return total

def run_series(job, args, ev, members, sl, arms, slots, script, build, tag):
    """One slice over `arms` (possibly none: the reference and floor alone) into qb_<slice>.json"""
    part_dir = os.path.join(job.main, "_qbench_parts")
    os.makedirs(part_dir, exist_ok=True)
    tmp = os.path.join(job.main, f"_qb_{sl}.batch.json")
    if len(slots) == 1 or len(arms) < 2:
        yml = os.path.join(part_dir, f"evals-{sl}.yaml")
        with open(yml, "w") as f:
            Q.yaml.safe_dump(build(job, args, sl, arms, results=tmp), f, sort_keys=False)
        gguf = any(members[l]["engine"] == "llamacpp" for l, _ in arms)
        cards = ",".join(dict.fromkeys(slots))
        if Q.run_logged(["python3", script, yml, "-d", "0"], job.log(f"evals-{sl}"),
                        Q.gpu_env(cards if gguf else slots[0])) or not os.path.isfile(tmp):
            print(f"=== qbench on {sl} FAILED (log: {job.log(f'evals-{sl}')}) ===")
            return False
    elif not Q.qbench_parallel(job, args, sl, arms, slots, script, out=tmp, project=build):
        return False
    merge_new(job, ev, sl, tmp, {l for l, _ in arms}, members, tag)
    return True

def moved_members(job, members):
    """{label: its member re-pinned to the head} for members whose revision now holds different weights. Nothing is
    changed here: a batch applies each one (with its rows dropped) only once that batch is committed to scoring it"""
    api, out = HfApi(), {}
    for label, m in members.items():
        if not m.get("repo") or not m.get("commit"):
            continue
        head, wc = moved_head(api, label, m)
        if head:
            print(f"=== {label}: weights moved ({(m.get('weights_commit') or '?')[:12]} -> {wc[:12]}): rescoring at "
                  f"{head[:12]} ===")
            files = gguf_files(api, m["repo"], m["revision"], revision=head) if m["engine"] == "llamacpp" else None
            new = {**new_member(api, label, m["repo"], m["revision"], head, m["engine"], files, origin="rescored"),
                   "replaces": {k: m.get(k) for k in ("commit", "weights_commit", "origin")}}
            if m["engine"] != "llamacpp":
                new["sizes"] = member_sizes(job, label, new)
            out[label] = new
    return out

def moved_head(api, label, m):
    """(head commit, its weights commit) when the member's revision now points at different weights, else (None, None)"""
    try:
        if m["engine"] == "exllamav3":
            head = {b.name: b.target_commit for b in api.list_repo_refs(m["repo"]).branches}.get(m["revision"])
        else:
            head = api.repo_info(m["repo"], revision="main" if m["engine"] == "llamacpp" else m["revision"]).sha
    except Exception as e:
        print(f"=== {label}: cannot read the head ({type(e).__name__}) ===")
        return None, None
    if head is None or head == m["commit"]:
        return None, None
    files = gguf_files(api, m["repo"], m["revision"], revision=head) if m["engine"] == "llamacpp" else None
    if m["engine"] == "llamacpp" and not files:
        return None, None
    wc = weights_commit(api, m["repo"], head, files[0] if files else None)
    return (head, wc) if wc and wc != m.get("weights_commit") else (None, None)

def do_qbench(job, args):
    os.makedirs(job.main, exist_ok=True)
    ev = check_eval(job, args.exllamav3dir)
    if ev is None:
        return False
    data = load(job.members_file, {"members": {}})
    members = data["members"]
    slices = ev["slices"]
    add_members(job, args, members)
    save(job.members_file, data)
    # Rescoring replaces rows only as new ones arrive (merge_results), so a refusal or a failure keeps the old ones.
    # A moved member is re-pinned, and its old rows dropped, when its batch starts (they describe other weights)
    rescore = args.rescore.split(",") if args.rescore else []
    unknown = [l for l in rescore if l not in members]
    if unknown:
        print(f"=== --rescore: not members: {', '.join(unknown)} ==="); return False
    repin = moved_members(job, members) if args.rescore_moved else {}
    unscorable = [l for l in members if l.startswith("baseline:") and member_path(job, l, members[l]) is None]
    miss = {l: s for l, s in missing_pairs(job, members, slices).items() if l not in unscorable}
    for l in rescore + list(repin):
        miss[l] = member_slices(l, slices)
    if args.only:
        want = set(args.only.split(","))
        miss = {l: s for l, s in miss.items() if l in want}
    ref_miss = reference_missing(job, slices)
    dl = Downloads(job, enabled=not args.keep_downloads)
    needed = needed_fn(job, members, slices)
    if not miss and not ref_miss:
        print(f"=== nothing to score: --only's members are complete ===" if args.only else
              f"=== nothing to score: {len(members)} members complete on {len(slices)} slices ===")
        fill_gguf_sizes(job, members, dl, args)
        save(job.members_file, data)
        dl.evict(needed_fn(job, members, slices))
        return finish(job, ev, members, data)
    for l in [l for l in unscorable if l in missing_pairs(job, members, slices)]:
        print(f"=== {l}: rows missing, but the rung is not in {job.baseline} (`baseline`, or quant.py fetch "
              f"--uncalibrated and copy it in): skipped ===")
    ref_path = reference_source(job)
    budget = logit_budget(job, slices, ref_path)
    if budget > args.logit_cache_size * 1024**3:
        print(f"=== refused: every slice's reference logits come to ~{gib(budget)}, over the cache's "
              f"{args.logit_cache_size} GB cap; each batch scores every slice, so the cache would evict one slice's "
              f"logits for the next and run the bf16 again. Raise --logit_cache_size (and check the disk under "
              f"{Q.logit_cache_dir(job, args)}) ===")
        return False
    script = os.path.join(args.exllamav3dir, "eval", "qbench.py")
    slots = Q.device_slots(args.device)
    build = project_builder(members, ref_path)
    tag = ev["metrics_now"]
    base_rev = job.base_revision()
    # Phase 0: the reference pass and noise floor, every slice, before any member: then the bf16 can go
    if ref_miss:
        print(f"=== reference pass and noise floor: {', '.join(ref_miss)} ===")
        dl.open(REFERENCE, job.base_repo, base_rev)
        for sl in ref_miss:
            if not run_series(job, args, ev, members, sl, [], slots[:1], script, build, tag):
                dl.close_all(); save(job.eval_file, ev); return False
        dl.close_all()
        save(job.eval_file, ev)
        dl.evict(needed_fn(job, members, slices))
    queue = list(miss)
    n = args.batch or len(queue)
    for b in range(0, len(queue), n):
        batch = queue[b:b + n]
        print(f"=== batch {b // n + 1} of {-(-len(queue) // n)}: {', '.join(batch)} ===")
        view = lambda l: repin.get(l, members[l])
        need = sum(view(l).get("download_bytes") or 0 for l in batch if not weights_present(view(l)))
        free = shutil.disk_usage(hf_constants.HF_HUB_CACHE).free
        if need > free:
            print(f"=== refused: the batch may download {gib(need)} with {gib(free)} free under "
                  f"{hf_constants.HF_HUB_CACHE}; a smaller --batch, or `clean --downloads` ===")
            return False
        moved = [l for l in batch if l in repin]
        if moved:
            for l in moved:
                members[l] = repin[l]
            drop_rows(job, moved, slices, members)
            save(job.members_file, data)
        dl.open(REFERENCE, job.base_repo, base_rev)
        for l in batch:
            if members[l].get("repo"):
                dl.open(l, members[l]["repo"], members[l]["commit"], members[l].get("files"))
        try:
            paths = {l: member_path(job, l, members[l]) for l in batch}
        except Exception as e:
            print(f"=== batch: resolving its members failed ({type(e).__name__}: {e}) ===")
            dl.close_all(); return False
        ok = True
        for sl in slices:
            arms = [(l, paths[l]) for l in batch if sl in miss[l]]
            if arms and not run_series(job, args, ev, members, sl, arms, slots, script, build, tag):
                ok = False
                break
            save(job.members_file, data); save(job.eval_file, ev)
        for l in batch:
            if members[l]["engine"] == "llamacpp" and members[l].get("sizes") is None and paths.get(l):
                members[l]["sizes"] = member_sizes(job, l, members[l], paths[l])
        dl.close_all()
        save(job.members_file, data); save(job.eval_file, ev)
        if not ok:
            print("=== batch failed: its downloads stay flagged, and go after a later run completes them ===")
            return False
        dl.evict(needed_fn(job, members, slices))
    fill_gguf_sizes(job, members, dl, args)
    save(job.members_file, data)
    dl.evict(needed_fn(job, members, slices))
    return finish(job, ev, members, data)

def fill_gguf_sizes(job, members, dl, args):
    """Sizes for GGUF members that have none: a card records sizes only for its references, and a GGUF's breakdown
    (embedding, head) is read from the file, which a complete member never gets downloaded for. Fetched under the
    same tracking as a batch, so it leaves the cache again; --only limits it like scoring."""
    want = set(args.only.split(",")) if args.only else None
    for label, m in members.items():
        if m["engine"] != "llamacpp" or m.get("sizes") or (want and label not in want):
            continue
        print(f"=== {label}: no sizes recorded; reading them from the file ===")
        dl.open(label, m["repo"], m["commit"], m.get("files"))
        try:
            m["sizes"] = member_sizes(job, label, m, member_path(job, label, m))
        finally:
            dl.close(label)

def weights_present(m):
    if not m.get("repo"):
        return True
    snap = snapshot_dir(m["repo"], m["commit"])
    if m["engine"] == "llamacpp":
        return all(os.path.exists(os.path.join(snap, f)) for f in m["files"])
    return os.path.isdir(snap) and any(f.endswith(WEIGHT_EXT) for _, _, fs in os.walk(snap) for f in fs)

def finish(job, ev, members, data):
    Q.record_slice_stats(job)
    arms = {REFERENCE: {"repo": job.base_repo, "revision": job.base_revision()}}
    for label, m in members.items():
        if m.get("repo") and m.get("commit"):
            arms[label] = {"repo": m["repo"], "revision": m["commit"], "file": (m.get("files") or [None])[0]}
    Q.provenance_of(job, arms)
    save(job.members_file, data)
    save(job.eval_file, ev)
    report(job, ev, members, quiet=True)
    return True


# ---- status

def report(job, ev, members, quiet=False, online=False):
    slices = ev["slices"]
    miss = missing_pairs(job, members, slices)
    passes = ev.get("reference_passes", {})
    mixed = {}
    tags = set()
    for label, m in members.items():
        for sl, s in (m.get("scored") or {}).items():
            if s.get("ref_pass"):
                mixed.setdefault(sl, set()).add(s["ref_pass"])
            tags.add(s.get("metrics"))
    mixed = {sl: ids for sl, ids in mixed.items() if len(ids) > 1}
    done = len(members) - len(miss)
    print(f"=== {job.base_repo} @ {ev['base']['revision'][:12]}: eval v{ev['evalset_version']}, {len(slices)} slices, "
          f"{done}/{len(members)} members complete ===")
    for sl in reference_missing(job, slices):
        print(f"   {sl}: no reference rows yet")
    for label, sls in miss.items():
        print(f"   {label}: missing {', '.join(sls)}")
    for sl, ids in mixed.items():
        hosts = ", ".join(f"{i} ({passes.get(sl, {}).get(i, {}).get('host', '?')})" for i in sorted(ids))
        print(f"   !! {sl}: rows scored against {len(ids)} reference passes: {hosts}")
    tags.discard(None)
    if len(tags) > 1:
        print(f"   !! rows scored under qbench metrics {', '.join(sorted(tags))} (now {ev.get('metrics_now')})")
    if quiet:
        return
    dl = Downloads(job, enabled=False, recover=False)
    for label in dl.state["scans"]:
        print(f"   open download scan: {label} (a run still going, or one that died; the next qbench closes it)")
    for label, p in dl.state["pending"].items():
        print(f"   flagged for removal: {label}, {len(p['files'])} file(s), {gib(dl.pending_bytes(label))}")
    if online:
        api = HfApi()
        for label, m in members.items():
            if m.get("repo") and m.get("commit"):
                head, wc = moved_head(api, label, m)
                if head:
                    print(f"   !! {label}: its revision moved to {head[:12]} with new weights ({wc[:12]}); "
                          f"`qbench --rescore-moved` rescores it")

def do_status(job, args):
    ev = load(job.eval_file, None)
    if ev is None:
        print(f"=== no evaluation set in {job.dir} (qbench, import or fetch starts one) ==="); return False
    report(job, ev, load(job.members_file, {"members": {}})["members"], online=not args.offline)
    return True


# ---- import from a published card

def card_label(row_label, card, thresholds, refs, prov, api):
    """(eval-set label, member or None) for a card's row, or (None, why)"""
    if row_label in (REFERENCE, NOISE_FLOOR):
        return row_label, None
    if row_label.startswith("baseline:"):
        return row_label, {"engine": "exllamav3", "local": True, "origin": f"import:{card}"}
    if row_label.startswith("ref:"):
        repo, rev = label_repo(row_label)
        repo = Q.canonical_repo(repo)
        src = refs.get(row_label)
        ident = Q.scored_identity(src) if src else None
        if not ident:
            return None, "not in the card's reference.json"
        _, commit, file = ident
        if file and file.endswith(".gguf"):
            return Q.ref_label(repo, rev), ("llamacpp", repo, rev, commit, [file])
        return Q.ref_label(repo, rev), ("exllamav3", repo, rev, commit, None)
    if row_label.startswith("thr:"):
        t = next((t for t in thresholds if t.get("label", Q.threshold_label(t["repo"])) == row_label), None)
        if t is None:
            return None, "not in the card's thresholds.json"
        t = {**t, "repo": Q.canonical_repo(t["repo"])}
        if t["engine"] == "llamacpp":
            commit = next((e["revision"] for e in prov.values()
                           if e["repo"].lower() == t["repo"].lower() and e.get("file") == t["file"]), None)
            if not commit:
                return None, "no commit in the card's provenance"
            return Q.ref_label(t["repo"], t["revision"]), ("llamacpp", t["repo"], t["revision"], commit, [t["file"]])
        commit = t["revision"]
        head = api.repo_info(t["repo"]).sha
        same = head == commit or weights_commit(api, t["repo"], head) == weights_commit(api, t["repo"], commit)
        rev = "main" if same else commit[:12]
        return Q.ref_label(t["repo"], rev), ("transformers", t["repo"], rev, commit, None)
    # the card's own ladder: a branch of the card's repo
    return Q.ref_label(card, row_label), ("exllamav3", card, row_label, None, None)

def do_import(job, args):
    """Seed or extend a set from a published card: its traces and base pin when the set has none, else they must be
    the set's; then every row of a quant the card scored, relabelled as a member. Rows the set already has are kept."""
    api = HfApi()
    card = args.card
    snap = snapshot_download(card, revision="main", allow_patterns=[
        "qb_*.json", "reference.json", "provenance.json", "thresholds.json", "slices.json", "traces/eval_*.json",
        "traces/sampling.json"])
    card_sha = os.path.basename(snap.rstrip("/"))
    prov = load(os.path.join(snap, "provenance.json"), {})
    bases = {e["revision"] for e in prov.values() if e["repo"].lower() == job.base_repo.lower() and not e.get("file")}
    if len(bases) > 1:
        print(f"=== {card}: provenance names {len(bases)} commits of {job.base_repo}; cannot pin the reference ==="); return False
    if bases:
        base = bases.pop()
    elif args.base_revision:
        # a card from before provenance.json: the reference commit is the operator's assertion, recorded as such
        base = job.base_revision()
        print(f"=== {card} records no reference commit; --base-revision asserts {base[:12]} ===")
    else:
        hint = ""
        t = os.path.join(snap, "traces", "eval_wild.json")
        if os.path.isfile(t):
            m = re.match(r"hf:([^@]+)@([0-9a-f]{40})", str(load(t, {}).get("model", "")))
            if m and m.group(1).lower() == job.base_repo.lower():
                hint = (f"; its traces were generated by {m.group(1)}@{m.group(2)[:12]}, which is the reference only "
                        f"if qbench ran at the same commit: --base-revision {m.group(2)} asserts it")
        print(f"=== {card} predates provenance.json and records no reference commit{hint} ===")
        return False
    rec = load(os.path.join(job.dir, "base.json"), None)
    if rec and rec["revision"] != base:
        print(f"=== {card} scored against {job.base_repo}@{base[:12]}; this set is pinned to {rec['revision'][:12]} ===")
        return False
    # traces: adopt the card's where the set has none, else they must be the same eval
    copies, bad = [], []
    for f in sorted(os.listdir(os.path.join(snap, "traces"))) if os.path.isdir(os.path.join(snap, "traces")) else []:
        m = re.match(r"eval_(.+)\.json$", f)
        if not m or m.group(1) in (Q.RECALL_POOL,):
            continue
        src, dst = os.path.join(snap, "traces", f), job.eval_trace(m.group(1))
        if os.path.isfile(dst):
            if trace_sha(dst) != trace_sha(src):
                bad.append(m.group(1))
        else:
            copies.append((src, dst))
    if bad:
        print(f"=== {card}'s eval traces differ from this set's on {', '.join(bad)}: a different eval, not imported ===")
        return False
    if not rec:
        os.makedirs(job.dir, exist_ok=True)
        save(os.path.join(job.dir, "base.json"), {"repo": job.base_repo, "revision": base, "recorded": Q.stamp(),
                                                  "from": f"{card}@{card_sha}"})
    os.makedirs(job.traces, exist_ok=True)
    for src, dst in copies:
        shutil.copyfile(src, dst)
    if copies:
        print(f"=== traces from {card}: {', '.join(os.path.basename(d) for _, d in copies)} ===")
    sp = os.path.join(snap, "traces", "sampling.json")
    if os.path.isfile(sp) and not os.path.isfile(os.path.join(job.traces, "sampling.json")):
        shutil.copyfile(sp, os.path.join(job.traces, "sampling.json"))
    ev = check_eval(job, args.exllamav3dir)
    if ev is None:
        return False
    data = load(job.members_file, {"members": {}})
    members = data["members"]
    info = load(os.path.join(snap, "reference.json"), {})
    refs = {}
    for ref in info.get("references", []):
        for ladders in (ref.get("ladders", {}), ref.get("recall_ladders", {})):
            for bs in ladders.values():
                for b, p in bs.items():
                    refs[Q.ref_label(ref["repo"], b)] = p
    thresholds = load(os.path.join(snap, "thresholds.json"), [])
    sizes = info.get("sizes", {})
    branches = {b.name: b.target_commit for b in api.list_repo_refs(card).branches}
    labels, skipped, taken = {}, {}, {}
    for sl in ev["slices"]:
        rows = load(os.path.join(snap, f"qb_{sl}.json"), None)
        if rows is None:
            continue
        have = {r["label"] for r in rows_of(job, sl)}
        add = []
        card_ref = next((r for r in rows if r["label"] == REFERENCE), None)
        pid = note_reference_pass(ev, sl, card_ref, f"import:{card}@{card_sha[:12]}") if card_ref else None
        for r in rows:
            if r["label"] not in labels:
                labels[r["label"]] = card_label(r["label"], card, thresholds, refs, prov, api)
            new, spec = labels[r["label"]]
            if new is None:
                skipped[r["label"]] = spec
                continue
            if isinstance(spec, tuple) and spec[1] == card and spec[3] is None and r["label"] not in branches:
                skipped[r["label"]] = f"no branch {r['label']} in {card} (an unpublished variant)"
                continue
            if new in have:
                continue
            if isinstance(spec, tuple) and new not in members:
                engine, repo, rev, commit, files = spec
                commit = commit or branches[rev]
                members[new] = new_member(api, new, repo, rev, commit, engine, files, origin=f"import:{card}@{card_sha[:12]}")
                members[new]["sizes"] = sizes.get(r["label"]) or (member_sizes(job, new, members[new])
                                                                  if engine != "llamacpp" else None)
            elif isinstance(spec, dict) and new not in members:
                members[new] = {**spec, "added": Q.stamp()}
            elif isinstance(spec, tuple) and members.get(new, {}).get("commit") not in (None, spec[3] or branches.get(spec[2])):
                skipped[r["label"]] = f"the set's {new} is at another commit; kept"
                continue
            row = {**r, "label": new}
            if new not in (REFERENCE, NOISE_FLOOR):
                row["group"] = {"exllamav3": "EXL3", "llamacpp": "GGUF", "transformers": "transformers"}[members[new]["engine"]]
                members[new].setdefault("scored", {})[sl] = {"at": None, "metrics": None, "ref_pass": pid,
                                                              "origin": f"import:{card}@{card_sha[:12]}"}
            add.append(row)
        if add:
            # the set's own reference rows stand; the card's fill them only where the set has none
            existing = rows_of(job, sl)
            ref_rows = [r for r in existing if r["group"] in REF_GROUPS] or [r for r in add if r["group"] in REF_GROUPS]
            new_rows = [r for r in add if r["group"] not in REF_GROUPS]
            save(job.qb(sl), ref_rows + [r for r in existing if r["group"] not in REF_GROUPS] + new_rows)
            taken[sl] = len(new_rows)
    for label, why in skipped.items():
        print(f"   skipped {label}: {why}")
    # the card's provenance lookups, so finish() does not repeat them
    pf = os.path.join(job.main, "provenance.json")
    save(pf, {**prov, **load(pf, {})})
    print(f"=== imported from {card}@{card_sha[:12]}: " + (", ".join(f"{sl} {n}" for sl, n in taken.items()) + " rows"
                                                           if taken else "nothing new") + " ===")
    return finish(job, ev, members, data)


# ---- publish and resume

def do_upload(job, args):
    ev = check_eval(job, args.exllamav3dir, write=False)
    if ev is None:
        return False
    data = load(job.members_file, None)
    if not data or not data["members"]:
        print("=== no members to publish ==="); return False
    members = data["members"]
    report(job, ev, members, quiet=True)
    stage_root = os.path.join(job.dir, "_upload")
    shutil.rmtree(stage_root, ignore_errors=True)
    stage = os.path.join(stage_root, job.path_in_repo)
    os.makedirs(os.path.join(stage, "traces"))
    for name in ("eval.json", "members.json", "slices.json", "provenance.json"):
        if os.path.isfile(os.path.join(job.main, name)):
            shutil.copyfile(os.path.join(job.main, name), os.path.join(stage, name))
    for sl in ev["slices"]:
        rows = [r for r in rows_of(job, sl) if r["group"] in REF_GROUPS or r["label"] in members]
        save(os.path.join(stage, f"qb_{sl}.json"), rows)
        if sl != "raw":
            with open(job.eval_trace(sl)) as f:
                t = Q.portable_paths(json.load(f), job)
            with open(os.path.join(stage, "traces", f"eval_{sl}.json"), "w") as f:
                json.dump(t, f)
    if os.path.isfile(os.path.join(job.traces, "sampling.json")):
        shutil.copyfile(os.path.join(job.traces, "sampling.json"), os.path.join(stage, "traces", "sampling.json"))
    with open(os.path.join(stage, "traces", "DATA_NOTICE.md"), "w") as f:
        f.write(Q.DATA_NOTICE)
    api = HfApi()
    api.create_repo(job.repo, repo_type=args.repo_type, private=args.private, exist_ok=True)
    # Only a repo without one starts a fresh index: any other failure (network, auth) would publish an index
    # naming this model alone, dropping every other model's entry
    from huggingface_hub.errors import EntryNotFoundError
    try:
        index = json.load(open(hf_hub_download(job.repo, "index.json", repo_type=args.repo_type)))
    except EntryNotFoundError:
        index = {"models": {}}
    index["evalset_version"] = EVALSET_VERSION
    index["models"][job.path_in_repo] = {"base_revision": ev["base"]["revision"], "evalset_version": ev["evalset_version"],
                                         "slices": ev["slices"], "members": len(members), "updated": Q.stamp()}
    save(os.path.join(stage_root, "index.json"), index)
    msg = args.message or f"{job.path_in_repo}: {len(members)} members"
    print(f"=== uploading {job.path_in_repo} to {job.repo}: {msg} ===")
    # the model's directory becomes exactly the staged one (its history keeps the rest); other models are untouched
    api.upload_folder(folder_path=stage_root, repo_id=job.repo, repo_type=args.repo_type, commit_message=msg,
                      delete_patterns=[f"{job.path_in_repo}/*"])
    shutil.rmtree(stage_root, ignore_errors=True)
    return True

def do_fetch(job, args):
    """A published set into this host's workdir, to extend it here: results, members, eval record, traces and base
    pin. Refused over a local set with members the published one lacks, unless --overwrite."""
    snap = snapshot_download(job.repo, repo_type=args.repo_type, allow_patterns=[f"{job.path_in_repo}/*"])
    src = os.path.join(snap, job.path_in_repo)
    if not os.path.isdir(src):
        print(f"=== {job.repo} has no {job.path_in_repo} ==="); return False
    pub = load(os.path.join(src, "members.json"), {"members": {}})["members"]
    local = load(job.members_file, {"members": {}})["members"]
    extra = [l for l in local if l not in pub]
    if extra and not args.overwrite:
        print(f"=== local members the published set lacks: {', '.join(extra)}; upload them first, or --overwrite ===")
        return False
    os.makedirs(job.main, exist_ok=True)
    os.makedirs(job.traces, exist_ok=True)
    for f in os.listdir(src):
        if f.endswith(".json"):
            shutil.copyfile(os.path.join(src, f), os.path.join(job.main, f))
    for f in os.listdir(os.path.join(src, "traces")):
        if f.endswith(".json"):
            shutil.copyfile(os.path.join(src, "traces", f), os.path.join(job.traces, f))
    ev = load(job.eval_file, {})
    save(os.path.join(job.dir, "base.json"), {**ev["base"], "recorded": Q.stamp(), "from": job.repo})
    print(f"=== fetched {job.path_in_repo}: {len(pub)} members, slices {', '.join(ev.get('slices', []))} ===")
    return True


# ---- the steps quant.py already has

def with_reference_tracked(fn):
    """quant.py's step, recording the bf16 it downloads (recall-slice, baseline) so a later qbench can remove it"""
    def run(job, args):
        dl = Downloads(job, enabled=not getattr(args, "keep_downloads", False))
        dl.open(REFERENCE, job.base_repo, job.base_revision())
        try:
            return fn(job, args)
        finally:
            dl.close_all()
    return run

def do_clean(job, args):
    targets = []
    def add(path, why):
        if os.path.lexists(path):
            targets.append((path, why))
    add(os.path.join(job.dir, "_upload"), "upload staging copy")
    add(os.path.join(job.main, "_qbench_parts"), "qbench part projects and results (merged)")
    for f in sorted(os.listdir(job.main)) if os.path.isdir(job.main) else []:
        if f.startswith("_qb_") and f.endswith(".batch.json"):
            add(os.path.join(job.main, f), "an interrupted series' results (its rows were not merged)")
    if args.logits:
        add(Q.logit_cache_dir(job, args), "reference logit cache (a bf16 pass per slice, and its download, to rebuild)")
    total = 0
    for p, why in targets:
        b = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs) if os.path.isdir(p) \
            else os.path.getsize(p)
        total += b
        print(f"   {b / 2**30:8.2f} GiB  {os.path.relpath(p, job.dir)}  -- {why}")
    dl = Downloads(job, recover=False)
    if args.downloads:
        print(f"   flagged downloads: {', '.join(dl.state['pending']) or 'none'} (removed whether or not work remains)")
    if not args.yes:
        if args.downloads:
            dl.evict(lambda l: False, force=True, dry_run=True)
        print("=== dry run: --yes removes them ==="); return True
    # quant.py's check, less quant.py runs on the same base model (another job); an evals.py run is found by its
    # qbench children, whose projects live in this set
    busy = [b for b in Q.job_in_use(job) if "quant.py" not in b[1]]
    if busy:
        for pid, line in busy:
            print(f"!! pid {pid}: {line}")
        print("=== clean refused: processes are running against this set ==="); return False
    for p, _ in targets:
        shutil.rmtree(p) if os.path.isdir(p) and not os.path.islink(p) else os.remove(p)
    freed = dl.evict(lambda l: False, force=True) if args.downloads else 0
    print(f"=== removed {gib(total + freed)} ===")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-x', '--exllamav3dir', default=os.path.join(HERE, "..", "deps", "exllamav3"))
    parser.add_argument('-w', '--workdir', default='work')
    parser.add_argument('-m', '--model', required=True, help="the base model, org/name: the set's directory in the repo")
    parser.add_argument('--base-revision', default=None, help="pin the base model to this commit (as quant.py)")
    parser.add_argument('-r', '--repo', default=EVAL_REPO, help=f"the evaluation repo (default {EVAL_REPO})")
    parser.add_argument('--repo-type', default='model', choices=['model', 'dataset'],
                        help="the evaluation repo's Hub type (default model)")
    parser.add_argument('-o', '--org', default='yeasah', help=argparse.SUPPRESS)
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser('eval-traces', help="the eval traces (quant.py eval-traces); --backend openai needs no weights")
    Q.trace_args(p)
    p.add_argument('--keep-downloads', action='store_true', help="leave what this step downloads in the HF cache")
    p.set_defaults(func=with_reference_tracked(Q.do_eval_traces))
    p = sub.add_parser('recall-slice', help="the recall slice (quant.py recall-slice); a bf16 it downloads is flagged")
    Q.recall_args(p)
    p.add_argument('--keep-downloads', action='store_true', help="leave what this step downloads in the HF cache")
    p.set_defaults(func=with_reference_tracked(Q.do_recall_slice))
    p = sub.add_parser('baseline', help="uncalibrated rungs (quant.py baseline): members as baseline:<rev>")
    Q.baseline_args(p)
    p.add_argument('--keep-downloads', action='store_true', help="leave what this step downloads in the HF cache")
    p.set_defaults(func=with_reference_tracked(Q.do_baseline))

    p = sub.add_parser('qbench', help="add members and score every (member, slice) without a row")
    p.add_argument('--reference', action='append',
                   help="an EXL3 repo whose branches become members, REPO[:pattern...] (as quant.py; repeatable)")
    p.add_argument('--reference-min-bits', type=float, default=0.0)
    p.add_argument('--reference-max-bits', type=float, default=8.9)
    p.add_argument('--reference-gguf', action='append', help="a GGUF repo whose --gguf-quants become members (repeatable)")
    p.add_argument('--gguf-quants', default='IQ2_M,IQ3_XXS,IQ3_M,IQ4_XS,Q4_K_M,Q5_K_M',
                   help="quant types to take from each --reference-gguf repo; 'all' for every one it carries")
    p.add_argument('--reference-hf', action='append', metavar='REPO[@REV]',
                   help="a checkpoint transformers runs (the publisher's FP8, say): ref:REPO@REV, REV default main")
    p.add_argument('--trust-remote-code', action='append', metavar='REPO', help="as quant.py qbench; review the code first")
    p.add_argument('--remote-code-attn', metavar='IMPL', help="as quant.py qbench")
    p.add_argument('--only', default=None, help="score only these members this run (labels, comma-separated)")
    p.add_argument('--rescore', default=None, help="drop these members' rows and score them again (labels)")
    p.add_argument('--rescore-moved', action='store_true',
                   help="members whose revision now holds different weights: re-pin to the new head and rescore")
    p.add_argument('--batch', type=int, default=0,
                   help="members per batch, every slice each (default: all in one); downloads go between batches")
    p.add_argument('--keep-downloads', action='store_true', help="leave what scoring downloads in the HF cache")
    p.add_argument('-d', '--device', default='0', help="GPUs, as for quant.py qbench")
    p.add_argument('--logit_cache', default=None, help="logit cache dir (default: <set>/_logit_cache)")
    p.add_argument('--logit_cache_size', default=200, type=int, help="cap in GB; must hold every slice's reference logits")
    p.set_defaults(func=do_qbench)

    p = sub.add_parser('import', help="seed or extend the set from a published card's evaluation")
    p.add_argument('--card', required=True, help="the card's repo, e.g. yeasah/Qwen3.8-27B-exl3")
    p.set_defaults(func=do_import)

    p = sub.add_parser('status', help="members, missing rows, mixed reference passes, moved revisions, flagged downloads")
    p.add_argument('--offline', action='store_true', help="skip the Hub check for moved revisions")
    p.set_defaults(func=do_status)

    p = sub.add_parser('clean', help="remove what is rebuildable; a dry run unless --yes")
    p.add_argument('--yes', action='store_true')
    p.add_argument('--logits', action='store_true', help="also the reference logit cache")
    p.add_argument('--downloads', action='store_true', help="also every flagged download, needed or not")
    p.add_argument('--logit-cache', dest='logit_cache', default=None, help=argparse.SUPPRESS)
    p.set_defaults(func=do_clean)

    p = sub.add_parser('upload', help="the set to <repo>:<org>/<model>/, and its entry in index.json")
    p.add_argument('--private', default=True, action=argparse.BooleanOptionalAction)
    p.add_argument('-M', '--message', default=None)
    p.set_defaults(func=do_upload)

    p = sub.add_parser('fetch', help="the published set into this host's workdir, to extend it here")
    p.add_argument('--overwrite', action='store_true', help="replace a local set with members the published one lacks")
    p.set_defaults(func=do_fetch)

    args = parser.parse_args()
    Q.canonicalize_args(args)
    sys.stdout = Q.Stamped(sys.stdout)
    job, rec, ok = EvalJob(args), Q.invocation(sys.argv[1:]), False
    try:
        ok = args.func(job, args) is not False
    finally:
        Q.record_command(job, rec, ok)
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    Q.interrupt_on_sigterm()
    try:
        main()
    except KeyboardInterrupt:
        Q.stop_children()
        raise SystemExit(130)
