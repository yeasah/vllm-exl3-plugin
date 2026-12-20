#!/usr/bin/env python3

import argparse
import collections
import json
import math
import sys
import os
import re
import glob as globmod
import subprocess
import shutil
import datetime
import signal
import threading
import time
import types
import yaml
from jinja2 import Environment, FileSystemLoader
from huggingface_hub import ModelCard, ModelCardData, HfApi, hf_hub_download, snapshot_download

class Job:
    """Every path and repo id the subcommands work from, derived once.

    Each do_* used to rebuild these from args, and collect_metadata and its helpers
    built work paths a third time with "work" hardcoded -- so -w/--workdir applied to
    some of them and silently not to others. Nothing below this class computes a path.
    """
    def __init__(self, args):
        self.base_repo = args.model
        self._base_arg = getattr(args, "base_revision", None)
        self._base_rev = None
        self.name = f"{args.model.split('/')[1]}-exl3"
        self.repo = f"{args.org}/{self.name}"
        self.dir = os.path.join(args.workdir, self.name)
        self.main = os.path.join(self.dir, "main")
        # Per-model trace artifacts (calibration generator, calibration trace, eval traces).
        # Not a revision: a leading underscore keeps it out of revisions(), so never uploaded.
        self.traces = os.path.join(self.dir, "_traces")
        self.cal_data = os.path.join(self.traces, "cal.safetensors")
        # A trace command generating through an API needs the base model's config and tokenizer, not its weights
        self._snapshot_kw = {"allow_patterns": TOKENIZER_FILES} if getattr(args, "backend", None) == "openai" else {}
        # Uncalibrated sweep: card section 2's common baseline. Not in the model repo; `upload
        # --uncalibrated` puts it (and the generator) in a separate repo, `fetch --uncalibrated`
        # brings them back
        self.baseline = os.path.join(self.dir, "_baseline")
        # The calibration generator, an uncalibrated 8bpw: built by `baseline` (or by `cal-traces` if
        # missing), used by `cal-traces`
        self.generator = os.path.join(self.traces, "gen-8bpw-uncal")
        self.uncal_repo = f"{self.repo}-uncalibrated"
        # Per-tensor sensitivity measurements from `measure`: two ends of the recipe's measurement
        # mix, blended at quantize time (--ownvoice-share), so a new share needs no remeasuring
        self.measure = os.path.join(self.dir, "_measure")
        # YAQA output-side Fisher factors from `yaqa` (two-sided LDLQ in `quantize`): on the own-voice
        # rows, on the calibration, and their blend, which is what conversions use
        self.hess = os.path.join(self.dir, "_hess")
        self.ownvoice = os.path.join(self.traces, "ownvoice.safetensors")

    def revdir(self, rev):
        return os.path.join(self.dir, rev)

    def revisions(self):
        if not os.path.isdir(self.dir):
            return []
        return sorted(r for r in os.listdir(self.dir)
                      if r not in ('main', 'logs') and not r.startswith('_')
                      and os.path.isdir(self.revdir(r)))

    # The base model's commit this job works from: <job>/base.json. Resolving the repo unpinned followed
    # whatever `main` was that day, so one job's quants, baselines and references could come from different
    # commits (Qwen3.8-27B: three in two weeks, here README and template only, and nothing flagged it).
    # First use records what `main` is now; --base-revision moves the record, and says so.
    def base_revision(self, record=True):
        """The pinned commit, or 'main' when record=False and nothing is recorded (card paths never record)."""
        if self._base_rev:
            return self._base_rev
        path = os.path.join(self.dir, "base.json")
        rec = json.load(open(path)) if os.path.isfile(path) else None
        rev = rec and rec["revision"]
        if self._base_arg and (not rec or not rec["revision"].startswith(self._base_arg)):
            rev = os.path.basename(snapshot_download(repo_id=self.base_repo, revision=self._base_arg,
                                                     allow_patterns=["config.json"]).rstrip("/"))
            print(f"=== base revision of {self.base_repo}: {rec['revision'][:8] if rec else 'unrecorded'} -> {rev[:8]} ===")
        elif not rec:
            if not record:
                return "main"
            rev = os.path.basename(snapshot_download(repo_id=self.base_repo, allow_patterns=["config.json"]).rstrip("/"))
            print(f"=== base revision of {self.base_repo}: recorded {rev[:8]}, its main today ===")
        if not rec or rev != rec["revision"]:
            os.makedirs(self.dir, exist_ok=True)
            with open(path, "w") as f:
                json.dump({"repo": self.base_repo, "revision": rev, "recorded": stamp()}, f, indent=1)
        self._base_rev = rev
        return rev

    def base_snapshot(self, **kw):
        return snapshot_download(repo_id=self.base_repo, revision=self.base_revision(), **(kw or self._snapshot_kw))

    def baseline_revisions(self):
        if not os.path.isdir(self.baseline):
            return []
        return sorted(r for r in os.listdir(self.baseline)
                      if os.path.isfile(os.path.join(self.baseline, r, "quantization_config.json")))

    def eval_trace(self, slice_):
        return os.path.join(self.traces, f"eval_{slice_}.json")

    def log(self, name):
        return os.path.join(self.dir, "logs", f"{name}.log")

    def is_complete(self, rev):
        # A revision is finished when convert.py wrote its config; main is finished
        # when the aggregate card has been rendered. README.md alone cannot say this:
        # convert.py copies the base model's README into every revision, so it is
        # present long before anything has been generated.
        marker = "README.md" if rev == 'main' else "quantization_config.json"
        return os.path.isfile(os.path.join(self.revdir(rev), marker))


# The conversational calibration mix (docs/calibration.md): generated once per model by an
# uncalibrated 8bpw -- as good a generator as a calibrated quant, and it brings no calibration
# of its own -- with thinking on at medium effort and 1024 new tokens, the setup measured.
CAL_TEMPLATE_VARS = '{"enable_thinking": true, "reasoning_effort": "medium"}'
CAL_MAX_NEW_TOKENS = 1024
# Calibration mix shares. No agent share: real coding-agent sessions (mini-swe-agent on
# swe-rebench-v2) at 0.20 bought ~5% on swe for 3% on wild on Ornith-9B, 2026-10-05
# (docs/calibration.md); ctx_trace.py keeps the slice for a work-pattern source
CAL_SHARES = {"raw": 0.25, "ctx": 0.35, "loop": 0.25, "self": 0.10, "random": 0.05}
# English document kinds for the ctx and loop slices, drawn equally. diff: CommitPackFT commits
# as `git log -p` shows them; 21% less error on held-out diffs, nothing else moved (Ornith-9B,
# 2026-10-05, docs/calibration.md "Diffs as a calibration document kind")
CAL_DOC_KINDS = "web,wiki,technical,code,diff"
# The card's composite is the independent tier only (TODO.md card-composite): real users'
# first prompts (WildChat) and real coding-agent sessions (Open-SWE-Traces), as
# (conversations, weight). Eval traces come from bf16 (or an FP8 release): a calibration scores
# worse on another quant's sampled text, and no pipeline quant may write the text it is judged
# on. swe is 200 sessions: at 40, three rows carried half the excess and the draw spread was
# mostly which rows were drawn (docs/calibration.md); qbench streams its 2M+ context tokens in
# groups that fit the card
EVAL_SLICES = {"wild": (60, 0.80), "swe": (200, 0.20)}
RECALL_POOL = "recall_pool"   # every question, reference-scored once by `recall-slice`
RECALL_SLICE = "recall"       # the questions this model's reference clearly knows; not in the composite
# Per-model composite weights, quantization/composite/<org>__<model>.json: a model its publisher
# positions for one use (Qwen3.8-27B: coding and agents) is weighted for that use. Decide them
# from the publisher's description, before seeing which ladder a weighting favors.
COMPOSITE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "composite")

def composite_weights(job):
    """(weights {slice: w}, summary or None): the model's file, else EVAL_SLICES' defaults."""
    path = os.path.join(COMPOSITE_DIR, job.base_repo.replace("/", "__") + ".json")
    if not os.path.isfile(path):
        return {sl: w for sl, (_, w) in EVAL_SLICES.items()}, None
    with open(path) as f:
        spec = json.load(f)
    w = spec["weights"]
    assert set(w) == set(EVAL_SLICES) and abs(sum(w.values()) - 1) < 1e-6, f"{path}: weights must cover {list(EVAL_SLICES)} and sum to 1"
    return w, spec.get("summary")
EVAL_SEED = 1
# Diagnostic slices, constructed by ctx_trace.py with scaffolding disjoint from calibration's:
# never in the composite, only in the card's worst-slice check against a reference ladder
DIAG_SLICES = {"ctx_user": "documents in a user turn", "ctx_tool": "documents as tool results",
               "ctx_ml": "multilingual documents", "loop": "tool-use loops", "self": "the model's own voice"}
DIAG_N = 30
# What each eval slice is and what it is for: TECHNICAL.md's slice section
SLICE_DOCS = {
    "wild": ("Real user prompts", "First user turns from WildChat-1M: real people's requests, in many languages, about half "
             "with pasted material. The unquantized model answers; the quant is scored on those answers.",
             "Everyday conversational use."),
    "swe": ("Real agent sessions", "Coding-agent sessions from Open-SWE-Traces: the task, the tool schemas, another agent's "
            "recorded actions and the real tool output, cut at an assistant turn that the unquantized model writes "
            "itself. Repositories are disjoint from any calibration source.",
            "The model's own turns deep inside long agentic contexts."),
    "ctx_user": ("Documents in a user turn", "Held-out web text, Wikipedia and source files pasted into a user turn "
                 "with a question about them. Constructed.", "Reading external text a user supplies."),
    "ctx_tool": ("Documents as tool results", "The same kinds of held-out documents returned by a tool call. "
                 "Constructed, with tool names and phrasing calibration never uses.", "Reading tool output."),
    "ctx_ml": ("Multilingual documents", "Wikipedia articles in 13 languages, in a user turn or as tool results. "
               "Constructed.", "Reading non-English text."),
    "loop": ("Tool-use loops", "Two or three tool calls in a row, each returning a document, then the model's answer. "
             "Constructed.", "Multi-step tool use."),
    "self": ("The model's own voice", "Conversational prompts held out of calibration, answered by the model.",
             "The model's own conversational register: where calibrating on the model's own chat is strongest."),
    "raw": ("Raw web text", "Plain web text (openwebtext), no chat template, scored at every position.",
            "A guard, not a target: no real use looks like this, so it bounds what a conversational "
            "calibration costs on text it does not cover."),
}

RAW_SPEC = { "source": "openwebtext10k", "rows": 50, "length": 2048, "stride": 2048 }   # qbench's raw slice

def trace_stats(job, sl):
    """(rows, context tokens, scored tokens) of an eval slice, or None: from its trace, else
    main/slices.json (recorded whenever the trace was present, published, fetched), else for raw
    its fixed spec (passages scored at every position)."""
    path = job.eval_trace(sl)
    if os.path.isfile(path):
        with open(path) as f:
            meta = json.load(f).get("meta", {})
        return meta.get("rows"), meta.get("input_tokens"), meta.get("output_tokens")
    rec = os.path.join(job.main, "slices.json")
    if os.path.isfile(rec):
        with open(rec) as f:
            got = json.load(f).get(sl)
        if got:
            return tuple(got)
    if sl == "raw":
        n = RAW_SPEC["rows"] * RAW_SPEC["length"]
        return RAW_SPEC["rows"], n, n
    return None

def record_slice_stats(job):
    """main/slices.json: every slice's trace size, kept when a trace is later absent (a fetched
    job has only what was published)."""
    rec = os.path.join(job.main, "slices.json")
    stats = {}
    if os.path.isfile(rec):
        with open(rec) as f:
            stats = json.load(f)
    for sl in list(EVAL_SLICES) + list(DIAG_SLICES) + ["raw"]:
        if (t := trace_stats(job, sl)) is not None:
            stats[sl] = list(t)
    os.makedirs(job.main, exist_ok=True)
    with open(rec, "w") as f:
        json.dump(stats, f, indent=1)
HERE = os.path.dirname(os.path.abspath(__file__))
# What a trace through an API needs of the generator's repo: its config, tokenizer and chat template
TOKENIZER_FILES = ["*.json", "*.jinja", "*.txt", "*.model", "*.tiktoken"]
EVAL_SELF_PROMPTS = os.path.join(HERE, "eval_self_prompts.json")       # held out of calibration
CODE_DOCS = os.path.join(HERE, "..", "deps", "vllm", "vllm", "**", "*.py")   # code documents for ctx slices


def eval_generator_api(job):
    """How eval traces generated through an API (ctx_trace --backend openai) name their generator: the served model,
    the endpoint's host, and each provider that wrote rows with the quantization it declares; None otherwise"""
    served, gen = collections.Counter(), None
    for sl in EVAL_SLICES:
        path = job.eval_trace(sl)
        if not os.path.isfile(path):
            continue
        with open(path) as f:
            gen = json.load(f).get("generator") or gen
        if gen:
            served.update({k[5:]: v for k, v in gen["stats"].items() if k.startswith("rows_")})
    if not gen:
        return None
    declared = {e.get("provider_name"): e.get("quantization") for e in gen.get("endpoints") or []}
    host = re.sub(r"^https?://", "", gen["base_url"]).split("/")[0]
    provs = [f"{p} (declared {declared[p]})" if declared.get(p) else p for p, _ in served.most_common() if p != "endpoint"]
    return f"{gen['model']} as served{' by ' + ', '.join(provs) if provs else ''} through {host}'s API"

def eval_generator_named(job):
    """The repo that wrote the eval traces' answers, when it is not the base model itself (e.g. an
    FP8 release generated through vLLM); None for the base model or no trace."""
    path = job.eval_trace(next(iter(EVAL_SLICES)))
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        model = json.load(f).get("model", "")
    m = re.search(r"models--([^/]+?)--([^/]+)/snapshots/", model)
    repo = f"{m.group(1)}/{m.group(2)}" if m else model
    return None if repo == job.base_repo else repo

def generator_backend(args):
    """The engine arguments every trace command passes to ctx_trace: vLLM with --vllm-args, an API endpoint with
    --openai-args, or exllamav3's own"""
    if args.backend == "openai":
        o = json.loads(args.openai_args)
        if not (o.get("base_url") and o.get("model")):
            raise SystemExit("--backend openai needs base_url and model in --openai-args")
        return ["--backend", "openai", "--openai", args.openai_args]
    return ["--backend", "vllm", "--vllm", args.vllm_args] if args.backend == "vllm" else []

def trace_generator(job, args):
    """(model path, backend args) for a trace command's --generator: the base model (bf16) by default, any repo or path
    otherwise (an FP8 release where bf16 does not fit). Never an EXL3 checkpoint: text from a quant scores one
    calibration against another quant's sampled text (docs/calibration.md); the calibration's 8bpw stand-in is
    `cal-traces --uncalibrated`, not a --generator."""
    src = args.generator or job.base_repo
    path = (src if os.path.isdir(src) else snapshot_download(repo_id=src, **job._snapshot_kw) if args.generator
            else job.base_snapshot())
    qc = json.load(open(os.path.join(path, "config.json"))).get("quantization_config") or {}
    if qc.get("quant_method") == "exl3" or os.path.isfile(os.path.join(path, "quantization_config.json")):
        raise SystemExit(f"--generator {src} is an EXL3 checkpoint; traces come from the base model or an FP8/bf16 release "
                         f"(cal-traces --uncalibrated for the 8bpw stand-in)")
    return path, generator_backend(args)

def generator_named(args):
    if args.backend == "openai":
        o = json.loads(args.openai_args)
        pin = (o.get("body", {}).get("provider") or {}).get("only")
        return f"{o['model']} at {o['base_url']}" + (f" (providers {', '.join(pin)})" if pin else "")
    return f"{args.generator}" if args.generator else "the base model (bf16)"

def collect_metadata(job, qbench, gguf_kld=False):
    """qbench: {slice: results list}. Excess KLD is each quant's KLD minus the slice's noise
    floor (bf16 rounding noise), so slices with different floors add up meaningfully."""
    data = { 'this_model': job.repo,
             'base_model': job.base_repo }

    base_sizes = tensor_survey_remote(job.base_repo, job.base_revision(record=False))
    data['base_disk_bytes'] = base_sizes['total']
    data['multimodal'] = base_sizes['encoder'] > 0

    data['eval_generator'] = eval_generator_named(job)
    data['eval_generator_api'] = eval_generator_api(job)
    data['generation_config'] = published_generation_config(job)[1]

    floor = {sl: parse_qbench(res, 'Noise floor')['kld'] for sl, res in qbench.items()}
    data['floor'] = floor
    ref_ppl = {sl: next(r['ppl'] for r in res if r.get('group') == 'reference')
               for sl, res in qbench.items()}
    composite = [sl for sl in EVAL_SLICES if sl in qbench]
    data['composite'] = len(composite) == len(EVAL_SLICES)
    W, data['composite_note'] = composite_weights(job)
    data['agentic'] = W.get('swe', 0) > W.get('wild', 0)        # the weights put agent work first
    data['eval_slices'] = {sl: (n, W[sl]) for sl, (n, _) in EVAL_SLICES.items()}
    data['base_raw_ppl'] = ref_ppl.get('raw')

    revs = []
    for rev in job.revisions():
        sizes = tensor_survey_local(job.revdir(rev))
        quant = quant_config(job, rev)
        if not quant:
            continue
        qb = {sl: parse_qbench(res, rev) for sl, res in qbench.items()}
        if any(v is None for v in qb.values()):
            continue
        excess = {sl: qb[sl]['kld'] - floor[sl] for sl in qb}
        r = { 'name': rev,
              'bits': quant['bits'],
              'head_bits': quant.get('head_bits'),
              'calibration': calibration_of(job, rev),
              'disk_bytes': sizes['total'],
              'embed_bytes': sizes['embed'],
              'encoder_bytes': sizes['encoder'],
              # The MTP draft: off by default in both engines (exllamav3 loads it only as a separate
              # draft model), and an external draft model is often the better choice where supported
              'mtp_bytes': sizes.get('mtp', 0),
              # What vLLM holds of the embedding in VRAM: nothing, its table is in host memory (`served_embed_bytes`)
              'embed_vram_bytes': served_embed_bytes(sizes, job.revdir(rev)),
              'excess': excess,
              'raw_excess': excess.get('raw'),
              'raw_ppl': qb['raw']['ppl'] if 'raw' in qb else None }
        if data['composite']:
            r['composite'] = sum(W[sl] * excess[sl] for sl in composite)
            r['dppl'] = 100 * sum(W[sl] * (qb[sl]['ppl'] / ref_ppl[sl] - 1)
                                  for sl in composite)
        revs.append(r)
    data['revisions'] = sorted(revs, key=lambda x: x['bits'])
    data['reference'] = reference_section(job, qbench, floor, data, gguf=gguf_kld) if data['composite'] else None
    data['thresholds'] = []
    for t in load_thresholds(job):
        label = t.get("label") or threshold_label(t["repo"])
        qb = {sl: parse_qbench(res, label) for sl, res in qbench.items()}
        if any(v is None for v in qb.values()):
            print(f"=== threshold {label} is not scored on every slice: left off the card ===")
            continue
        excess = {sl: qb[sl]['kld'] - floor[sl] for sl in qb}
        gguf_thr = t.get("engine") == "llamacpp"
        gguf_path = hf_hub_download(t['repo'], t['file']) if gguf_thr else None
        sz = quant_size(gguf_path) if gguf_thr else tensor_survey_remote(t['repo'], t['revision'])
        data['thresholds'].append({ 'repo': t['repo'], 'engine': t.get("engine", "transformers"),
                                    'name': f"{t['repo'].split('/')[-1]} {t['revision']}" if gguf_thr else t['repo'].split("/")[-1],
                                    'excess': excess,
                                    # as the size plot's axis: language-model weights without input embeddings, MTP
                                    # or a vision encoder (GGUF ships vision separately)
                                    'size': served_gib(sz, gguf_path),
                                    'composite': sum(W[sl] * excess[sl] for sl in composite) if data['composite'] else None,
                                    'raw_excess': excess.get('raw') })
    return data

_CANONICAL = {}

def canonical_repo(repo):
    """The Hub's own spelling of a repo id. The Hub answers to any capitalisation, but the HF cache names each repo's
    directory by the id as typed and shares no blobs between directories, and qbench keys a checkpoint by that id:
    Qwen/Qwen3.8-27B-FP8 and Qwen/Qwen3.8-27B-fp8 were two full 29 GB copies of one commit, scored as two
    checkpoints (2026-12-03). A local path, a bare word, or no network (HF_HUB_OFFLINE) passes through unchanged."""
    from huggingface_hub import constants
    if not repo or repo.count("/") != 1 or os.path.exists(repo) or constants.HF_HUB_OFFLINE:
        return repo
    if repo not in _CANONICAL:
        try:
            _CANONICAL[repo] = HfApi().model_info(repo).id
        except Exception as e:
            print(f"=== {repo}: no canonical id from the Hub ({type(e).__name__}); used as given ===")
            _CANONICAL[repo] = repo
        if _CANONICAL[repo] != repo:
            print(f"=== {repo} is {_CANONICAL[repo]} on the Hub: using that spelling ===")
    return _CANONICAL[repo]

#: Every option that names a repo, and what separates the repo from the rest of its value (None: the whole value)
REPO_OPTIONS = (("model", None), ("generator", None), ("threshold", "@"), ("threshold_gguf", "@"), ("reference", ":"),
                ("reference_gguf", None), ("reference_hf", "@"), ("trust_remote_code", None), ("card", None))

def canonicalize_args(args):
    """Every repo an invocation names, in the Hub's spelling, before any path, label or cache key derives from one
    (quant.py and evals.py both call this straight after parsing)"""
    for name, sep in REPO_OPTIONS:
        v = getattr(args, name, None)
        if not v:
            continue
        def fix(x, sep=sep):
            head, s, tail = x.partition(sep) if sep else (x, "", "")
            return canonical_repo(head) + s + tail
        setattr(args, name, [fix(x) for x in v] if isinstance(v, list) else fix(v))

def ref_label(repo, branch):
    return f"ref:{repo}@{branch}"

def threshold_label(repo):
    return f"thr:{repo}"

def load_thresholds(job):
    """main/thresholds.json: checkpoints qbench scored to draw as lines, [{repo, revision, engine}]"""
    path = os.path.join(job.main, "thresholds.json")
    if not os.path.isfile(path):
        return []
    with open(path) as f:
        return json.load(f)

def baseline_label(rev):
    return f"baseline:{rev}"

def ladders_of(branches):
    """Group a reference repo's branches into ladders by name: the part before the bit rate
    ('SC_4.00bpw_H5' -> 'SC'; '4.0bpw', '2.75bpw_H5' -> ''). Branches ending in _V<n> are
    vision-quantized twins of another rung (turboderp's SC_4.00bpw_H5_V6), skipped by name: the
    publisher's naming implies the text weights are the same as the twin's."""
    out = {}
    for b in sorted(branches):
        if b == "main" or re.search(r"_V\d+$", b):
            continue
        out.setdefault(re.sub(r"_?\d+(\.\d+)?bpw.*$", "", b), []).append(b)
    return out

def load_reference_info(job):
    """main/reference.json: the reference repos qbench scored, by ladder, and the uncalibrated
    baseline sweep. Accepts the earlier single-repo format."""
    path = os.path.join(job.main, "reference.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        info = json.load(f)
    if "repo" in info:   # 2026-10-03 format: one repo, labels ref/<branch>
        info = {"references": [{"repo": info["repo"], "ladders": {"": info["revisions"]}}], "baseline": {}}
    return info

# Which calibration trace a reference ladder was built from, by its publisher's convention (the
# configs do not record one): turboderp's SC_ ladders use the cal_trace.json on main; a set made
# by this pipeline records "conversational mix" per revision and publishes traces/calibration.json
def calibration_trace_of(repo, ladder, branches):
    try:
        if ladder == "SC":
            return hf_hub_download(repo, "cal_trace.json")
        with open(hf_hub_download(repo, "calibration.json", revision=next(iter(branches)))) as f:
            if json.load(f).get("calibration") == "conversational mix":
                return hf_hub_download(repo, "traces/calibration.json")
    except Exception:
        pass
    return None

def eval_prompt_snippets(job, sl, tok):
    """Per eval row, a few short windows of its first user message: what a calibration trace
    containing the same prompt would also contain. From the eval trace; for the self slice
    without one (not published before 2026-10-10), from the held-out list, whose text is
    sc_trace.py's CONVERSATIONS."""
    def windows(text):
        # 50-character windows at a quarter, half and three quarters of the prompt, clamped to it:
        # unclamped, a short prompt's first window started below zero and came out empty, and an
        # empty window is "found" in any text (5 false wild hits against turboderp's SC trace)
        text = text.strip()
        if len(text) < 60:
            return [text] if len(text) >= 20 else []
        out = []
        for f in (0.25, 0.5, 0.75):
            a = min(max(0, int(len(text) * f) - 25), len(text) - 50)
            out.append(text[a:a + 50])
        return [w for w in out if len(w) >= 20]
    path = job.eval_trace(sl)
    if os.path.isfile(path):
        with open(path) as f:
            rows = json.load(f)["rows"]
        out = []
        for r in rows:
            m = re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", tok.decode(r["input_ids"]), re.S)
            out.append(windows(m.group(1)) if m else [])
        return out if any(out) else None
    if sl == "self":
        sys.path.insert(0, os.path.join(HERE, "..", "deps", "exllamav3"))
        from sc_trace import CONVERSATIONS
        with open(EVAL_SELF_PROMPTS) as f:
            return [windows(CONVERSATIONS[r["conversation"]][0]) for r in json.load(f)["rows"]]
    return None

def contamination_map(job, info, slices):
    """{repo: {ladder: {slice: fraction of eval rows whose prompt is in that ladder's calibration}}},
    for ladders with a known calibration trace; cached in main/contamination.json."""
    cache = os.path.join(job.main, "contamination.json")
    if os.path.isfile(cache):
        with open(cache) as f:
            return json.load(f)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(job.base_repo, revision=job.base_revision(record=False))
    snippets = {sl: sn for sl in slices if (sn := eval_prompt_snippets(job, sl, tok))}
    out = {}
    for ref in info.get("references", []):
        if ref.get("type") == "gguf":           # imatrix data: not checked yet
            continue
        for ladder, branches in ref["ladders"].items():
            trace = calibration_trace_of(ref["repo"], ladder, branches)
            if not trace:
                continue
            with open(trace) as f:
                text = "\n".join(tok.decode(r.get("input_ids", []) + r.get("response_ids", [])) for r in json.load(f)["rows"])
            out.setdefault(ref["repo"], {})[ladder] = {
                sl: sum(any(w in text for w in ws) for ws in sn if ws) / max(1, sum(1 for ws in sn if ws))
                for sl, sn in snippets.items() }
            hit = {sl: round(v, 2) for sl, v in out[ref["repo"]][ladder].items() if v >= CONTAMINATED}
            print(f"=== calibration of {ref['repo']} ({ladder or 'plain'}) contains eval prompts: {hit or 'none'} ===")
    with open(cache, "w") as f:
        json.dump(out, f, indent=1)
    return out

CONTAMINATED = 0.05     # share of a slice's prompts found in a competitor's calibration

SERVED_AXIS = "weights in VRAM as served (GiB; no input embedding, vision encoder or MTP draft)"

def rev_served_gib(r):
    """One of this card's revisions on the served axis: the VRAM column's sum."""
    return (r['disk_bytes'] - r['embed_bytes'] - r.get('encoder_bytes', 0) - r['mtp_bytes'] + r['embed_vram_bytes']) / 1024**3

def served_embed_bytes(sz, path):
    """The token embedding as held in VRAM by the engine that serves the format. EXL3 under the plugin: none, its
    table is in host memory (`EXL3_EMBED_HOST`, on by default since 2026-11-15; docs/cpu-offload.md, "Phase 5").
    GGUF under llama.cpp: none either, it keeps `token_embd` on the CPU -- but a tied model's head is that table
    duplicated onto the GPU (no `output.weight`), so it counts once. Any other format (FP8, AWQ under vLLM) as
    stored. Before 2026-11-15 this counted every GGUF's `token_embd` as in VRAM, which llama.cpp never does: untied
    GGUF competitors were compared at more than they serve."""
    e = sz['embed']
    if isinstance(path, str) and path.endswith(".gguf"):
        return 0 if sz.get('head') else e
    if not path or not isinstance(path, str) or not os.path.isfile(os.path.join(path, "quantization_config.json")):
        return e
    return 0

def served_gib(sz, path):
    """Weights as served, the card's one size axis (its plots, its VRAM column, recall): everything the checkpoint
    holds in VRAM but the optional vision encoder and MTP draft, the embedding as `served_embed_bytes` holds it. As
    served is also as scored. Before 2026-11-12 the card mixed three: with the head but no embedding (section 1),
    without the head too (section 2 and TECHNICAL.md), and measured VRAM (recall)."""
    return (sz['total'] - sz['embed'] + served_embed_bytes(sz, path) - sz.get('mtp', 0) - sz.get('encoder', 0)) / 1024**3

def ladder_at(ladder, x, sl=None, reach=1.02):
    """A ladder's composite (or one slice's excess) at served size x, log-interpolated. Within
    `reach` of either end it extends the end segment's log-linear slope instead. Log, not linear,
    though a rate between rungs is a per-tensor K mix: on the 27B, the 3.5 bpw rung sits 4% under
    the log value of its 3 and 4 bpw neighbours for both the uncalibrated baseline and the recipe
    ladder (21-22% under the linear mean); only turboderp's published half rungs sit near linear
    (2.5: 9%, 3.5: 3.6% under it), with the same K map as the baseline's."""
    import numpy as np
    val = (lambda r: r['composite']) if sl is None else (lambda r: r['excess'][sl])
    pts = sorted((r['served'], val(r)) for r in ladder)
    if len(pts) < 2 or not pts[0][0] / reach <= x <= pts[-1][0] * reach or min(p[1] for p in pts) <= 0:
        return None
    xs, ly = [p[0] for p in pts], np.log([p[1] for p in pts])
    if xs[0] <= x <= xs[-1]:
        return float(np.exp(np.interp(x, xs, ly)))
    i = 0 if x < xs[0] else len(xs) - 2
    return float(np.exp(ly[i] + (x - xs[i]) * (ly[i + 1] - ly[i]) / (xs[i + 1] - xs[i])))

def reference_section(job, qbench, floor, data, gguf=False):
    """Section 2 of the card. Plot: every ladder -- this card's and each reference's -- as excess
    KLD relative to the uncalibrated baseline at equal served size, so no ladder is drawn as a
    perfect line and all share one denominator (its draw noise is common-mode: order and gaps
    between ladders survive). Table: for each revision of ours, the most competitive reference
    ladder at its served size, log-interpolated between rungs (asterisked where extrapolated past
    a ladder's end). Raw text stays out, as on the rest of the card."""
    info = load_reference_info(job)
    if not info:
        return None
    import numpy as np
    slices = [sl for sl in qbench if sl != "raw"]
    # Sizes as served, as on the rest of the card: every comparison here is made at that size
    recorded = info.get("sizes", {})
    def survey(path, label=None):
        sz = recorded.get(label) or quant_size(path)
        # The comparison axes count language-model weights only: GGUF keeps the vision encoder in
        # a separate mmproj file and drops the MTP draft, so EXL3's (0.85 GiB + 0.12 GiB on an
        # Ornith-9B checkpoint) would otherwise read as size that buys nothing
        return { 'size': served_gib(sz, path), 'total': sz['total'] / 1024**3, 'served': served_gib(sz, path),
                 'bits': sz.get('bits'), 'head_bits': sz.get('head_bits'), 'gguf': path.endswith(".gguf") }
    def arm(label, path, need):
        # The composite's slices are required (every comparison is built on them); any other slice
        # counts where scored -- a reference scored on the eval slices but never on raw text still
        # belongs in the comparison, and dropping it silently emptied the card's section 2
        rows = {sl: parse_qbench(qbench[sl], label) for sl in need}
        if any(rows.get(sl) is None for sl in EVAL_SLICES if sl in need):
            return None
        rows = {sl: r for sl, r in rows.items() if r is not None}
        ex = {sl: rows[sl]['kld'] - floor[sl] for sl in rows}
        return { **survey(path, label), 'label': label, 'excess': ex,
                 'composite': sum(w * ex[sl] for sl, w in composite_weights(job)[0].items()) }
    interp = ladder_at
    W = composite_weights(job)[0]
    def geo(a, b, skip=()):
        """Weighted geometric mean of per-slice ratios of total divergence -- excess plus the slice's noise
        floor -- over the composite's slices ({slice: excess} each). Total, because the floor is what a user
        sees beneath any quant: a gap far below it compresses toward 1 instead of reading as a large ratio of
        two tiny numbers (Qwen3.8-27B 6 bpw, wild: excess 0.00040 against 0.00030 is 1.33, total 1.11), while
        a gap well above it is nearly unchanged. Every slice counts at its weight, whatever its scale.
        Returns (ratio, [], whether both sides are under 2x the floor on every slice)."""
        use = [sl for sl in W if sl not in skip] or list(W)
        tw = sum(W[sl] for sl in use)
        r = float(np.exp(sum(W[sl] / tw * np.log((a[sl] + floor[sl]) / (b[sl] + floor[sl])) for sl in use)))
        return r, [], all(max(a[sl], b[sl]) < 2 * floor[sl] for sl in use)

    every = list(qbench)                    # raw included: TECHNICAL.md shows every slice
    ours = {r['name']: arm(r['name'], job.revdir(r['name']), every) for r in data['revisions']}
    ours = {k: v for k, v in ours.items() if v}
    if not ours:
        return None
    lo = min(v['served'] for v in ours.values()) * 0.85; hi = max(v['served'] for v in ours.values()) * 1.15
    contam = contamination_map(job, info, every)
    ladders = []   # (display name, [rungs])
    whole = {}     # display name -> every scored rung
    # GGUF sets never join this relative comparison: a baseline of uncalibrated EXL3 has nothing to do with them,
    # and on its scale they mostly stretch the axis. With --gguf-kld (a per-model call) their ladders go on the
    # card's section 1 plot instead, as absolute excess KLD at size, where any two points compare across sizes too
    data['gguf_ladders'] = []
    if gguf:
        for ref in (r for r in info["references"] if r.get("type") == "gguf"):
            for name, branches in ref["ladders"].items():
                rungs = [dict(r, branch=b) for b, p in branches.items()
                         if (r := arm(ref_label(ref["repo"], b), p, every))]
                if rungs:
                    data['gguf_ladders'].append((ref["repo"], sorted(rungs, key=lambda r: r['size'])))
    compared = [ref for ref in info["references"] if ref.get("type") != "gguf"]
    for ref in compared:
        named = [n for n in ref["ladders"]]
        for name, branches in ref["ladders"].items():
            rungs = [arm(ref_label(ref["repo"], b), p, every) for b, p in branches.items()]
            for r, b in zip(rungs, branches):
                if r:
                    r['branch'] = b
                    r['contaminated'] = sorted(sl for sl, v in contam.get(ref["repo"], {}).get(name, {}).items()
                                               if v >= CONTAMINATED)
            # rungs far outside this card's size range (SC's 1.4-1.8 bpw against a 2-6 bpw set) add nothing
            # to the plots; the table interpolates on the whole ladder, so a rung just outside still brackets
            disp = ref["repo"] if len(named) == 1 else f"{ref['repo']} ({name or 'plain'})"
            whole[disp] = [r for r in rungs if r]
            rungs = [r for r in rungs if r and lo <= r['served'] <= hi]
            if rungs:
                ladders.append((disp, rungs))
    if not ladders:
        return None
    base = [a for a in (arm(baseline_label(rev), p, list(EVAL_SLICES)) for rev, p in info.get("baseline", {}).items()) if a]

    def describe_slice(sl):
        return DESCRIBE.get(sl) or DIAG_SLICES.get(sl, sl)
    # Ratios are geo(): per-slice ratios of total divergence, geometrically weighted, so a gap under
    # the unquantized model's own rounding noise compresses toward 1 rather than being dropped; a row
    # where every slice is under 2x the floor is still marked as noise
    # A slice any compared set was calibrated on is out of the worst-slice column for every row:
    # dropping it only against that set would leave the column measuring different things per row
    tainted = sorted({sl for _, rungs in ladders for x in rungs for sl in x.get('contaminated', ())})
    tainted_by = {sl: sorted({disp for disp, rungs in ladders for x in rungs if sl in x.get('contaminated', ())})
                  for sl in tainted}
    rows = []
    for r in data['revisions']:
        o = ours.get(r['name'])
        if not o:
            continue
        row = { 'name': r['name'], 'bits': r['bits'], 'size': o['size'], 'vs': None, 'interpolated': False,
                'near_floor': False, 'dropped': [] }
        # Every set at this rung's size as served, its ladder log-interpolated between rungs: a rung of the
        # same nominal rate can differ by its head bits (turboderp's SC_3.00bpw_H4 against plain H6), and
        # picking by rate handed the comparison to whichever spent more bytes. The strongest set is the one
        # our ratio against is highest; its nearest rung names it, and the size column says how far that is
        cands = []
        for disp, _ in ladders:
            full = whole[disp]
            v = {sl: interp(full, o['served'], sl) for sl in W}
            if all(x is not None for x in v.values()):
                skip = sorted({sl for x in full for sl in x.get('contaminated', ())})
                cands.append((geo(o['excess'], v, skip), disp, full))
        if cands:
            (ratio, dropped, allnear), disp, full = max(cands, key=lambda t: t[0][0])
            near = min(full, key=lambda x: abs(x['served'] - o['served']))
            lo_x, hi_x = min(x['served'] for x in full), max(x['served'] for x in full)
            d = o['served'] - near['served']
            row.update({ 'vs': ratio, 'near_floor': allnear, 'dropped': [describe_slice(sl) for sl in dropped],
                         'against': f"{disp}: {near['branch']}",
                         # past the ladder's ends by more than rounding (SC_6.00 sits 85 MiB under our 6.00):
                         # its end slope, extrapolated
                         'interpolated': not lo_x / 1.01 <= o['served'] <= hi_x * 1.01,
                         'size_delta': f"{d:+.2f} GiB" if abs(d) >= 0.1 else f"{d * 1024:+.0f} MiB",
                         'size_delta_pct': 100 * (o['served'] / near['served'] - 1) })
            rel = {sl: (o['excess'][sl] + floor[sl]) / (v + floor[sl]) for sl in slices if sl not in tainted
                   if sl in o['excess'] and (v := interp(full, o['served'], sl))}
            if rel:
                worst = max(rel, key=rel.get)
                row.update({ 'worst': rel[worst], 'worst_desc': describe_slice(worst) })
        rows.append(row)

    traces = []
    if len(base) >= 2:
        for disp, rungs in [("this card", list(ours.values()))] + ladders:
            # The baseline is extrapolated up to the card's own 10% size window, so a rung just past
            # its ends (Q6_K's ~6.6 real bpw against a 6 bpw top) still plots; drawn hollow
            bl, bh = min(b['served'] for b in base), max(b['served'] for b in base)
            ours_trace = disp == "this card"
            pts = []
            for x in sorted(rungs, key=lambda x: x['served']):
                b = {sl: interp(base, x['served'], sl, reach=1.1) for sl in W}
                if all(v is not None for v in b.values()):
                    # label: our bit rate, or the other set's branch / quant type. Head bits stay out of
                    # it, as they do for ours: a branch name carries a non-default head where its
                    # publisher put one, and the served axis charges its bytes
                    lab = f"{x['bits']:.2f}" if ours_trace else re.sub(r"(?i)bpw", "", str(x.get('branch') or x['label']))
                    # extrapolated only past the baseline's ends by more than rounding (a recipe rung's
                    # body can come out a hair under its uniform namesake's)
                    pts.append((x['served'], geo(x['excess'], b)[0], not bl * 0.995 <= x['served'] <= bh * 1.005, lab))
            if pts:
                traces.append({ 'name': disp, 'points': pts, 'ours': disp == "this card" })
    return { 'rows': rows, 'traces': traces, 'repos': [r["repo"] for r in compared],
             'baseline': len(base) >= 2, 'slices': slices, 'slice_descs': [describe_slice(sl) for sl in slices],
             'ladders': ladders, 'whole': whole, 'ours': ours, 'base': base,
             'tainted': [{'slice': describe_slice(sl), 'by': tainted_by[sl]} for sl in tainted],
             'parity': [{'repo': ref['repo'], 'excess': {describe_slice(sl): row['kld'] - floor[sl] for sl in every
                                                         if (row := parse_qbench(qbench[sl], ref_label(ref['repo'], 'bf16')))},
                         'floor': {describe_slice(sl): floor[sl] for sl in every}}
                        for ref in info.get('references', []) if ref.get('parity')] }

def slice_comparisons(job, qbench, floor, data, ref):
    """TECHNICAL.md's per-slice section: for each slice, every ladder's excess by size (the plot)
    and ours against each ladder at the same size as served (the table), cells where both sit
    under 2x the slice's noise floor marked. Without references, ours (and the baseline) only."""
    if ref:
        ours, ladders, base, whole = ref['ours'], ref['ladders'], ref['base'], ref.get('whole', {})
    else:
        ours = {}
        for r in data['revisions']:
            ex = {sl: (row['kld'] - floor[sl]) for sl in qbench if (row := parse_qbench(qbench[sl], r['name']))}
            if ex:
                ours[r['name']] = {'label': r['name'], 'excess': ex,
                                   'size': rev_served_gib(r), 'served': rev_served_gib(r),
                                   'bits': r['bits']}
        ladders, base, whole = [], [], {}
    # GGUF ladders (card --gguf-kld) are out of section 2's baseline-relative comparison but belong here: these
    # plots are absolute excess by size, like section 1's, and without them a card with no other EXL3 set (the 9B)
    # shows one trace per slice
    ladders = list(ladders) + list(data.get('gguf_ladders') or [])
    out = []
    for sl in qbench:
        # Compared sets are drawn on the served axis their numbers are computed on
        xk = 'served'
        series = [("this card", [(o[xk], o['excess'][sl]) for o in ours.values() if sl in o['excess']], True)]
        series += [(disp, [(x[xk], x['excess'][sl]) for x in rungs if sl in x['excess']], False) for disp, rungs in ladders]
        if base and all(sl in b['excess'] for b in base):
            series.append(("uncalibrated EXL3 (baseline)", [(b[xk], b['excess'][sl]) for b in base], False))
        table = []
        for name, o in ours.items():
            if sl not in o['excess']:
                continue
            cells = []
            for disp, rungs in ladders:
                # each set at this rung's size as served, over its whole ladder, as in section 2's table
                full = [x for x in whole.get(disp, rungs) if sl in x['excess']]
                v = ladder_at(full, o[xk], sl) if full else None
                if v is None:
                    cells.append(None)
                    continue
                lo_x, hi_x = min(x[xk] for x in full), max(x[xk] for x in full)
                cells.append({ 'ratio': o['excess'][sl] / v, 'near': max(o['excess'][sl], v) < 2 * floor[sl],
                               'interpolated': not lo_x / 1.01 <= o[xk] <= hi_x * 1.01,
                               'contaminated': any(sl in x.get('contaminated', ()) for x in full) })
            table.append({ 'bits': o['bits'], 'excess': o['excess'][sl], 'cells': cells })
        table.sort(key=lambda t: t['bits'])
        n = trace_stats(job, sl)
        title, what, why = SLICE_DOCS.get(sl, (sl, "", ""))
        tainted_by = sorted({disp for disp, rungs in ladders for x in rungs if sl in x.get('contaminated', ())})
        anchor = re.sub(r"\s+", "-", re.sub(r"[^\w\s-]", "", title.lower()).strip())
        out.append({ 'slice': sl, 'title': title, 'anchor': anchor, 'what': what, 'why': why, 'floor': floor[sl], 'tainted_by': tainted_by,
                     'weight': composite_weights(job)[0].get(sl), 'stats': n, 'series': series, 'table': table,
                     'ladders': [disp for disp, _ in ladders], 'plot': f"plots/slice_{sl}.png",
                     'thresholds': [(t['name'], t['excess'].get(sl)) for t in data.get('thresholds', [])] })
    return out

def plot_slice(sc, path, styles):
    """One slice: every ladder's excess KLD by size, log scale, the region under 2x the slice's
    noise floor shaded (differences there are within the unquantized model's own rounding noise)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SURF, INK, INK2, AXES, GRID = "#1f1f1f", "#ffffff", "#aaaaaa", "#555555", "#555555"
    OURS, BASE = "#eb6834", "#888888"
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=150)
    fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
    ax.grid(True, which="major", color=GRID, lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(AXES)
    ax.tick_params(colors=INK2, which="both")
    ys_all = []
    for name, pts, ours in sc['series']:
        pts = sorted(p for p in pts if p[1] > 0)
        if not pts:
            continue
        xs, ys = zip(*pts); ys_all += ys
        base = name.startswith("uncalibrated")
        color, mk = (OURS, "D") if ours else (BASE, "o" if len(xs) == 1 else None) if base else styles.get(name, (INK2, "o"))
        ax.plot(xs, ys, color=color, lw=2, ls=(0, (2, 2)) if base else "-", zorder=3 if ours else 2,
                marker=mk, markersize=5, markeredgecolor=SURF, label=name)
    ax.set_yscale("log")
    thr = [(n, v) for n, v in sc.get('thresholds', []) if v and v > 0]
    for name, v in thr:
        ax.axhline(v, color=INK2, lw=1.0, ls=(0, (6, 3)), zorder=1)
        ax.text(0.01, v, f"{name} {v:.5f}", transform=ax.get_yaxis_transform(), ha="left", va="bottom",
                fontsize=7, color=INK2)
    if ys_all:
        lo = min(min(ys_all), sc['floor'], *[v for _, v in thr]) / 1.5
        ax.set_ylim(lo, max([*ys_all, *[v for _, v in thr]]) * 1.5)
        ax.axhspan(lo, 2 * sc['floor'], color="#ffffff", alpha=0.07, lw=0, zorder=0)
        ax.axhline(2 * sc['floor'], color=INK2, lw=0.8, ls=":", zorder=1)
        ax.text(0.99, 2 * sc['floor'], "2x noise floor", transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                fontsize=7, color=INK2)
    ax.margins(x=0.06)
    ax.set_xlabel(SERVED_AXIS, color=INK2)
    ax.set_ylabel("excess KLD (log)", color=INK2)
    leg = ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.text(0.13, 0.97, sc['title'], fontsize=11, color=INK, va="top")
    fig.subplots_adjust(top=0.89, left=0.13, right=0.97, bottom=0.14)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)

def calibration_of(job, rev):
    path = os.path.join(job.revdir(rev), "calibration.json")
    if not os.path.isfile(path):
        return "unrecorded"
    with open(path) as f:
        return json.load(f).get("calibration", "unrecorded")

def tensor_category(name):
    m = f".{name}."
    if re.search(r"\.(vision|visual|vision_tower|vision_adapter|"
                 r"vision_projection|mm_projector|multi_modal|audio_tower)\.", m):
        return "encoder"
    if re.search(r"\.embed_tokens\.", m):
        return "embed"
    if re.search(r"\.lm_head\.", m) and not name.startswith("mtp."):
        return "head"
    # The MTP draft block (1.7% of an Ornith-9B 4 bpw checkpoint): a model feature, not quantized
    # weight a format comparison should be sized by -- GGUF conversions drop it
    if name.startswith("mtp.") or ".mtp." in m:
        return "mtp"
    return None

def quant_config(job, revision):
    conf_file = "quantization_config.json"
    conf_path = os.path.join(job.revdir(revision), conf_file)
    if os.path.isfile(conf_path):
        with open(conf_path, "r") as f:
            return json.load(f)
    return None

def tensor_survey(tensors):
    out = { 'total': 0,
            'embed': 0,
            'encoder': 0,
            'head': 0,
            'mtp': 0 }
    for name, size in tensors:
        out['total'] += size
        cat = tensor_category(name)
        if cat:
            out[cat] += size
    return out

# A weightless stand-in for a published quant (`fetch`): {"repo", "revision"}; sizes are read
# from the Hub's safetensors headers instead
PUBLISHED_MARKER = "published.json"
FETCHED_REFERENCE = "_fetched_reference.json"     # in a fetched job dir: reference.json as published

def tensor_survey_local(path):
    marker = os.path.join(path, PUBLISHED_MARKER)
    if not globmod.glob(os.path.join(path, "*.safetensors")) and os.path.isfile(marker):
        with open(marker) as f:
            m = json.load(f)
        return tensor_survey_remote(m["repo"], m["revision"])
    # a hub snapshot resolved for its configs only: the same survey from the Hub's headers
    hf = HF_SNAPSHOT.search(path.rstrip("/"))
    if hf and not hf.group(4) and not globmod.glob(os.path.join(path, "*.safetensors")):
        return tensor_survey_remote(f"{hf.group(1)}/{hf.group(2)}", hf.group(3))
    # The shards the index lists, as the Hub's metadata counts them: a branch inherits main's
    # files, and turboderp's carry cal_trace.safetensors (4 MiB of calibration token ids), which a
    # bare glob counted as weights
    index = os.path.join(path, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index) as f:
            shards = sorted(os.path.join(path, s) for s in set(json.load(f)["weight_map"].values()))
    else:
        shards = sorted(globmod.glob(os.path.join(path, "*.safetensors")))
    def tensors():
        for shard in shards:
            with open(shard, "rb") as f:
                n = int.from_bytes(f.read(8), "little")
                header = json.loads(f.read(n))
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                a, b = meta["data_offsets"]
                yield name, b - a
    return tensor_survey(tensors())

def gguf_tensor_survey(path):
    """tensor_survey for a GGUF: token_embd is the input embedding, output.weight the head,
    NextN blocks the draft (mtp); bits per weight from element counts, for the size axis."""
    from gguf import GGUFReader
    out = {'total': 0, 'embed': 0, 'encoder': 0, 'head': 0, 'mtp': 0}
    body_bytes = body_n = head_bytes = head_n = 0
    for t in GGUFReader(path).tensors:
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

def quant_size(path):
    """Sizes for a quant, in bytes: an EXL3 checkpoint dir (or its published stand-in) or a GGUF
    file, by category (embed, head, encoder, mtp) of the total."""
    if path.endswith(".gguf"):
        sz = gguf_tensor_survey(path)
        bits, head_bits = sz.pop('bits'), sz.pop('head_bits')
    else:
        sz = tensor_survey_local(path)
        with open(os.path.join(path, "quantization_config.json")) as f:
            q = json.load(f)
        bits, head_bits = q.get('bits'), q.get('head_bits')
    return { **sz, 'bits': bits, 'head_bits': head_bits }

def tensor_survey_remote(repo, revision):
    def tensors():
        meta = HfApi().get_safetensors_metadata(repo, revision=revision)
        for f in meta.files_metadata.values():
            for name, tensor in f.tensors.items():
                a, b = tensor.data_offsets
                yield name, b - a
    return tensor_survey(tensors())
    
def has_chat_template(job):
    """Does the base repo ship a chat template (standalone file or inline)?

    Base models often do not (meta-llama/Llama-3.2-3B), and qbench's `render` mode
    raises on them. Raw text is the right instrument for those anyway: it is the
    distribution they were trained on.
    """
    # From the local snapshot, which every stage downloads anyway: no Hub API call, so it
    # works under HF_HUB_OFFLINE=1 and on a host whose route to the Hub is flaky
    path = job.base_snapshot()
    if any(os.path.isfile(os.path.join(path, f)) for f in ("chat_template.jinja", "chat_template.json")):
        return True
    tc = os.path.join(path, "tokenizer_config.json")
    if os.path.isfile(tc):
        with open(tc) as f:
            return bool(json.load(f).get("chat_template"))
    return False

def parse_qbench(qbench, label):
    for res in qbench:
        if res['label'] == label:
            return res
    return None

UNCAL_README = """---
base_model: {base}
tags:
- exl3
- not-for-inference
---
# {name}: uncalibrated conversions (not for inference)

Working artifacts for [{repo}](https://huggingface.co/{repo}), not quants to run. Use that repo.

- `baseline/<rev>/`: uncalibrated EXL3 conversions of [{base}](https://huggingface.co/{base}) at
  the published bit rates, the common baseline every set on the model card is measured against.
  No calibration of any kind, so they favor no calibration, and are worse than every published quant.
- `generator/`: an uncalibrated 8 bpw conversion that generates the calibration trace's answers.

Each folder's `converter.json` records the exllamav3 converter that made it (git tree hashes);
the pipeline refuses to compare against a conversion from a different converter. Made and used by
`quantization/quant.py` in [vllm-exl3-plugin](https://github.com/yeasah/vllm-exl3-plugin)
(`upload --uncalibrated`, `fetch --uncalibrated`).
"""

def upload_uncalibrated(job, args):
    """The uncalibrated conversions (baseline ladder, calibration generator) to <repo>-uncalibrated:
    a separate repo, so its storage can be retired whole and it carries its own not-for-inference
    card; subfolders rather than branches, which further discourages loading them."""
    if os.path.isfile(os.path.join(job.dir, "FETCHED.json")):
        # its _baseline holds weightless size stand-ins, not conversions
        print("=== card-only job dir: no uncalibrated conversions to upload ==="); return False
    items = [(os.path.join(job.baseline, rev), f"baseline/{rev}") for rev in job.baseline_revisions()]
    if os.path.isfile(os.path.join(job.generator, "quantization_config.json")):
        items.append((job.generator, "generator"))
    if not items:
        print("=== no uncalibrated conversions to upload ==="); return True
    api = HfApi()
    api.create_repo(repo_id=job.uncal_repo, private=args.private, repo_type='model', exist_ok=True)
    readme = os.path.join(job.dir, "_uncal_README.md")
    with open(readme, "w") as f:
        f.write(UNCAL_README.format(name=job.name, repo=job.repo, base=job.base_repo))
    api.upload_file(path_or_fileobj=readme, path_in_repo="README.md", repo_id=job.uncal_repo,
                    commit_message=args.message or f"{job.name}: uncalibrated conversions, README")
    for local, remote in items:
        if not os.path.isfile(os.path.join(local, CONVERTER_FILE)):
            # built before converters were recorded: published as unknown, which a fetch refuses by default
            with open(os.path.join(local, CONVERTER_FILE), "w") as f:
                json.dump({"tree": None, "commit": None, "dirty": None,
                           "note": "made before the converter was recorded"}, f, indent=1)
        print(f"=== UPLOADING {local} -> {job.uncal_repo}/{remote} ===")
        api.upload_folder(folder_path=local, repo_id=job.uncal_repo, path_in_repo=remote,
                          commit_message=args.message or f"{job.name}: uncalibrated {remote}")
    return True

# Published JSON must not carry this machine's paths: they mean nothing elsewhere, and a re-card
# from a fetched stub once published the stubs' paths in place of the real sources. On upload,
# every absolute path becomes something resolvable anywhere.
# What a reference or threshold needs on disk to be keyed and sized; weights come only on a miss
CONFIGS_ONLY = ["*.json", "*.jinja", "*.txt", "*.model"]

HF_SNAPSHOT = re.compile(r"/models--([^/]+?)--([^/]+)/snapshots/([0-9a-f]{7,})(?:/(.+))?$")

#: Commit messages that say nothing about what changed: the scored-quants table shows the date alone for these
HUB_GENERIC_COMMIT = re.compile(r"huggingface_hub|upload-large-folder|^upload (folder|model|files?)\b|^upload \d+ files?$|"
                                r"^(add|upload|update)\s+\S+\.(gguf|safetensors|json|md|txt)$|^initial commit$", re.I)

#: The file whose last commit dates a scored quant, by kind: its weights, or what is written with them
PROVENANCE_FILES = ("quantization_config.json", "model.safetensors.index.json", "model.safetensors", "config.json")

def scored_identity(src):
    """(repo, commit, file or None) of a scored arm's source -- an HF cache path, its portable `hf:` form, or a
    {repo, revision} record -- else None (a local conversion)."""
    if isinstance(src, dict):
        return (src["repo"], src["revision"], src.get("file")) if src.get("repo") and src.get("revision") else None
    if src.startswith("hf:"):
        m = re.match(r"hf:([^@]+)@([0-9a-f]{7,})(?:/(.+))?$", src)
        return m.groups() if m else None
    m = HF_SNAPSHOT.search(src.rstrip("/"))
    return (f"{m.group(1)}/{m.group(2)}", m.group(3), m.group(4)) if m else None

def scored_provenance(job):
    """Every other quant the card's numbers came from, and the bf16 reference itself, at the commit actually scored:
    the last commit that touched its weights, with that commit's date and message. Read from the qbench projects
    (main/qbench-<slice>.yaml, every arm's resolved source), else reference.json; looked up on the Hub once and kept
    in main/provenance.json, which is published, so a fetched job re-cards without the Hub. A repo's head commit
    would say the wrong thing: unsloth's Qwen3.8-27B head reads "Upload imatrix" while its quant files date from the
    day before."""
    arms = {}
    for y in sorted(globmod.glob(os.path.join(job.main, "qbench-*.yaml"))):
        with open(y) as f:
            for m in (yaml.safe_load(f) or {}).get("models", []):
                if m["label"].startswith(("ref:", "thr:")) or m.get("group") == "reference":
                    arms.setdefault(m["label"], m.get("source") or {"repo": m.get("repo"), "revision": m.get("revision")})
    if not arms:
        info = load_reference_info(job) or {}
        for ref in info.get("references", []):
            for bs in ref.get("ladders", {}).values():
                for b, path in bs.items():
                    arms[ref_label(ref["repo"], b)] = path
    return provenance_of(job, arms)

def provenance_of(job, arms):
    """scored_provenance's rows for {label: source} (as scored_identity reads one), looked up once and kept in
    main/provenance.json"""
    cache_file = os.path.join(job.main, "provenance.json")
    cache = json.load(open(cache_file)) if os.path.isfile(cache_file) else {}
    api, rows, changed = None, [], False
    for label, src in arms.items():
        ident = scored_identity(src)
        if not ident:
            continue
        repo, sha, file = ident
        key = f"{repo}@{sha}" + (f"/{file}" if file else "")
        if key not in cache:
            from huggingface_hub import HfApi
            api = api or HfApi()
            entry = {"repo": repo, "revision": sha, "file": file}
            try:
                found = api.get_paths_info(repo, [file] if file else list(PROVENANCE_FILES), revision=sha, expand=True)
                found = sorted(found, key=lambda x: PROVENANCE_FILES.index(x.path) if x.path in PROVENANCE_FILES else -1)
                lc = found[0].last_commit if found else None
                if lc is None:
                    c = api.list_repo_commits(repo, revision=sha)[0]
                    lc = types.SimpleNamespace(oid=c.commit_id, title=c.title, date=c.created_at)
                entry.update(commit=lc.oid, title=lc.title, date=lc.date.date().isoformat())
            except Exception as e:      # no network, a deleted revision: the row keeps what the path says
                print(f"=== provenance: {key}: {type(e).__name__}: {e} ===")
            cache[key], changed = entry, True
        e = cache[key]
        rows.append({"label": label, "repo": repo, "revision": sha, "file": file, "commit": e.get("commit"),
                     "date": e.get("date"), "note": "" if not e.get("title") or HUB_GENERIC_COMMIT.search(e["title"])
                     else e["title"]})
    if changed:
        with open(cache_file, "w") as f:
            json.dump(cache, f, indent=1)
    def quant(r):           # what the row is called in the table: the rung, the GGUF type, or the checkpoint
        if r["label"].startswith("ref:"):
            return r["label"].split("@", 1)[1]
        return r["file"] or ("checkpoint" if r["label"].startswith("thr:") else "reference (bf16)")
    ladders = {r["repo"]: set() for r in rows}
    for r in rows:
        r["quant"] = quant(r)
        r["url"] = f"https://huggingface.co/{r['repo']}/commit/{r['commit'] or r['revision']}"
        # an EXL3 set's branches form ladders by their prefix; GGUF type names do not
        r["ladder"] = ((m.group(1) if (m := re.match(r"(.*?)_?\d", r["quant"])) else "")
                       if r["label"].startswith("ref:") and not r["file"] else "")
        ladders[r["repo"]].add(r["ladder"])
    for r in rows:          # named as the card names its ladders: by the branch prefix, "plain" for none
        r["set"] = r["repo"] + (f" ({r['ladder'] or 'plain'})" if len(ladders[r["repo"]]) > 1 else "")
    order = lambda r: (r["label"] != "HF BF16", r["label"].startswith("thr:"), r["set"],
                       float(m.group(1)) if (m := re.search(r"(\d+(?:\.\d+)?)bpw", r["quant"])) else 0, r["quant"])
    return sorted(rows, key=order)

def portable(path, job):
    """An absolute path as an identifier that means the same thing on any machine."""
    marker = f"/{job.name}/"
    local = os.path.join(job.dir, path.split(marker, 1)[1]) if marker in path else path   # another machine's job dir
    m = os.path.join(local, PUBLISHED_MARKER)
    if os.path.isfile(m):                       # a fetched stand-in: the published quant it stands for
        with open(m) as f:
            pub = json.load(f)
        if not pub.get("size_stand_in"):        # a baseline's stand-in only lends its size: not its identity
            return f"hf:{pub['repo']}@{pub['revision']}"
    hf = HF_SNAPSHOT.search(path.rstrip("/"))
    if hf:
        org, name, sha, rest = hf.groups()
        return f"hf:{org}/{name}@{sha}" + (f"/{rest}" if rest else "")
    if marker in path or os.path.abspath(local).startswith(os.path.abspath(job.dir) + os.sep):
        return os.path.relpath(local, job.dir)
    return f"local:{os.path.basename(path.rstrip('/'))}"

def portable_paths(obj, job, skip=("rows",)):
    """Every absolute-path string in a JSON value made portable; `skip` keys (trace rows: prompt
    text that could look like a path) are left untouched."""
    if isinstance(obj, dict):
        return {k: (v if k in skip else portable_paths(v, job, skip)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [portable_paths(v, job, skip) for v in obj]
    if isinstance(obj, str) and obj.startswith("/") and "\n" not in obj and len(obj) < 4096:
        return portable(obj, job)
    return obj

def stage_main(job, fetched):
    """main/ as published: a copy with portable JSON. A fetched job dir publishes the
    reference.json it fetched, not the one fetch rewrote to point at its local stand-ins."""
    stage = os.path.join(job.dir, "_upload_main")
    shutil.rmtree(stage, ignore_errors=True)
    # not published: qbench project files (local paths), part files, exploration rows kept for the
    # record, screening results on sampled slices (qb_<slice>.s<N>.json), and the canary's pair and verdict
    shutil.copytree(job.main, stage, ignore=shutil.ignore_patterns("qbench-*.yaml", "_qbench_parts", "_exploration_*",
                                                                   "qb_*.s[0-9]*.json", "_qb_canary.json", "canary.json"))
    original = os.path.join(job.dir, FETCHED_REFERENCE)
    if fetched and os.path.isfile(original):
        shutil.copyfile(original, os.path.join(stage, "reference.json"))
    # results rows for references the card does not compare against (dropped from reference.json,
    # e.g. a superseded release of this repo) stay local; the published results match the card
    ref_file = os.path.join(stage, "reference.json")
    if os.path.isfile(ref_file):
        with open(ref_file) as f:
            repos = {r["repo"] for r in json.load(f).get("references", [])}
        for qf in globmod.glob(os.path.join(stage, "qb_*.json")):
            with open(qf) as f:
                rows = json.load(f)
            keep = [r for r in rows if not r["label"].startswith("ref:") or r["label"][4:].split("@")[0] in repos]
            if len(keep) != len(rows):
                with open(qf, "w") as f:
                    json.dump(keep, f, indent=2)
    for f in [os.path.join(stage, "reference.json")] + globmod.glob(os.path.join(stage, "traces", "*.json")):
        if os.path.isfile(f):
            with open(f) as fh:
                d = json.load(fh)
            with open(f, "w") as fh:
                json.dump(portable_paths(d, job), fh, indent=None if os.path.getsize(f) > 1 << 20 else 1)
    return stage

def do_upload(job, args):
    if args.uncalibrated:
        if not upload_uncalibrated(job, args):
            return False
    if not args.quants:
        return True
    api = HfApi()
    api.create_repo(repo_id=job.repo,
                    private=args.private,
                    repo_type='model',
                    exist_ok=True)

    fetched = os.path.isfile(os.path.join(job.dir, "FETCHED.json"))
    gen_config, gen_record = published_generation_config(job)
    if gen_record and gen_record["action"] != "unchanged":
        print(f"=== generation_config.json {gen_record['action']} in each revision: the base model card's "
              f"{gen_record['mode']} sampling {gen_record['values']} ===")
    if fetched:
        print("=== fetched job dir: uploading main only (its revisions are weightless stand-ins) ===")
    for rev in ['main'] + ([] if fetched else job.revisions()):
        if not job.is_complete(rev):
            continue
        folder = stage_main(job, fetched) if rev == "main" else job.revdir(rev)
        if rev != "main" and gen_config is not None:
            with open(os.path.join(folder, "generation_config.json"), "w") as f:
                json.dump(gen_config, f, indent=2)
        msg = args.message or (f"{job.name}: model card, results and traces" if rev == "main"
                               else f"{job.name} {rev}")
        print(f"=== UPLOADING {job.revdir(rev)}: {msg} ===")
        api.create_branch(repo_id=job.repo,
                          branch=rev,
                          exist_ok=True)
        api.upload_folder(folder_path=folder,
                          repo_id=job.repo,
                          revision=rev,
                          commit_message=msg,
                          # the branch becomes exactly this folder: files an earlier upload had that this
                          # one does not are removed (the earlier revision stays in the branch history)
                          delete_patterns="*",
                          # qbench project files hold local paths; their results are published
                          ignore_patterns=["qbench-*.yaml", "_qbench_parts/*"])
        if rev == "main":
            shutil.rmtree(folder, ignore_errors=True)

def draw_thresholds(ax, lines, ys, color):
    """Horizontal lines at known checkpoints' excess ([(name, value)]), labelled at the left edge
    (the line tends to cross the ladder between 4 and 5 bpw, where the right side has rung labels),
    with the y range widened to keep them in view. Call before any explicit ylim."""
    lines = [(n, v) for n, v in lines if v and v > 0]
    for name, v in lines:
        ax.axhline(v, color=color, lw=1.0, ls=(0, (6, 3)), zorder=1)
        ax.text(0.01, v, f"{name} {v:.4f}", transform=ax.get_yaxis_transform(), ha="left", va="bottom",
                fontsize=7, color=color)
    if lines and ys:
        lo, hi = min(list(ys) + [v for _, v in lines]), max(list(ys) + [v for _, v in lines])
        ax.set_ylim(lo / 1.5, hi * 1.5)

def plot_quality_vs_size(job, meta, path):
    """Section 1 of the card: this card's own checkpoints, quality against size, no comparison."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SURF, INK, INK2 = "#1f1f1f", "#ffffff", "#aaaaaa"
    AXES, GRID, GRID2, LINE = "#555555", "#555555", "#444444", "#2a78d6"
    key = 'composite' if meta['composite'] else 'raw_excess'
    revs = [r for r in meta['revisions'] if r.get(key)]
    # language-model weights: no input embeddings, MTP or vision encoder, as GGUF files and section 2 count them
    xs = [rev_served_gib(r) for r in revs]
    ys = [r[key] for r in revs]
    ggufs = (meta.get('gguf_ladders') or []) if key == 'composite' else []
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.grid(True, which="minor", color=GRID2, lw=0.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(AXES)
    ax.tick_params(colors=INK2, which="both")
    # with other sets on the plot, ours takes section 2's style (orange diamonds), which the colourblind-checked
    # palette for other sets was chosen against; the blue alone is too close to that palette's cyan
    ours_color, ours_mk = ("#eb6834", "D") if ggufs else (LINE, "o")
    ax.plot(xs, ys, color=ours_color, lw=2, zorder=2, label="this card" if ggufs else None)
    ax.scatter(xs, ys, s=70, color=ours_color, marker=ours_mk, edgecolor=SURF, linewidth=1.5, zorder=3)
    for r, x, y in zip(revs, xs, ys):
        ax.annotate(f"{r['bits']:.2f} bpw", (x, y), xytext=(8, 4), textcoords="offset points",
                    fontsize=8, color=INK)
        ax.annotate(f"{y:0.4f}", (x, y), xytext=(8, -4), textcoords="offset points",
                    fontsize=6, color=INK)
    # GGUF ladders (card --gguf-kld) on the same absolute axes: any of their points compares with any of ours,
    # across sizes too, which the baseline-relative section 2 cannot show
    styles = other_set_styles(job) if ggufs else {}
    for name, rungs in ggufs:
        color, mk = styles.get(name, ("#bbbbbb", "o"))
        gx, gy = [r['served'] for r in rungs], [r['composite'] for r in rungs]
        ax.plot(gx, gy, color=color, lw=1.5, zorder=2, label=name)
        ax.scatter(gx, gy, s=55, color=color, marker=mk, edgecolor=SURF, linewidth=1.2, zorder=3)
        for r, x, y in zip(rungs, gx, gy):
            ax.annotate(r['branch'], (x, y), xytext=(7, -9), textcoords="offset points", fontsize=7, color=INK2)
        ys = ys + gy
    if ggufs:
        ax.legend(loc="upper right", fontsize=7.5, frameon=False, labelcolor=INK2)
    ax.set_yscale("log")
    ax.margins(x=0.1)
    draw_thresholds(ax, [(f"{t['name']} ({t['size']:.1f} GiB)", t[key]) for t in meta.get('thresholds', []) if t.get(key)], ys, INK2)
    ax.set_xlabel(SERVED_AXIS, color=INK2)
    ax.set_ylabel("excess KLD vs bf16 (log, lower is better)", color=INK2)
    fig.text(0.1, 0.97, f"{job.name}: quality vs size" + (", with GGUF" if ggufs else ""), fontsize=11.5, color=INK, va="top")
    sub = ("composite: " + " + ".join(f"{w:.2f} {DESCRIBE[sl]}" for sl, w in composite_weights(job)[0].items())
           if meta['composite'] else "raw web text (this model has no chat template)")
    fig.text(0.1, 0.915, sub, fontsize=7.5, color=INK2, va="top")
    fig.subplots_adjust(top=0.86, left=0.13, right=0.97, bottom=0.13)
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)

DESCRIBE = {"wild": "real user prompts (WildChat)", "swe": "real agent sessions (Open-SWE-Traces)"}

RECALL_BANDS = (("sure", "≥ 0.9"), ("firm", "0.7–0.9"), ("leaning", "0.5–0.7"), ("shaky", "0.3–0.5"), ("barely", "< 0.3"))
RECALL_BAR_WIDEN = 2     # draw noise reached 2x binomial in a band, over MiniCPM5-2B 3.00 and 5.00 and Ornith-1.5-9B 5.00

def recall_interval(p, n):
    """(low, high) around p: a 95% Wilson interval widened to cover conversion-to-conversion spread as well as
    sampling. Wilson rather than the normal form, whose bar collapses to nothing at 100%."""
    z = 1.96
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - RECALL_BAR_WIDEN * half), min(1.0, centre + RECALL_BAR_WIDEN * half)

def recall_section(job, revisions):
    """The card's recall numbers, or None when the model has no slice or only a thin one: too few questions in all shows
    no metric, whether or not --allow-thin scored it anyway. Confidence is not the test -- a model that hedges holds most
    of its facts below P 0.7 and its retention there is as measurable (recall_select.py) -- but a band with too few
    questions is left off the band plot."""
    path, trace = os.path.join(job.main, f"qb_{RECALL_SLICE}.json"), job.eval_trace(RECALL_SLICE)
    if not (os.path.isfile(path) and os.path.isfile(trace)):
        return None
    with open(trace) as f:
        selection = json.load(f)["meta"]["selection"]
    if selection["thin"]:
        print(f"=== recall slice is thin ({selection.get('confident', 0) + selection.get('below', 0)} questions): left off the card ===")
        return None
    thin_bands = set(selection.get("thin_bands") or [])
    with open(path) as f:
        results = {r["label"]: r for r in json.load(f)}
    def row(r, label, bits=None):
        return { "label": label, "bits": bits, "kept": r["recall_kept"], "errors": r["recall_confident_errors"],
                 "bands": {n: v for n, v in r["recall_bands"].items() if n not in thin_bands} }
    rows = [row(results[r['name']], f"{r['bits']:0.2f}", r['bits']) for r in revisions if "recall_kept" in results.get(r['name'], {})]
    if not rows:
        return None
    # Scored rather than selected: a question can fall out when the scoring pass and the choosing pass differ in the last bit
    known = next(results[r['name']]["recall_known_rows"] for r in revisions if "recall_kept" in results.get(r['name'], {}))
    # Other published quants of this model, every scored rung: unlike the KLD comparison, not clipped to this card's
    # size range, since where they fall off is the point of showing them
    info = load_reference_info(job) or {"references": []}
    sets = []
    sizes = info.get("sizes", {})
    def served_gb(label, path):
        """On the card's one size axis (`served_gib`), from the sizes qbench recorded; qbench's own measured VRAM
        only where a size was not recorded."""
        return served_gib(sizes[label], path) if label in sizes else results[label]["vram_gb"]
    for ref in info["references"]:
        for name, branches in ref.get("recall_ladders", ref["ladders"]).items():
            pts = [(served_gb(l, branches[b] if isinstance(branches, dict) else None), results[l]["recall_kept"])
                   for b in branches if "recall_kept" in results.get(l := ref_label(ref["repo"], b), {})]
            if pts:
                sets.append({ "name": set_name(ref, name),
                              "points": sorted(pts) })
    floor_bands = results.get("Noise floor", {}).get("recall_bands")
    return { "rows": rows, "questions": known, "confident": selection["confident"],
             "floor": {n: v for n, v in floor_bands.items() if n not in thin_bands} if floor_bands else None,
             # the reference's known facts by how firmly it held them, and bands too thin to plot
             "profile": [(n, 100 * selection["profile"][n]) for n, _ in RECALL_BANDS if n in selection.get("profile", {})],
             "thin_bands": [n for n, _ in RECALL_BANDS if n in thin_bands],
             "ours": [(rev_served_gib(r), results[r['name']]["recall_kept"], f"{r['bits']:0.2f}")
                      for r in revisions if "recall_kept" in results.get(r['name'], {})],
             "sets": sets, "styles": other_set_styles(job) }

def plot_recall(recall, path):
    """Kept by how firmly the unquantized model held the answer, a trace per rung, which no single figure can show."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SURF, INK, INK2, AXES, GRID = "#1f1f1f", "#ffffff", "#aaaaaa", "#555555", "#555555"
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=150)
    fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
    ax.grid(True, which="major", color=GRID, lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(AXES)
    ax.tick_params(colors=INK2, which="both")
    names = [n for n, _ in RECALL_BANDS]
    xs = range(len(names))
    colors = plt.cm.plasma([0.25 + 0.6 * i / max(1, len(recall['rows']) - 1) for i in range(len(recall['rows']))])
    offsets = [(i - (len(recall['rows']) - 1) / 2) * 0.05 for i in range(len(recall['rows']))]
    for r, color, off in zip(recall['rows'], colors, offsets):
        at = [x + off for x, n in zip(xs, names) if n in r['bands']]
        kept = [r['bands'][n]['kept'] for n in names if n in r['bands']]
        spans = [recall_interval(r['bands'][n]['kept'], r['bands'][n]['rows']) for n in names if n in r['bands']]
        ax.errorbar(at, [100 * k for k in kept],
                    yerr=[[100 * (k - lo) for k, (lo, _) in zip(kept, spans)], [100 * (hi - k) for k, (_, hi) in zip(kept, spans)]],
                    color=color, lw=2, marker="D", markersize=4.5, markeredgecolor=SURF, elinewidth=1, capsize=2,
                    label=f"{r['label']} bpw")
    if recall['floor']:
        ax.plot(xs, [100 * recall['floor'][n]['kept'] if 'kept' in recall['floor'].get(n, {}) else None for n in names],
                color=INK2, lw=1, ls=(0, (2, 2)), label="noise floor")
    ax.set_xticks(list(xs), [f"{n}\nP {label}" for n, label in RECALL_BANDS], color=INK2, fontsize=8)
    ax.set_ylim(top=102)
    ax.set_xlabel("how firmly the unquantized model held the answer", color=INK2)
    ax.set_ylabel("facts kept (%)", color=INK2)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


# Other quant sets, in reference.json order. Chosen for the dark card surface so every pair stays apart under
# protanopia and deuteranopia (worst Machado-2009 OKLab dE 15+, normal vision 17+; the first four 22+ and 27):
# the old blue and violet were dE 6.5 apart for a protan reader. Mostly separated by lightness, which survives
# colour blindness where hue does not; each set also gets its own marker, so identity never rests on colour alone.
OTHER_SET_COLORS = ["#4e68ce", "#49cffc", "#eee354", "#c22d6d"]
OTHER_SET_MARKERS = ["o", "s", "^", "v"]

def set_name(ref, name):
    """A reference ladder's display name: the repo alone when it is the reference's only (KLD-plot) ladder, else the
    repo and the ladder ("plain" for the unprefixed one). One rule for every plot, so colours match up."""
    return ref["repo"] if len(ref["ladders"]) == 1 and name in ref["ladders"] else f"{ref['repo']} ({name or 'plain'})"

def other_set_styles(job):
    """{set display name: (color, marker)}, fixed by the set's place in reference.json, so a set keeps its colour
    on every plot of the card whichever others a plot leaves out."""
    info = load_reference_info(job) or {"references": []}
    names = [set_name(ref, name) for ref in info["references"] for name in ref["ladders"]]
    # a ladder only the recall plot has (wholly under --reference-min-bits) gets the next colour after them
    names += [n for ref in info["references"] for name in ref.get("recall_ladders", {})
              if (n := set_name(ref, name)) not in names]
    return {n: (OTHER_SET_COLORS[i % len(OTHER_SET_COLORS)], OTHER_SET_MARKERS[i % len(OTHER_SET_MARKERS)])
            for i, n in enumerate(names)}

def plot_recall_vs_size(recall, path):
    """Facts kept against VRAM: this card's ladder as a line, other published quants as unconnected, unlabelled
    points. Single conversions are noisy, and a line through them would draw one draw's dip as a feature of the set;
    as points they read as spread, and the low rungs still show how far a quant can fall."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SURF, INK, INK2, AXES, GRID, OURS = "#1f1f1f", "#ffffff", "#aaaaaa", "#555555", "#555555", "#eb6834"
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=150)
    fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
    ax.grid(True, which="major", color=GRID, lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(AXES)
    ax.tick_params(colors=INK2, which="both")
    xs, ys, tags = zip(*sorted(recall['ours']))
    ax.plot(xs, [100 * y for y in ys], color=OURS, lw=2, zorder=3, label="this card")
    ax.scatter(xs, [100 * y for y in ys], marker="D", s=30, color=OURS, edgecolor=SURF, zorder=4)
    for x, y, t in zip(xs, ys, tags):
        ax.annotate(t, (x, 100 * y), xytext=(0, -9), textcoords="offset points", ha="center", va="top",
                    fontsize=6.5, color=INK)
    for s in recall['sets']:
        color, mk = recall['styles'][s['name']]
        ax.scatter([x for x, _ in s['points']], [100 * y for _, y in s['points']], marker=mk, s=40, color=color,
                   edgecolor=SURF, linewidth=0.8, zorder=2, label=s['name'])
    ax.set_xlabel(SERVED_AXIS, color=INK2)
    ax.set_ylabel("facts kept (%)", color=INK2)
    leg = ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def plot_vs_reference(job, ref, path):
    """Section 2 of the card: each ladder relative to the uncalibrated baseline at equal served size,
    every point labelled (our bit rate and ratio; another set's branch or quant type)."""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SURF, INK, INK2, AXES, GRID = "#1f1f1f", "#ffffff", "#aaaaaa", "#555555", "#555555"
    OURS, BASE = "#eb6834", "#888888"
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
    ax.grid(True, which="major", color=GRID, lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(AXES)
    ax.tick_params(colors=INK2, which="both")
    ax.axhline(1.0, color=BASE, lw=1.5, ls=(0, (2, 2)), zorder=1, label="uncalibrated EXL3 (baseline)")
    ys_all = [1.0]
    any_ext = False
    labels = []     # (x, y, text, color, ours)
    styles = other_set_styles(job)
    for ti, t in enumerate(ref['traces']):
        xs, ys, ext, labs = zip(*t['points']); ys_all += ys
        color, mk = (OURS, "D") if t['ours'] else styles[t['name']]
        ax.plot(xs, ys, color=color, lw=2, zorder=3 if t['ours'] else 2, label=t['name'])
        ax.scatter([x for x, e in zip(xs, ext) if not e], [y for y, e in zip(ys, ext) if not e],
                   marker=mk, s=36, color=color, edgecolor=SURF, zorder=4)
        ax.scatter([x for x, e in zip(xs, ext) if e], [y for y, e in zip(ys, ext) if e],
                   marker=mk, s=36, facecolor=SURF, edgecolor=color, linewidth=1.5, zorder=4)
        any_ext = any_ext or any(ext)
        labels += [(x, y, f"{l}: {y:.2f}" if t['ours'] else l, INK if t['ours'] else color, t['ours'], ti)
                   for x, y, l in zip(xs, ys, labs)]
    lo, hi = min(ys_all), max(ys_all)
    pad = max(0.03, (hi - lo) * 0.14)
    ax.set_ylim(lo - pad, hi + pad)
    ax.margins(x=0.08)
    ax.set_xlabel(SERVED_AXIS, color=INK2)
    ax.set_ylabel("KLD incl. rounding noise, relative\nto uncalibrated EXL3 at equal size", color=INK2)
    if any_ext:
        ax.scatter([], [], marker="o", s=36, facecolor=SURF, edgecolor=INK2, linewidth=1.5,
                   label="hollow: past the baseline's sizes, extrapolated")
    leg = ax.legend(frameon=False, fontsize=7.5, loc="best")
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.text(0.13, 0.97, "Against other quants of this model", fontsize=11, color=INK, va="top")
    fig.subplots_adjust(top=0.89, left=0.15, right=0.97, bottom=0.13)

    # Greedy label placement, ours first. Each label goes on the side of its point away from the
    # other traces there (so a trace's labels sit consistently on its outer side), at the first
    # offset that overlaps no marker, line, placed label or the legend, stays in the axes, and sits
    # nearer its own point than any other trace's (a label must not read as a neighbour's)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    box = ax.get_window_extent(rend)
    taken = [leg.get_window_extent(rend)]
    disp = [(ax.transData.transform((x, y)), ti) for x, y, *_, ti in labels]
    for (px, py), _ in disp:
        taken.append(matplotlib.transforms.Bbox([[px - 5, py - 5], [px + 5, py + 5]]))
    lines = []
    for t in ref['traces']:         # the lines too, sampled along each segment
        d = ax.transData.transform([(p[0], p[1]) for p in t['points']])
        lines.append(d)
        for (x0, y0), (x1, y1) in zip(d[:-1], d[1:]):
            for f in np.linspace(0, 1, 12):
                px, py = x0 + f * (x1 - x0), y0 + f * (y1 - y0)
                taken.append(matplotlib.transforms.Bbox([[px - 1.5, py - 1.5], [px + 1.5, py + 1.5]]))
    ABOVE = [(0, 7, "center", "bottom"), (6, 6, "left", "bottom"), (-6, 6, "right", "bottom"), (0, 16, "center", "bottom")]
    BELOW = [(0, -7, "center", "top"), (6, -6, "left", "top"), (-6, -6, "right", "top"), (0, -16, "center", "top")]
    SIDES = [(7, 0, "left", "center"), (-7, 0, "right", "center")]
    def side(px, py, ti):
        """The side away from the other traces at this x: below a point every other trace runs above
        (and vice versa); in between, whichever side has fewer traces within reach."""
        up = down = near_up = near_down = 0
        for tj, d in enumerate(lines):
            if tj == ti or len(d) < 1 or not d[0][0] <= px <= d[-1][0]:
                continue
            oy = float(np.interp(px, d[:, 0], d[:, 1]))
            up, down = up + (oy > py), down + (oy < py)
            if abs(oy - py) < 60:
                near_up, near_down = near_up + (oy > py), near_down + (oy < py)
        if up and not down:
            return "below"
        if down and not up:
            return "above"
        return "below" if near_up > near_down else "above"
    for x, y, text, color, ours, ti in sorted(labels, key=lambda l: not l[4]):
        px, py = ax.transData.transform((x, y))
        prefer = BELOW if side(px, py, ti) == "below" else ABOVE
        offsets = prefer + SIDES + (ABOVE if prefer is BELOW else BELOW)
        best = None
        for dx, dy, ha, va in offsets:
            a = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                            fontsize=6.5 if ours else 6, color=color, zorder=5)
            bb = a.get_window_extent(rend).expanded(1.05, 1.1)
            cx, cy = (bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2
            own = np.hypot(cx - px, cy - py)
            # points coinciding with this one (within a few pixels) share its spot: being near them is fine
            nearest_other = min((np.hypot(cx - qx, cy - qy) for (qx, qy), tj in disp
                                 if tj != ti and np.hypot(qx - px, qy - py) > 6), default=1e9)
            inside = box.x0 <= bb.x0 and bb.x1 <= box.x1 and box.y0 <= bb.y0 and bb.y1 <= box.y1
            if inside and own < nearest_other and not any(bb.overlaps(t) for t in taken):
                best = a
                break
            a.remove()
        if best is None:    # nothing clear: the preferred side, overlapping
            dx, dy, ha, va = prefer[0]
            best = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                               fontsize=6.5 if ours else 6, color=color, zorder=5)
        taken.append(best.get_window_extent(rend))
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)

# Published in main/traces, so a set can be reproduced: (file in _traces, published name)
PUBLISHED_TRACES = [("cal.safetensors", "calibration.safetensors"),
                    ("cal.manifest.json", "calibration.manifest.json"),
                    ("cal_cal.json", "calibration.json"),
                    ("sampling.json", "sampling.json")] + \
                   [(f"eval_{sl}.json", f"eval_{sl}.json") for sl in list(EVAL_SLICES) + list(DIAG_SLICES) + [RECALL_SLICE]]

DATA_NOTICE = """# Data in this directory

These files make the quantizations in this repository reproducible. They contain token ids
(the base model's tokenizer) of text drawn from the sources below, plus answers generated by
the model itself. Redistributed under each source's terms; the share-alike terms of the
Wikipedia text apply to the files that contain it, not to the model weights.

| file | what it is | sources |
|---|---|---|
| `calibration.safetensors` | the packed calibration rows passed to exllamav3's `convert.py --cal_data` | as `calibration.json`, plus exllamav3's bundled calibration corpus |
| `calibration.json` | the conversational calibration trace before packing (documents, commits as diffs, tool loops, the model's own answers) | exllamav3's bundled corpus (C4, Wikipedia, code, technical text); Wikipedia 20231101 in 13 languages ([wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), CC BY-SA 3.0 / GFDL); commits from [bigcode/commitpackft](https://huggingface.co/datasets/bigcode/commitpackft) (MIT; only samples whose repository license is permissive, each under that license) |
| `calibration.manifest.json` | slice shares and composition of the packed rows | - |
| `sampling.json` | how every trace here was sampled: modes and the rules picking one per conversation; each trace row records its mode | the model publisher's recommendations (source inside) |
| `eval_wild.json` | the card's real-user-prompt eval: first user turns, answered by the unquantized model | [allenai/WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) (ODC-BY) |
| `eval_swe.json` | the card's agent-session eval: sessions cut at a turn the unquantized model rewrites | [nvidia/Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces) (CC BY 4.0) |
| `eval_ctx_user.json`, `eval_ctx_tool.json`, `eval_ctx_ml.json`, `eval_loop.json` | the diagnostic evals: held-out documents in a user turn, as tool results, multilingual, and in tool-use loops, answered by the unquantized model | [stas/openwebtext-10k](https://huggingface.co/datasets/stas/openwebtext-10k) (OpenWebText, CC0), [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext) (CC BY-SA 3.0), source files of [vLLM](https://github.com/vllm-project/vllm) (Apache 2.0), Wikipedia 20231101 (CC BY-SA 3.0 / GFDL) |
| `eval_self.json` | the diagnostic own-voice eval: prompts held out of calibration, answered by the unquantized model | the prompt list of exllamav3's `sc_trace.py` (MIT) |

Built with `quantization/quant.py eval-traces` and `cal-traces` in [vllm-exl3-plugin](https://github.com/yeasah/vllm-exl3-plugin).
"""

def publish_traces(job):
    """Copy the trace artifacts into main/traces under stable names; False if there are none."""
    have = [(src, dst) for src, dst in PUBLISHED_TRACES if os.path.isfile(os.path.join(job.traces, src))]
    if not have:
        return False
    out = os.path.join(job.main, "traces")
    os.makedirs(out, exist_ok=True)
    for src, dst in have:
        shutil.copyfile(os.path.join(job.traces, src), os.path.join(out, dst))
    with open(os.path.join(out, "DATA_NOTICE.md"), "w") as f:
        f.write(DATA_NOTICE)
    return True

def do_card(job, args):
    os.makedirs(job.main, exist_ok=True)

    qbench = {}
    for sl in list(EVAL_SLICES) + list(DIAG_SLICES) + ["raw"]:
        path = os.path.join(job.main, f"qb_{sl}.json")
        if os.path.isfile(path):
            with open(path) as f:
                qbench[sl] = json.load(f)
    if 'raw' not in qbench:
        print("=== no qbench results: run qbench first ===")
        return False
    record_slice_stats(job)
    meta = collect_metadata(job, qbench, gguf_kld=args.gguf_kld)
    plot_quality_vs_size(job, meta, os.path.join(job.main, "quality_vs_size.png"))
    meta['traces_published'] = publish_traces(job)
    note = os.path.join(job.dir, "card_note.md")      # per-job text under the card's intro, e.g. a superseded release
    meta['card_note'] = open(note).read().strip() if os.path.isfile(note) else None
    meta['recipe'] = any(os.path.isfile(os.path.join(job.revdir(r['name']), "recipe.yaml")) for r in meta['revisions'])
    # Two-sided rounding (`yaqa`): recorded per revision in calibration.json
    meta['yaqa'] = any("rounding" in json.load(open(os.path.join(job.revdir(r['name']), "calibration.json")))
                       for r in meta['revisions'] if os.path.isfile(os.path.join(job.revdir(r['name']), "calibration.json")))
    if meta['reference'] and meta['reference']['traces']:
        plot_vs_reference(job, meta['reference'], os.path.join(job.main, "vs_reference.png"))
    meta['recall'] = recall_section(job, meta['revisions'])
    if meta['recall']:
        plot_recall(meta['recall'], os.path.join(job.main, "recall.png"))
        if meta['recall']['sets']:
            plot_recall_vs_size(meta['recall'], os.path.join(job.main, "recall_vs_size.png"))
    # The base commit each revision declares it was made from: the card names it, and a ladder made from different
    # commits is refused rather than published as one
    bases = {json.dumps(json.load(open(p)).get("base"), sort_keys=True)
             for r in meta['revisions'] if os.path.isfile(p := os.path.join(job.revdir(r['name']), "calibration.json"))}
    bases.discard("null")
    if len(bases) > 1:
        raise SystemExit(f"=== revisions declare different base commits ({', '.join(sorted(bases))}): requantize or fix the records ===")
    meta['base_revision'] = json.loads(bases.pop())["revision"] if bases else None
    # A quantized token embedding: conditional, because reading one needs a newer exllamav3 than the checkpoints before it
    meta['scored'] = scored_provenance(job)
    meta['embed_quantized'] = any(json.load(open(os.path.join(job.revdir(r['name']), "calibration.json"))).get("embedding", {}).get("embed_bits", 16) < 16
                                  for r in meta['revisions'] if os.path.isfile(os.path.join(job.revdir(r['name']), "calibration.json")))

    # get base metadata and add content
    base_card = ModelCard.load(job.base_repo)
    base_metadata = base_card.data.to_dict()
    base_metadata['base_model'] = job.base_repo
    base_metadata['base_model_relation'] = 'quantized'
    if 'tags' not in base_metadata:
        base_metadata['tags'] = []
    base_metadata['tags'].append('exl3')
    card_data = ModelCardData(**base_metadata)
    card = ModelCard.from_template(card_data, template_path=args.template,
                                   show_ppl=args.ppl, **meta)
    card.save(os.path.join(job.main, "README.md"))

    # The companion: what each eval slice is, every slice compared, calibration, reproducing
    slices = slice_comparisons(job, qbench, meta['floor'], meta, meta['reference'])
    for sc in slices:
        plot_slice(sc, os.path.join(job.main, sc['plot']), other_set_styles(job))
    calib = {}
    for r in meta['revisions']:
        path = os.path.join(job.revdir(r['name']), "calibration.json")
        if os.path.isfile(path):
            with open(path) as f:
                calib = json.load(f)
            break
    weights, note = composite_weights(job)
    spec_path = os.path.join(COMPOSITE_DIR, job.base_repo.replace("/", "__") + ".json")
    weight_spec = json.load(open(spec_path)) if os.path.isfile(spec_path) else None
    env = Environment(loader=FileSystemLoader(os.path.dirname(os.path.abspath(args.template))))
    with open(os.path.join(job.main, "TECHNICAL.md"), "w") as f:
        f.write(env.get_template("technical.jinja").render(
            this_model=job.repo, base_model=job.base_repo, slices=slices, weights=weights, weight_note=note,
            weight_spec=weight_spec, calibration=calib, reference=meta['reference'], recall=meta['recall'], **{k: meta[k] for k in
            ('traces_published', 'eval_generator', 'eval_generator_api', 'multimodal', 'thresholds', 'embed_quantized', 'scored') if k in meta}))

def fetch_uncalibrated(job, args):
    """Populate a working job dir with the uncalibrated conversions published in <repo>-uncalibrated
    (baseline rungs, calibration generator), so `baseline` (and `cal-traces`) skip what is already
    made. Only what is missing locally is downloaded; nothing is marked FETCHED."""
    if os.path.isfile(os.path.join(job.dir, "FETCHED.json")):
        print("=== this job dir is card-only (fetched without --uncalibrated): fetch uncalibrated "
              "conversions into a working job dir instead ==="); return False
    api = HfApi()
    files = api.list_repo_files(job.uncal_repo)
    want = {}
    for f in files:
        parts = f.split("/")
        if parts[0] == "baseline" and len(parts) > 2:
            want.setdefault(f"baseline/{parts[1]}", os.path.join(job.baseline, parts[1]))
        elif parts[0] == "generator" and len(parts) > 1:
            want.setdefault("generator", job.generator)
    have = {r: d for r, d in want.items() if os.path.isfile(os.path.join(d, "quantization_config.json"))}
    for r in have:
        print(f"=== {r}: present locally, kept ===")
    todo = {r: d for r, d in want.items() if r not in have}
    if todo:
        stage = os.path.join(job.dir, "_uncal_fetch")
        snapshot_download(job.uncal_repo, local_dir=stage, allow_patterns=[f"{r}/*" for r in todo])
        for r, d in todo.items():
            os.makedirs(os.path.dirname(d), exist_ok=True)
            os.rename(os.path.join(stage, r), d)        # same filesystem: no second copy of the weights
            print(f"=== {r} -> {d} ===")
        shutil.rmtree(stage, ignore_errors=True)
    for p, why in converter_mismatches(list(want.values()), args).items():
        print(f"!! {p}: {why}; `baseline` and `qbench` will refuse it without --allow-converter-mismatch")
    print(f"=== fetched {len(todo)} uncalibrated conversion(s) from {job.uncal_repo} ===")
    return True

def do_fetch(job, args):
    """A card-only job directory from the published repo, no weights: main's results,
    reference.json and traces, each revision's configs, and weightless stand-ins (published.json)
    for every quant the card reads sizes from -- ours, each reference rung, and the uncalibrated
    baseline, which is not published: an uncalibrated conversion at the same bits and head bits is
    byte-identical in size to a calibrated one (Ornith-1.5-9B 4 bpw: 7311656070 bytes uncalibrated,
    default and mix alike), so our same-named revision stands in. The job is marked FETCHED, and
    every command but card and fetch refuses it. With --uncalibrated, instead: see fetch_uncalibrated."""
    if args.uncalibrated:
        return fetch_uncalibrated(job, args)
    api = HfApi()
    revs = [b.name for b in api.list_repo_refs(job.repo).branches if b.name != "main"]
    os.makedirs(job.main, exist_ok=True)
    os.makedirs(job.traces, exist_ok=True)
    snap = snapshot_download(job.repo, revision="main", allow_patterns=["qb_*.json", "reference.json", "slices.json", "traces/*"])
    for f in globmod.glob(os.path.join(snap, "qb_*.json")) + globmod.glob(os.path.join(snap, "slices.json")):
        shutil.copyfile(f, os.path.join(job.main, os.path.basename(f)))
    published = {dst: src for src, dst in PUBLISHED_TRACES}
    for f in globmod.glob(os.path.join(snap, "traces", "*")):
        name = os.path.basename(f)
        if name in published:
            shutil.copyfile(f, os.path.join(job.traces, published[name]))
    def stand_in(path, repo, revision, **extra):
        os.makedirs(path, exist_ok=True)
        for name in ("quantization_config.json", "calibration.json"):
            try:
                shutil.copyfile(hf_hub_download(repo, name, revision=revision), os.path.join(path, name))
            except Exception:
                if name == "quantization_config.json":
                    raise
        with open(os.path.join(path, PUBLISHED_MARKER), "w") as f:
            json.dump({"repo": repo, "revision": revision, **extra}, f, indent=1)
    for rev in revs:
        stand_in(job.revdir(rev), job.repo, rev)
    ref_path = os.path.join(snap, "reference.json")
    if os.path.isfile(ref_path):
        shutil.copyfile(ref_path, os.path.join(job.dir, FETCHED_REFERENCE))
        with open(ref_path) as f:
            info = json.load(f)
        for ref in info.get("references", []):
            if ref.get("type") == "gguf":       # sizes are recorded in reference.json; no stand-in needed
                continue
            for ladder in ref["ladders"].values():
                for b in ladder:
                    ladder[b] = os.path.abspath(os.path.join(job.dir, "_published", f"{ref['repo'].replace('/', '__')}@{b}"))
                    stand_in(ladder[b], ref["repo"], b)
        base = {}
        for rev in info.get("baseline", {}):
            if rev in revs:
                base[rev] = os.path.abspath(os.path.join(job.baseline, rev))
                stand_in(base[rev], job.repo, rev, size_stand_in="our same-named revision: an uncalibrated "
                         "conversion at the same bits and head bits is byte-identical in size")
            else:
                print(f"=== baseline {rev} has no published revision of the same name to stand in for its size: left out ===")
        info["baseline"] = base
        with open(os.path.join(job.main, "reference.json"), "w") as f:
            json.dump(info, f, indent=1)
    with open(os.path.join(job.dir, "FETCHED.json"), "w") as f:
        json.dump({"repo": job.repo, "revisions": revs, "fetched": stamp()}, f, indent=1)
    print(f"=== fetched {job.repo}: {len(revs)} revisions, card-only (no weights) ===")
    return True

def logit_cache_dir(job, args):
    """Each model owns its logit cache by default (<model>-exl3/_logit_cache, never uploaded), so
    pruning what one model's bench series did not use cannot touch another model's entries."""
    return os.path.abspath(args.logit_cache or os.path.join(job.dir, "_logit_cache"))

def gguf_pick(repo, q):
    """The one file in a GGUF repo whose quant suffix is exactly `q`, or None. The quant type is the whole suffix:
    "IQ3_XXS" must not take unsloth's "UD-IQ3_XXS" (a different recipe, then labelled as the plain type and possibly
    scored twice)."""
    files = [f for f in HfApi().list_repo_files(repo) if f.endswith(".gguf") and not f.startswith("mmproj")]
    m = [f for f in files if re.search(rf"(?<![A-Za-z0-9])(?<!UD-){re.escape(q)}\.gguf$", f, re.I)]
    if not m:
        print(f"=== {repo} has no {q} GGUF: left out ===")
    elif len(m) > 1:
        raise SystemExit(f"=== {repo}: {q} matches {m}; name the file's own quant suffix ===")
    return m[0] if m else None

def remote_code(args, repo):
    """Model-spec options letting transformers run code a checkpoint ships: only for a repo the user named with
    --trust-remote-code, never by default (qbench's engines refuse it unless a spec says so)"""
    if repo not in (getattr(args, "trust_remote_code", None) or []):
        return {}
    attn = getattr(args, "remote_code_attn", None)
    return { "trust_remote_code": True, **({ "attn_implementation": attn } if attn else {}) }

def qbench_project(job, args, slice_, arms, results=None):
    """One qbench project per slice: a bf16-generated eval trace, or raw web text. arms: [(label, path)]"""
    thr_repo = {threshold_label(t.partition("@")[0]): t.partition("@")[0] for t in getattr(args, "threshold", None) or []}
    project = { "title": f"{job.name}: {slice_}",
                "logit_cache": { "dir": logit_cache_dir(job, args),
                                 "max_size_gb": args.logit_cache_size },
                "models": [ { "label": "HF BF16", "group": "reference", "engine": "transformers",
                              "repo": job.base_repo, "revision": job.base_revision(),
                              "options": { "streaming": True, **remote_code(args, job.base_repo) } } ] +
                          [ { "label": label, "group": "threshold", "engine": "llamacpp", "source": os.path.abspath(path),
                              "options": { "n_gpu_layers": 999 } } if label.startswith("thr:") and path.endswith(".gguf") else
                            { "label": label, "group": "threshold", "engine": "transformers", "source": os.path.abspath(path),
                              "options": { "streaming": True, **remote_code(args, thr_repo.get(label)) } } if label.startswith("thr:") else
                            { "label": label, "group": "GGUF", "engine": "llamacpp", "source": os.path.abspath(path),
                                "options": { "n_gpu_layers": 999 } } if path.endswith(".gguf") else
                            { "label": label, "group": "EXL3", "engine": "exllamav3",
                              "source": os.path.abspath(path), **served_embedding(path) } for label, path in arms ],
                "output": { "results": os.path.abspath(results or os.path.join(job.main, f"qb_{slice_}.json")) } }
    if slice_ == "raw":
        # A guard, not a target: raw web text framed as nothing matches no real use
        project["test_data"] = dict(RAW_SPEC)
        project["tokenizer"] = { "repo": job.base_repo, "revision": job.base_revision(), "template": False }
    else:
        project["test_trace"] = os.path.abspath(job.eval_trace(slice_))
    return project

def qbench_parallel(job, args, sl, sl_arms, slots, script, out=None, project=None):
    """One slice over several GPUs: the bf16 reference and noise floor first, alone (two scorers
    missing the cache together would each compute it), then the quants split across the GPUs
    reading it from the shared cache, then their results merged into qb_<slice>.json in arm
    order. The reference and floor come from the reference pass; every part recomputes neither.
    GGUF arms go one card each, beside the rest, when the file is at most GGUF_CARD_SHARE of a card's free VRAM (each
    card listed, divided by its scorers). One bigger -- llama.cpp holds a model whole, and a 27B Q4_K_M (16 GB) fills
    more than one 16 GiB card where exllamav3 streams it -- or one that fails on a card, runs last, in one part that
    sees every GPU, as qbench_parity runs a bf16 GGUF. All of them went there until 2026-11-20, where a 12B's four
    GGUF arms ran one after another over 4x 24 GB.

    A card listed twice scores two parts side by side, as quantize converts two: a 12B's scorer peaked at 8 of 24 GiB
    and left the card mostly idle (2026-11-20). A scorer keeps row states on the card up to half its free VRAM, read
    at each pass, so two reading the same card would each claim the same half: each sharer gets a fixed share of
    that half instead (QBENCH_STATE_BUDGET_GB; one set by hand wins). Past its budget a row waits in host memory,
    which costs time, not results. Whether two scorers fit at all is the operator's call, as for conversions.
    `project` builds each part's project in place of qbench_project (evals.py's, whose arms carry their own engines)."""
    project = project or qbench_project
    part_dir = os.path.join(job.main, "_qbench_parts")
    os.makedirs(part_dir, exist_ok=True)
    budgets = {}
    def part(name, part_arms, slot):
        yml = os.path.join(part_dir, f"qbench-{sl}-{name}.yaml")
        res = os.path.join(part_dir, f"qb_{sl}-{name}.json")
        with open(yml, "w") as f:
            yaml.safe_dump(project(job, args, sl, part_arms, results=res), f, sort_keys=False)
        env = {**gpu_env(slot), **({"QBENCH_STATE_BUDGET_GB": budgets[slot]} if slot in budgets else {})}
        rc = run_logged([ "python3", script, yml, "-d", "0" ], job.log(f"qbench-{sl}-{name}"), env, echo=False)
        return res if rc == 0 and os.path.isfile(res) else None
    print(f"=== qbench {sl}: reference and noise floor on gpu {slots[0]} ===", flush=True)
    ref = part("ref", [], slots[0])
    if ref is None:
        report_failures(["reference"], f"qbench {sl}", {"reference": job.log(f"qbench-{sl}-ref")})
        return False
    split = [a for a in sl_arms if not a[1].endswith(".gguf")]
    gguf = [a for a in sl_arms if a[1].endswith(".gguf")]
    from collections import Counter
    width = Counter(slots)
    free = gpu_free_gib()
    # A GGUF arm a card holds runs on one card, beside the others; one too big (or failing there) runs last on all
    room = min((free.get(int(g), 0) / n for g, n in width.items()), default=0)
    local = [a for a in gguf if gguf_gib(a[1]) <= GGUF_CARD_SHARE * room]
    whole = [a for a in gguf if a not in local]
    k = min(len(slots), len(split))
    groups = [split[i::k] for i in range(k)] if k else []      # round-robin: neighbouring bitrates spread
    results = {}
    def task(key, name, arms):
        def run(slot, echo):
            results[key] = part(name, arms, slot)
            return results[key] is not None
        return run
    tasks = [(f"{sl} part {i} ({len(groups[i])} quants)", task(i, f"p{i}", groups[i])) for i in range(k)]
    logs = {f"{sl} part {i} ({len(groups[i])} quants)": job.log(f"qbench-{sl}-p{i}") for i in range(k)}
    for n, a in enumerate(local):
        tasks.append((f"{sl} GGUF {a[0]}", task(f"g{n}", f"g{n}", [a])))
    used = slots if local else slots[:k]
    shared = {g: n for g, n in Counter(used).items() if n > 1}
    if shared and not os.environ.get("QBENCH_STATE_BUDGET_GB"):
        for g, n in shared.items():
            if int(g) in free:
                budgets[g] = f"{0.5 * free[int(g)] / n:.2f}"
        print(f"=== qbench {sl}: " + ", ".join(f"{n} scorers on gpu {g}" + (f", {budgets[g]} GiB of row states each"
              if g in budgets else "") for g, n in shared.items()) + " ===", flush=True)
    if local:
        print(f"=== qbench {sl}: {len(local)} GGUF quant(s) one card each, beside the rest ===", flush=True)
    failed = run_jobs(tasks, used, "qbench") if tasks else []
    retry = [a for n, a in enumerate(local) if f"{sl} GGUF {a[0]}" in failed]
    if retry:
        print(f"=== qbench {sl}: {', '.join(a[0] for a in retry)} failed on one card; retrying on all of them ===", flush=True)
        whole += retry
    if not report_failures([f for f in failed if f in logs], "qbench", logs):
        return False
    if whole:
        cards = ",".join(dict.fromkeys(slots))
        print(f"=== qbench {sl}: {len(whole)} GGUF quants on gpu {cards} ===", flush=True)
        results["gguf"] = part("gguf", whole, cards)
        if results["gguf"] is None:
            report_failures([f"{sl} GGUF part"], "qbench", {f"{sl} GGUF part": job.log(f"qbench-{sl}-gguf")})
            return False
    with open(ref) as f:
        merged = [r for r in json.load(f) if r.get("group") in ("reference", "noise_floor")]
    by_label = {}
    for res in results.values():
        if res is None:
            continue
        with open(res) as f:
            by_label.update({r["label"]: r for r in json.load(f) if r.get("group") not in ("reference", "noise_floor")})
    missing = [label for label, _ in sl_arms if label not in by_label]
    if missing:
        print(f"=== qbench {sl}: no results for {', '.join(missing)} ===")
        return False
    merged += [by_label[label] for label, _ in sl_arms]
    with open(out or os.path.join(job.main, f"qb_{sl}.json"), "w") as f:
        json.dump(merged, f, indent=2)
    print(f"=== qbench {sl}: {len(sl_arms)} quants over {len(slots)} GPUs, merged ===", flush=True)
    return True

def qbench_parity(job, args, sl, parity_arms, slots, script):
    """A GGUF set's bf16 file, scored like a quant: what llama.cpp's numerics alone differ from the
    bf16 reference by. It may not fit one card (16.7 GB for a 9B), so llama.cpp gets every listed
    GPU in one process (its own layer split, not torch's). Optional: a failure is reported and the
    slice's results stand without it."""
    part_dir = os.path.join(job.main, "_qbench_parts")
    os.makedirs(part_dir, exist_ok=True)
    yml = os.path.join(part_dir, f"qbench-{sl}-parity.yaml")
    res = os.path.join(part_dir, f"qb_{sl}-parity.json")
    with open(yml, "w") as f:
        yaml.safe_dump(qbench_project(job, args, sl, parity_arms, results=res), f, sort_keys=False)
    print(f"=== qbench {sl}: GGUF bf16 parity on gpu {','.join(slots)} ===", flush=True)
    rc = run_logged([ "python3", script, yml, "-d", "0" ], job.log(f"qbench-{sl}-parity"),
                    {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": ",".join(slots)}, echo=False)
    if rc or not os.path.isfile(res):
        print(f"=== qbench {sl}: GGUF parity FAILED (exit {rc}); results stand without it ===")
        return False
    out = os.path.join(job.main, f"qb_{sl}.json")
    with open(out) as f:
        merged = json.load(f)
    with open(res) as f:
        add = {r["label"]: r for r in json.load(f) if r.get("group") not in ("reference", "noise_floor")}
    merged = [r for r in merged if r["label"] not in add] + list(add.values())
    with open(out, "w") as f:
        json.dump(merged, f, indent=2)
    return True

def merge_results(path, new_path):
    """qb_<slice>.json after a subset run: the new rows replace same-labelled ones, the rest stay
    (earlier variants, references and the baseline need not be rescored to keep their rows)."""
    with open(new_path) as f:
        new = json.load(f)
    old = []
    if os.path.isfile(path):
        with open(path) as f:
            old = json.load(f)
    labels = {r["label"] for r in new}
    keep_ref = [r for r in old if r.get("group") in ("reference", "noise_floor")]
    merged = (keep_ref or [r for r in new if r.get("group") in ("reference", "noise_floor")]) + \
             [r for r in old if r.get("group") not in ("reference", "noise_floor") and r["label"] not in labels] + \
             [r for r in new if r.get("group") not in ("reference", "noise_floor")]
    with open(path, "w") as f:
        json.dump(merged, f, indent=2)

SAMPLE_SEED = 0

def sample_spec(spec):
    """'swe=50,wild=20' -> {'swe': 50, 'wild': 20}"""
    return {k.strip(): int(v) for k, v in (x.split("=") for x in (spec or "").split(",") if x.strip())}

def sampled_trace(job, sl, n):
    """A fixed subset of a slice's eval trace, for screening (the same rows for every variant):
    eval_<slice>.s<n>.json, written once. Its own results (qb_<slice>.s<n>.json) and its own
    reference logits (the cache is keyed by trace), so it never mixes with the full slice."""
    key = f"{sl}.s{n}"
    out = job.eval_trace(key)
    if not os.path.isfile(out):
        import random
        with open(job.eval_trace(sl)) as f:
            t = json.load(f)
        if n >= len(t["rows"]):
            raise SystemExit(f"=== --sample {sl}={n}: the trace has only {len(t['rows'])} rows ===")
        idx = sorted(random.Random(SAMPLE_SEED).sample(range(len(t["rows"])), n))
        t["rows"] = [t["rows"][i] for i in idx]
        t["meta"] = {**t.get("meta", {}), "rows": n, "sample": {"of": os.path.basename(job.eval_trace(sl)),
                                                                 "seed": SAMPLE_SEED, "indices": idx}}
        with open(out, "w") as f:
            json.dump(t, f)
        print(f"=== {sl}: sampled {n} of its rows -> {os.path.basename(out)} ===")
    return key

def do_qbench(job, args):
    os.makedirs(job.main, exist_ok=True)
    revisions = [rev for rev in job.revisions() if job.is_complete(rev)]
    # Subsets for fast exploration: --revisions scores only those (merged into the existing results,
    # no references or baseline), --slices only those slices. Decisions still want a full run
    subset = bool(args.revisions or args.slices)
    base_want = []
    if args.revisions:
        want = [] if args.revisions == "none" else args.revisions.split(",")
        # baseline rungs by label (baseline:<rev>): a sampled or new slice needs its normalizer scored
        base_want = [w.split(":", 1)[1] for w in want if w.startswith("baseline:")]
        want = [w for w in want if not w.startswith("baseline:")]
        unknown = [r for r in want if r not in revisions] + [b for b in base_want if b not in job.baseline_revisions()]
        if unknown:
            print(f"=== no complete revision {', '.join(unknown)} ==="); return False
        revisions = [r for r in revisions if r in want]
    if not revisions and not (args.revisions and (args.reference or args.reference_gguf or args.threshold or base_want)):
        print("=== no revisions found ===")
        return False
    slices = [sl for sl in list(EVAL_SLICES) + list(DIAG_SLICES) + [RECALL_SLICE] if os.path.isfile(job.eval_trace(sl))] + ["raw"]
    if args.slices:
        alias = {"scored": list(EVAL_SLICES), "diag": list(DIAG_SLICES)}
        want = [x for w in args.slices.split(",") for x in alias.get(w, [w])]
        bad = [w for w in want if w not in slices]
        if bad:
            print(f"=== no eval trace for slice {', '.join(bad)} (have: {', '.join(slices)}) ==="); return False
        slices = [sl for sl in slices if sl in want]
    # --sample: screen on a fixed subset of a slice's rows (results and reference logits kept apart)
    samples = sample_spec(args.sample)
    bad = [sl for sl in samples if sl not in slices or sl == "raw"]
    if bad:
        print(f"=== --sample: {', '.join(bad)} not among the slices scored ==="); return False
    slices = [sampled_trace(job, sl, samples[sl]) if sl in samples else sl for sl in slices]
    missing = [sl for sl in EVAL_SLICES if not os.path.isfile(job.eval_trace(sl))]    # absent traces, not --slices
    if missing:
        print(f"=== no eval traces for {', '.join(missing)}: the card falls back to raw text "
              f"(run `eval-traces` first for the composite) ===")
    arms = [(rev, job.revdir(rev)) for rev in revisions]
    # Existing sets of this model's quants (each grouped into ladders by branch name), and the
    # uncalibrated baseline sweep from `baseline`: section 2 of the card
    references, recall_arms = [], []
    for ref in args.reference or []:
        (repo, *patterns) = ref.split(":")
        branches = [b.name for b in HfApi().list_repo_refs(repo).branches]
        # Rungs below --reference-min-bits are left out (turboderp's SC ladder runs down to 1.4)
        # Rungs above --reference-max-bits are left out (default 8.9 catches up to a hypothetical 8bpw + HQ)
        keep = lambda b, lo=args.reference_min_bits: (
            args.reference_max_bits >= float(re.search(r"(\d+(?:\.\d+)?)bpw", b).group(1)) >= lo
            and (len(patterns) == 0 or sum(int(re.search(pattern, b) is not None) for pattern in patterns) > 0))
        # configs only: qbench fetches a rung's weights itself if it has to run it (a cache miss);
        # sizes come from the Hub's safetensors headers. A fully cached series downloads no weights
        fetch = lambda b: snapshot_download(repo, revision=b, allow_patterns=CONFIGS_ONLY)
        ladders = {name: {b: fetch(b) for b in bs if keep(b)} for name, bs in ladders_of(branches).items()}
        ladders = {name: bs for name, bs in ladders.items() if bs}
        ref_entry = {"repo": repo, "ladders": ladders}
        # The recall plot shows each reference's whole ladder by default (--recall-min-bits): where a quant falls off
        # is the point there, while the KLD plots stay bounded. The rungs below --reference-min-bits are scored on
        # the recall slice only
        lo = min(args.recall_min_bits, args.reference_min_bits)
        recall_ladders = {name: {b: ladders.get(name, {}).get(b) or fetch(b) for b in bs if keep(b, lo)}
                          for name, bs in ladders_of(branches).items()}
        recall_ladders = {name: bs for name, bs in recall_ladders.items() if bs}
        if recall_ladders != ladders:
            ref_entry["recall_ladders"] = recall_ladders
            recall_arms += [(ref_label(repo, b), p) for name, bs in recall_ladders.items() for b, p in bs.items()
                            if b not in ladders.get(name, {})]
        references.append(ref_entry)
        arms += [(ref_label(repo, b), p) for bs in ladders.values() for b, p in bs.items()]
    if references and not args.allow_thin_baseline:
        # Section 2 plots every set relative to the baseline at each compared rate: at that rate, or interpolated
        # between rungs either side. A rate it covers neither way is a hole in the plot nobody asked for (the
        # Qwen3.6-35B-A3B pilot scored a whole old ladder, 2-6 bpw, against a one-rung baseline)
        rate = lambda name: float(re.search(r"(\d+(?:\.\d+)?)bpw", name).group(1))
        base_rates = sorted({rate(b) for b in job.baseline_revisions()})
        covered = lambda r: (any(abs(r - b) < 0.01 for b in base_rates)
                             or (len(base_rates) >= 2 and base_rates[0] < r < base_rates[-1]))
        ours_r = {rate(r) for r in revisions if re.search(r"\d+(?:\.\d+)?bpw", r)}
        refs_r = {rate(b) for ref in references for bs in ref["ladders"].values() for b in bs}
        thin = sorted(r for r in ours_r | refs_r if not covered(r))
        if thin:
            print(f"=== qbench refused: the EXL3 comparison covers rates {', '.join(f'{r:g}' for r in thin)} "
                  f"({'ours' if set(thin) <= ours_r else 'the reference' if set(thin) <= refs_r else 'ours and the reference'}), "
                  f"which the baseline ({', '.join(f'{b:g}' for b in base_rates) or 'none'}) neither has nor brackets. "
                  f"Build those rungs (`baseline -b ...`), bound the reference (--reference-min-bits / "
                  f"--reference-max-bits), or score anyway with --allow-thin-baseline ===")
            return False
    # GGUF sets: one ladder of the chosen quant types, scored by llama.cpp; with --gguf-parity, the
    # set's bf16 GGUF too, whose excess is llama.cpp's own numerics against the bf16 reference
    parity_arms = []
    for repo in args.reference_gguf or []:
        pick = lambda q, repo=repo: gguf_pick(repo, q)
        rungs = {q: hf_hub_download(repo, f) for q in args.gguf_quants.split(",") if (f := pick(q))}
        ref = {"repo": repo, "type": "gguf", "ladders": {"GGUF": rungs} if rungs else {}}
        if args.gguf_parity and (f := pick("bf16") or pick("f16")):
            ref["parity"] = hf_hub_download(repo, f)
            parity_arms.append((ref_label(repo, "bf16"), ref["parity"]))
        references.append(ref)
        arms += [(ref_label(repo, q), p) for q, p in rungs.items()]
    # Thresholds: a line to read the ladder against where no other set of quants exists (the
    # publisher's FP8), scored by the reference's engine, so its excess is the checkpoint's weights
    # alone; kept out of reference.json, which is what turns on the card's comparison section
    thresholds = []
    for t in args.threshold or []:
        repo, _, rev = t.partition("@")
        path = snapshot_download(repo, revision=rev or None, allow_patterns=CONFIGS_ONLY)
        thresholds.append({"repo": repo, "revision": os.path.basename(path.rstrip("/")), "engine": "transformers",
                           "label": threshold_label(repo)})
        arms.append((threshold_label(repo), path))
    # One GGUF file as a line (Q4_K_M, say), for a card that does not carry a whole GGUF ladder: scored by llama.cpp
    for t in args.threshold_gguf or []:
        repo, _, q = t.partition("@")
        if not q:
            raise SystemExit(f"=== --threshold-gguf {t}: name the quant type, REPO@QUANT ===")
        f = gguf_pick(repo, q)
        if not f:
            continue
        label = threshold_label(f"{repo}@{q}")
        thresholds.append({"repo": repo, "revision": q, "file": f, "engine": "llamacpp", "label": label})
        arms.append((label, hf_hub_download(repo, f)))
    if thresholds:
        tfile = os.path.join(job.main, "thresholds.json")
        prev = load_thresholds(job) if subset else []
        mine = {t["label"] for t in thresholds}
        with open(tfile, "w") as f:
            json.dump([t for t in prev if t.get("label", threshold_label(t["repo"])) not in mine] + thresholds, f, indent=1)
    baseline = {rev: os.path.join(job.baseline, rev) for rev in job.baseline_revisions()
                if not args.revisions or rev in base_want}
    if refuse_converter_mismatch(list(baseline.values()), args, "baseline"):
        return False
    if references or baseline:
        # Every compared quant's size, recorded where the scores are: a re-card from the published
        # repo then needs neither the weights nor a header the Hub cannot parse (GGUF)
        sizes = {label: quant_size(p) for label, p in arms + recall_arms if label.startswith("ref:")}
        sizes.update({baseline_label(rev): quant_size(p) for rev, p in baseline.items()})
        info = {"references": references, "baseline": baseline, "sizes": sizes}
        prev = load_reference_info(job) if args.revisions else None
        if prev:
            # a subset run adds or replaces its own references and keeps every other entry
            mine = {r["repo"] for r in references}
            info = {"references": [r for r in prev.get("references", []) if r["repo"] not in mine] + references,
                    "baseline": prev.get("baseline", {}), "sizes": {**prev.get("sizes", {}), **sizes}}
        with open(os.path.join(job.main, "reference.json"), "w") as f:
            json.dump(info, f, indent=1)
    base_arms = [(baseline_label(rev), p) for rev, p in baseline.items()]
    script = os.path.join(args.exllamav3dir, "eval", "qbench.py")
    slots = device_slots(args.device)        # a card listed twice scores two parts side by side (qbench_parallel)
    cards = list(dict.fromkeys(slots))
    if not subset and baseline and args.canary and not qbench_canary(job, args, revisions, baseline, cards, script):
        return False
    print(f"=== running bench on {' '.join(label for label, _ in arms + base_arms)}; slices: {' '.join(slices)} ===")
    series_start = datetime.datetime.now().replace(microsecond=0)
    for sl in slices:
        sl_arms = arms + (base_arms if sl.split(".")[0] in EVAL_SLICES else [])   # the baseline only enters through the composite
        if sl.split(".")[0] == RECALL_SLICE:
            sl_arms = sl_arms + recall_arms
        qbench_file = os.path.join(job.main, f"qbench-{sl}.yaml")
        final = os.path.join(job.main, f"qb_{sl}.json")
        out = os.path.join(job.main, f"_qb_{sl}.subset.json") if args.revisions else final
        with open(qbench_file, "w") as f:                        # the whole slice, as run (or as merged)
            yaml.safe_dump(qbench_project(job, args, sl, sl_arms, results=None if out == final else out), f, sort_keys=False)
        if len(slots) == 1 or len(sl_arms) < 2:
            # a lone GGUF arm still gets every GPU given: llama.cpp holds it whole (see qbench_parallel)
            gguf = any(p.endswith(".gguf") for _, p in sl_arms)
            rc = run_logged([ "python3", script, qbench_file, "-d", "0" ], job.log(f"qbench-{sl}"),
                            gpu_env(",".join(cards) if gguf else slots[0]))
            if rc:
                print(f"=== qbench on {sl} FAILED (exit {rc}) ===")
                return False
        elif not qbench_parallel(job, args, sl, sl_arms, slots, script, out=out):
            return False
        if out != final:
            merge_results(final, out); os.remove(out)
            print(f"=== qbench {sl}: {', '.join(l for l, _ in sl_arms)} merged into {os.path.basename(final)} ===")
    if parity_arms:
        for sl in slices:
            qbench_parity(job, args, sl, parity_arms, cards, script)
    # The series succeeded: reference logits it did not use (a superseded eval trace, a dropped
    # reference) can only be dead weight. Results and KL vectors are never pruned.
    record_slice_stats(job)
    # A subset series used only some slices' reference logits: pruning would evict the others
    if args.prune and not subset:
        print(f"=== pruning reference logits unused since {series_start.isoformat()} ===")
        run_logged([ "python3", os.path.join(args.exllamav3dir, "eval", "qbench_prune.py"),
                     logit_cache_dir(job, args), "--unused-since", series_start.isoformat() ], job.log("qbench-prune"))
    return True

#: A ladder rung's excess KLD on wild over its uncalibrated baseline's, at the same rate, above which `qbench` stops
#: before the full series. Every published ladder sat at 0.25-0.85 (2026-11-16: MiniCPM5-2B 0.23-0.25, Ornith-9B and
#: Qwen3.8-27B 0.39-0.52, Qwen3.6-35B-A3B 0.79, LFM2.5-8B-A1B 0.84-0.85), the worst research arm at 0.96, and wild's
#: draw noise is about 1%
CANARY_MAX_RATIO = 0.95
#: Excess KLD per half bit, across rates, on the ladders above (0.45-0.54): the bound's scale when no rung shares the
#: baseline's rate
CANARY_HALF_BIT = 0.5

def qbench_canary(job, args, revisions, baseline, slots, script):
    """Before a full series: one rung against its uncalibrated baseline on wild, the cheapest slice, so a ladder that
    is no better than uncalibrated (a broken calibration, a recipe gone wrong, a converter regression) stops the
    pipeline here rather than after every slice is scored -- the card may not show it, with one baseline rung. Its
    reference logits, noise floor and both arms' results land in qbench's cache, so the series that follows reuses
    them. The pair: the same rate if there is one; else the nearest, with the bound scaled by `CANARY_HALF_BIT` per
    half bit between them (a 3.50 rung against a 3.00 baseline must come in under 0.475). True to go on."""
    rate = lambda name: float(m.group(1)) if (m := re.search(r"(\d+(?:\.\d+)?)bpw", name)) else None
    ours = [r for r in revisions if rate(r) is not None]
    pairs = [(abs(rate(o) - rate(b)), rate(o) < rate(b), o, b) for o in ours for b in baseline if rate(b) is not None]
    if not pairs or not os.path.isfile(job.eval_trace("wild")):
        print("=== qbench canary: no rung and baseline to pair, or no wild trace; skipped ===")
        return True
    _, _, rev, base = min(pairs)
    bound = args.canary_max_ratio * CANARY_HALF_BIT ** ((rate(rev) - rate(base)) / 0.5)
    out = os.path.join(job.main, "_qb_canary.json")
    project = os.path.join(job.main, "qbench-canary.yaml")
    with open(project, "w") as f:
        yaml.safe_dump(qbench_project(job, args, "wild", [(rev, job.revdir(rev)), (baseline_label(base), baseline[base])],
                                      results=out), f, sort_keys=False)
    print(f"=== qbench canary: {rev} against {baseline_label(base)} on wild ===")
    if run_logged(["python3", script, project, "-d", "0"], job.log("qbench-canary"), gpu_env(slots[0])):
        print("=== qbench canary FAILED to run; see its log ===")
        return False
    rows = {r["label"]: r for r in json.load(open(out))}
    floor = rows["Noise floor"]["kld"]
    ratio = (rows[rev]["kld"] - floor) / (rows[baseline_label(base)]["kld"] - floor)
    ok = ratio <= bound
    with open(os.path.join(job.main, "canary.json"), "w") as f:
        json.dump({"revision": rev, "baseline": base, "slice": "wild", "ratio": ratio, "bound": bound, "passed": ok,
                   "at": datetime.datetime.now().replace(microsecond=0).isoformat()}, f, indent=1)
    if not ok:
        print(f"=== qbench canary FAILED: {rev} keeps {ratio:.3f} of {base}'s excess KLD on wild, over the {bound:.3f} "
              f"bound. A calibrated ladder has beaten its uncalibrated baseline by far more on every model so far "
              f"(0.25-0.85): check the calibration, recipe and converter before scoring the rest. --no-canary scores "
              f"anyway ===")
        return False
    print(f"=== qbench canary passed: {rev} at {ratio:.3f} of {base}'s excess on wild (bound {bound:.3f}) ===")
    return True

def job_in_use(job):
    """Other processes running against this job: a quant.py on its model, or anything (qbench, convert.py) whose
    command line names the job directory."""
    # Not this process or its ancestors: the shell that ran `quant.py clean` names the job in its own command line
    mine, pid = set(), os.getpid()
    while pid > 1 and pid not in mine:
        mine.add(pid)
        try:
            with open(f"/proc/{pid}/stat") as f:
                pid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    found = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) in mine:
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                argv = f.read().decode(errors="replace").split("\0")
        except OSError:
            continue
        line = " ".join(argv)
        if f"/{job.name}/" in line or f"/{job.name} " in line + " " or \
                (any(a.endswith("quant.py") for a in argv) and job.base_repo in argv):
            found.append((int(pid), line[:160]))
    return found

def promote_plan(job, suffix, aside):
    """The renames `promote` makes, as (kind, old, new): each `<rev>-<suffix>` takes `<rev>`'s place, and a `<rev>`
    already there moves to `<rev>-<aside>` first. Raises ValueError for anything that would collide or is unfinished."""
    tail = f"-{suffix}"
    rungs = [r for r in job.revisions() if r.endswith(tail)]
    if not rungs:
        raise ValueError(f"no revision ends in {tail}")
    plan, taken = [], set(job.revisions())
    for rev in rungs:
        canon = rev[:-len(tail)]
        if not job.is_complete(rev):
            raise ValueError(f"{rev} is not finished (no quantization_config.json)")
        if canon in taken:
            moved = f"{canon}-{aside}"
            if moved in taken:
                raise ValueError(f"{moved} already exists: pick another --aside")
            plan.append(("rung", canon, moved))
        plan.append(("rung", rev, canon))
    return plan


def _promote_files(job, old, new):
    """A revision's own files named for it: its recipe, measurement and logs (not the baseline's, shared by bit rate)."""
    out = []
    for d, names in ((os.path.join(job.dir, "_recipes"), (".yaml", ".measurement.json")),
                     (os.path.join(job.dir, "logs"), (".log", "-recipe.log"))):
        for ext in names:
            if os.path.isfile(os.path.join(d, old + ext)):
                out.append((os.path.join(d, old + ext), os.path.join(d, new + ext)))
    return out


def do_promote(job, args):
    """Make a suffixed variant the ladder's rung: each `<rev>-<suffix>` is renamed to `<rev>`, and the `<rev>` it replaces
    moves to `<rev>-<aside>` (nothing is deleted). The scored rows in every main/qb_*.json are relabelled in the same
    swap, so the card and compare see the promoted rung's scores under its new name without rescoring, and its recipe,
    measurement and logs follow it. A dry run unless --yes; refused while a process is running against the job. The hub
    is untouched: publishing the promoted rung is a new commit on its branch, a cutover like any republication."""
    try:
        plan = promote_plan(job, args.suffix, args.aside)
    except ValueError as e:
        print(f"=== promote refused: {e} ==="); return False
    swap = {old: new for _, old, new in plan}
    files = [f for _, old, new in plan for f in _promote_files(job, old, new)]
    results = sorted(globmod.glob(os.path.join(job.main, "qb_*.json")) +
                     globmod.glob(os.path.join(job.main, "_qbench_parts", "qb_*.json")))
    relabel = {}
    for path in results:
        with open(path) as f:
            rows = json.load(f)
        hits = [r["label"] for r in rows if r.get("label") in swap]
        if hits:
            relabel[path] = (rows, hits)
        clash = {swap[l] for l in hits} & {r.get("label") for r in rows if r.get("label") not in swap}
        if clash:
            print(f"=== promote refused: {os.path.relpath(path, job.dir)} already has rows for {', '.join(sorted(clash))} ===")
            return False
    for kind, old, new in plan:
        print(f"   {kind:6s} {old} -> {new}")
    for src, dst in files:
        print(f"   file   {os.path.relpath(src, job.dir)} -> {os.path.basename(dst)}")
    for path, (_, hits) in relabel.items():
        print(f"   rows   {os.path.relpath(path, job.dir)}: {', '.join(f'{l} -> {swap[l]}' for l in hits)}")
    if not args.yes:
        print("=== dry run: --yes makes these renames ==="); return True
    busy = job_in_use(job)
    if busy:
        for pid, line in busy:
            print(f"!! pid {pid}: {line}")
        print("=== promote refused: processes are running against this job ==="); return False
    # Labels first, each file whole (both names swap in one write), then the renames in plan order: the rung moving
    # aside before the one taking its name
    for path, (rows, _) in relabel.items():
        for r in rows:
            if r.get("label") in swap:
                r["label"] = swap[r["label"]]
        tmp = path + ".promote"
        with open(tmp, "w") as f:
            json.dump(rows, f, indent=2)
        os.replace(tmp, path)
    for _, old, new in plan:
        for src, dst in _promote_files(job, old, new):
            os.rename(src, dst)
        os.rename(job.revdir(old), job.revdir(new))
    print(f"=== promoted {', '.join(new for _, old, new in plan if old.endswith('-' + args.suffix))}; "
          "re-render the card (`card`) before publishing ===")
    return True


def do_clean(job, args):
    """After a ladder is published: remove what the job keeps that costs nothing to rebuild and was never
    uploaded -- the blended YAQA factor (re-averaged from its inputs by `yaqa`), the probe's factor and arms
    (main/probe.json stays), the upload staging copy, and conversion work directories beside finished rungs.
    --factors also removes the collected YAQA factors (a cloud pass each on a large model), --logits the reference
    logit cache (a bf16 pass per slice). A dry run, with sizes, unless --yes; refused while a process is running
    against the job."""
    def size(p):
        if os.path.isfile(p):
            return os.lstat(p).st_size
        total = 0
        for root, _, files in os.walk(p):
            for f in files:
                try:
                    total += os.lstat(os.path.join(root, f)).st_size
                except OSError:
                    pass
        return total
    targets = []
    def add(path, why):
        if os.path.lexists(path):
            targets.append((path, why))
    add(os.path.join(job.hess, "blend"), "blended YAQA factor (yaqa re-blends it from cal and ownvoice)")
    add(os.path.join(job.hess, YAQA_PROBE), "probe's YAQA factor")
    for rev in sorted(os.listdir(job.dir)) if os.path.isdir(job.dir) else []:
        if re.search(r"-probe(-|$)", rev) and os.path.isdir(os.path.join(job.dir, rev)):
            add(os.path.join(job.dir, rev), "probe arm (main/probe.json keeps its result)")
    add(os.path.join(job.dir, "_upload_main"), "upload staging copy")
    for rev in job.revisions():
        if job.is_complete(rev):
            add(os.path.join(job.revdir(rev), "_work"), f"conversion work directory of finished {rev}")
    for rev in job.baseline_revisions():
        add(os.path.join(job.baseline, f"_work-{rev}"), f"conversion work directory of finished baseline {rev}")
    if os.path.isfile(os.path.join(job.generator, "quantization_config.json")):
        add(os.path.join(job.traces, "_work-gen"), "conversion work directory of the finished generator")
    if args.factors:
        for name in ("cal", "ownvoice"):
            add(os.path.join(job.hess, name), f"collected YAQA factor '{name}' (expensive to rebuild)")
    if args.logits:
        add(logit_cache_dir(job, args), "reference logit cache (a bf16 pass per slice to rebuild)")
    if not targets:
        print("=== nothing to clean ==="); return True
    sizes = [size(p) for p, _ in targets]
    for (p, why), b in zip(targets, sizes):
        print(f"   {b / 2**30:8.2f} GiB  {os.path.relpath(p, job.dir)}  -- {why}")
    print(f"   {sum(sizes) / 2**30:8.2f} GiB in all")
    if not args.yes:
        print("=== dry run: --yes removes them ==="); return True
    busy = job_in_use(job)
    if busy:
        for pid, line in busy:
            print(f"!! pid {pid}: {line}")
        print("=== clean refused: processes are running against this job ==="); return False
    for p, _ in targets:
        shutil.rmtree(p) if os.path.isdir(p) and not os.path.islink(p) else os.remove(p)
    print(f"=== removed {sum(sizes) / 2**30:.2f} GiB ===")
    return True

def do_compare(job, args):
    """A table of scored revisions from main/qb_<slice>.json, for exploring variants: per slice,
    excess KLD as a share of the uncalibrated baseline at the same rate (log-interpolated
    between baseline rungs, absolute excess outside them); the model's composite (weighted geometric mean over its composite
    slices); with --base, every number as a ratio to that revision; the recipe's own-voice share."""
    import math
    import numpy as np
    qb = {}
    samples = sample_spec(args.sample)
    for sl in list(EVAL_SLICES) + list(DIAG_SLICES):
        p = os.path.join(job.main, f"qb_{sl}.s{samples[sl]}.json" if sl in samples else f"qb_{sl}.json")
        if os.path.isfile(p):
            with open(p) as f:
                qb[sl] = json.load(f)
        elif sl in samples:
            print(f"=== no {os.path.basename(p)}: score it with qbench --sample {sl}={samples[sl]} ==="); return False
    if args.slices:
        alias = {"scored": list(EVAL_SLICES), "diag": list(DIAG_SLICES)}
        want = [x for w in args.slices.split(",") for x in alias.get(w, [w])]
        qb = {sl: v for sl, v in qb.items() if sl in want}
    if not qb:
        print("=== no qbench results ==="); return False
    scored = sorted({r["label"] for v in qb.values() for r in v
                     if r.get("group") not in ("reference", "noise_floor") and not r["label"].startswith("baseline:")})
    revs = args.revisions.split(",") if args.revisions else scored
    if args.no_references:
        revs = [r for r in revs if not r.startswith("ref:")]
    base_revs = job.baseline_revisions()
    unmatched, interpolated = set(), set()
    def baseline_of(rev):        # the uncalibrated rung at the same rate: the longest baseline name it starts with
        if rev.startswith("ref:"):  # a reference rung: by its nominal bit rate (heads may differ)
            hit = re.search(r"(\d+(?:\.\d+)?)bpw", rev.split("@", 1)[-1])
            m = [b for b in base_revs if hit and abs(float(re.match(r"[\d.]+", b).group()) - float(hit.group(1))) < 0.01]
            return min(m, key=len) if m else None
        m = [b for b in base_revs if rev == b or rev.startswith(b + "-")]
        return max(m, key=len) if m else None
    def value(rev, sl):
        rows = {r["label"]: r for r in qb[sl]}
        fl = rows.get("Noise floor", {}).get("kld")
        r = rows.get(rev)
        if r is None or fl is None:
            return None
        b = rows.get(baseline_label(baseline_of(rev))) if baseline_of(rev) else None
        if b is None:               # no rung at its rate: log-interpolated at equal body bits, as on the card
            pts = sorted((x["bpw_layer"], x["kld"] - fl) for lab, x in rows.items()
                         if lab.startswith("baseline:") and x.get("bpw_layer"))
            at = r.get("bpw_layer")
            if at and len(pts) >= 2 and pts[0][0] <= at <= pts[-1][0] and min(p[1] for p in pts) > 0:
                interpolated.add(rev)
                return (r["kld"] - fl) / math.exp(np.interp(at, [p[0] for p in pts], np.log([p[1] for p in pts])))
        if b is None and base_revs and not args.base:
            unmatched.add(rev)          # outside the baseline ladder: absolute excess, marked, not a share
        return (r["kld"] - fl) / (b["kld"] - fl) if b else r["kld"] - fl
    def share(rev):
        if rev.startswith("ref:"):
            return "ref"
        if rev.startswith("thr:"):
            return "thr"
        try:
            with open(os.path.join(job.revdir(rev), "calibration.json")) as f:
                m = json.load(f).get("recipe", {}).get("measurement", "")
        except (FileNotFoundError, json.JSONDecodeError):
            return "-"
        hit = re.search(r"own-voice share ([0-9.]+)", m)
        return hit.group(1) if hit else ("custom" if m else "uniform")
    if not args.revisions:          # by rate, then references, uniform, then by share
        def key(rev):
            sh = share(rev)
            hit = re.search(r"(\d+(?:\.\d+)?)bpw", rev.split("@", 1)[-1])
            return (float(hit.group(1)) if hit else 99.0, baseline_of(rev) or rev, -2.0 if sh == "ref" else -1.0 if sh == "uniform" else
                    float(sh) if sh[0].isdigit() else 2.0, rev)
        revs = sorted(revs, key=key)
    W = {sl: w for sl, w in composite_weights(job)[0].items() if sl in qb}
    sls = [sl for sl in list(EVAL_SLICES) + list(DIAG_SLICES) if sl in qb]
    table = {rev: {sl: value(rev, sl) for sl in sls} for rev in revs}
    base = table.get(args.base) if args.base else None
    if args.base and base is None:
        print(f"=== --base {args.base}: not scored ==="); return False
    def comp(v):
        if any(v.get(sl) is None or v[sl] <= 0 for sl in W) or not W:
            return None
        tw = sum(W.values())
        return math.exp(sum(w / tw * math.log(v[sl]) for sl, w in W.items()))
    rel = lambda v: {sl: (v[sl] / base[sl] if v[sl] is not None and base and base.get(sl) else v[sl]) for sl in sls}
    shown = {rev: rel(v) if base else v for rev, v in table.items()}
    unit = f"ratio to {args.base}" if base else ("share of uncalibrated at the same rate" if base_revs else "absolute excess KLD")
    print(f"{unit}; composite: " + " + ".join(f"{w:.2f} {sl}" for sl, w in W.items()) + " (geometric)")
    revs = [r for r in revs if any(table[r][sl] is not None for sl in sls)]
    w0 = max(len(r) for r in revs + ["revision"])
    print(f"{'revision':{w0}s} {'share':>7s} " + " ".join(f"{(sl + '.s' + str(samples[sl]) if sl in samples else sl):>8s}" for sl in sls)
          + f" {'composite':>9s}")
    for rev in revs:
        v = shown[rev]
        c = comp(v)
        mark = "^" if rev in unmatched else "*" if rev in interpolated else " "
        cells = " ".join(f"{v[sl]:7.3f}{mark}" if v[sl] is not None else f"{'-':>8s}" for sl in sls)
        print(f"{rev:{w0}s} {share(rev):>7s} {cells} {c:9.3f}" if c is not None else f"{rev:{w0}s} {share(rev):>7s} {cells} {'-':>9s}")
    if interpolated:
        print("* no uncalibrated baseline at this rate: a share of the baseline log-interpolated at equal body bits")
    if unmatched:
        print("^ no uncalibrated baseline at this rate: absolute excess KLD, not comparable with the shares above")
    return True

def stamp():
    return time.strftime("%Y-%m-%d %H:%M:%S")

class Stamped:
    """stdout with a timestamp at the start of each of quant.py's own lines. Children's output is
    copied through .buffer (raw bytes, progress bars intact) and is not touched."""
    def __init__(self, stream):
        self._s, self._bol = stream, True
    def write(self, text):
        out = []
        for part in text.splitlines(keepends=True):
            if self._bol and part.strip():
                out.append(stamp() + " ")
            out.append(part)
            self._bol = part.endswith("\n")
        return self._s.write("".join(out))
    def __getattr__(self, name):
        return getattr(self._s, name)

# Children run in their own sessions, so the terminal's Ctrl-C reaches only us, and we pass it on: left to the
# terminal, the batch's worker threads (not daemons) outlived the interrupted main thread, counted each
# interrupted child as a failed attempt, and started its retry -- or the next task -- with nothing left to stop it.
_STOP = threading.Event()
_LIVE, _LIVE_LOCK = set(), threading.Lock()

def interrupt_on_sigterm():
    """SIGTERM raises KeyboardInterrupt in the main thread, as Ctrl-C does, so the same path stops the children.
    remote.py ends a stage by signalling its process group, and children run in their own sessions (run_logged), so
    they never saw it and were left running. SIGHUP is not taken: remote.py runs stages under nohup so that a dropped
    ssh session does not end one, and a handler here would override that.

    SIGINT is restored too. A command a shell backgrounds without job control -- `ssh host 'cmd &'`, which is how
    remote.py starts a stage -- starts with SIGINT ignored, and an ignored signal survives exec into every child:
    stop_children's SIGINT then reached nothing, and each level sat out its grace before SIGTERM (2026-11-20). A
    handler, unlike an ignore, resets to the default in a child, so everything started from here can be interrupted."""
    def interrupt(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, signal.default_int_handler)

def stop_children(grace=60):
    """No child starts from here on; each live one's process group gets SIGINT (what the terminal would have
    sent: it lets a nested quant.py stop its own children the same way), then SIGTERM, then SIGKILL, each
    stage only while anything in the group is left."""
    with _LIVE_LOCK:
        _STOP.set()
        procs = list(_LIVE)
    def alive(p):
        p.poll()                                 # reap the leader, so a dead group reads as gone
        try:
            os.killpg(p.pid, 0)
            return True
        except (ProcessLookupError, PermissionError):
            return False
    for sig, wait in ((signal.SIGINT, grace), (signal.SIGTERM, 15), (signal.SIGKILL, 5)):
        left = [p for p in procs if alive(p)]
        if not left:
            return
        print(f"=== interrupted: {signal.Signals(sig).name} to {len(left)} child process group(s) ===", flush=True)
        for p in left:
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                pass
        deadline = time.time() + wait
        while time.time() < deadline and any(alive(p) for p in left):
            time.sleep(0.2)

def run_logged(cmd, log_path, env=None, echo=True):
    """Run cmd, echoing its output to the terminal and appending it to log_path.

    convert.py's `!!` warnings (non-finite rows, Cholesky retries, fallbacks) and its
    per-layer error lines are the only record of how a conversion went; the checkpoint
    keeps none of it. Raw bytes are copied, so the converter's progress bars still render.
    """
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    sys.stdout.flush()  # our own === lines must reach the terminal before the child's output
    t0 = time.time()
    with open(log_path, "ab") as log:
        log.write(f"\n=== {stamp()} {' '.join(cmd)}\n".encode())
        log.flush()
        with _LIVE_LOCK:                         # checked and registered together: stop_children misses none
            if _STOP.is_set():
                return 130
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
                                    env=None if env is None else {**os.environ, **env})
            _LIVE.add(proc)
        # Deregistered only once it has exited: an interrupt arriving here (Ctrl-C, or SIGTERM through
        # interrupt_on_sigterm) unwinds through this frame before stop_children runs, and a `finally` that
        # dropped the child first left stop_children nothing to stop in single-threaded steps (2026-11-20)
        while chunk := os.read(proc.stdout.fileno(), 65536):
            if echo:
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
            log.write(chunk)
            log.flush()
        rc = proc.wait()
        with _LIVE_LOCK:
            _LIVE.discard(proc)
        dt = time.time() - t0
        took = f"{dt / 60:.1f} min" if dt >= 60 else f"{dt:.0f} s"
        log.write(f"\n=== {stamp()} exit {rc} after {took}\n".encode())
        return rc

def run_until(output, cmd, log_path, tries, env=None, cleanup=None, echo=True):
    """Run cmd until it has produced output, at most `tries` times."""
    for attempt in range(1, tries + 1):
        if os.path.exists(output):
            return True
        if _STOP.is_set():
            break
        if attempt > 1:
            print(f"=== ATTEMPT {attempt} of {tries} for {output} ===")
            if cleanup:
                cleanup()
        run_logged(cmd, log_path, env, echo)
    return os.path.exists(output)

def device_slots(spec):
    """-d for quantize/baseline/qbench: '0', or '0,1,2,3' for one job per GPU at a time; a device
    listed twice ('0,0,1,1') runs two jobs on it (conversions only: they leave the GPU idle
    through their CPU-bound stretches, and fit twice on a large card)."""
    return [d.strip() for d in str(spec).split(",") if d.strip()]

#: A GGUF arm is scored on one card when its file is at most this share of that card's free VRAM (per scorer sharing
#: it): llama.cpp's KV cache and compute buffers come on top and depend on the model and the trace's length, so the
#: share is a guess, and an arm that fails on one card is retried on all of them
GGUF_CARD_SHARE = 0.5

def gguf_gib(path):
    """A GGUF's size in GiB, every shard of a split one (-00001-of-0000N.gguf) counted."""
    m = re.match(r"(.*)-\d{5}-of-(\d{5})\.gguf$", path)
    files = [f"{m.group(1)}-{i:05d}-of-{m.group(2)}.gguf" for i in range(1, int(m.group(2)) + 1)] if m else [path]
    return sum(os.path.getsize(f) for f in files if os.path.isfile(f)) / 2**30

def gpu_free_gib():
    """{nvidia-smi index: free GiB} now, or {} where it cannot be read."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True, env={**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
        return {int(i): int(m) / 1024 for i, m in (l.split(",") for l in out.stdout.strip().splitlines())}
    except (OSError, ValueError, subprocess.CalledProcessError):
        return {}

def gpu_env(slot):
    """Each job sees only its own GPU, as device 0 -- one device per process, so nothing here
    runs a multi-GPU torch context (pytorch#196258 aside, there is nothing to share). A GGUF part
    passes several ("0,1"): llama.cpp splits across them, while torch keeps to device 0. PCI order, so
    the indices are nvidia-smi's."""
    return {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": slot}

# A failed job in a scheduled batch (quantize, baseline, qbench parts) does not stop the batch: the rest
# run, and the exit code reports the failures at the end. This line goes out the moment one fails, in a
# fixed form nothing else prints, so a driver polling the output can tell its user straight away.
JOB_FAILED = "!!! JOB FAILED:"

def job_failed_line(what, name, slot, t0):
    import time
    return f"{JOB_FAILED} {what} {name} on gpu {slot} after {(time.time() - t0) / 60:.0f} min; the remaining jobs continue"

def run_jobs(tasks, slots, what):
    """tasks: [(name, fn(slot, echo) -> ok)]. One slot: in order, the child's output echoed as
    before. More: the tasks are dealt to GPUs up front in proportion to each GPU's slots (a device
    listed twice runs two at a time), and each GPU works through its own share at its own
    concurrency. Not a shared queue of free slots: with one, the last tasks go to whichever slots
    free first, so six rungs on '0,1,0,1' could end with two on one card and the other idle (a
    gemma-4-12b ladder, 2026-10-23); dealt up front, each card runs two then one. No stealing
    either, which would bring the same tail back. Children's output goes to their logs only (four
    interleaved progress bars read as noise), with a line per start and finish. Every task runs,
    whatever fails (each failure announced at once with JOB_FAILED); returns the names that failed.
    QUANT_LOG_ONLY=1 takes the second path with one slot too: for an orchestrator running several
    quant.py commands side by side (probe.py), so they all report alike rather than one echoing."""
    import threading, time
    if len(slots) == 1 and os.environ.get("QUANT_LOG_ONLY") != "1":
        failed = []
        for name, fn in tasks:
            t0 = time.time()
            if not fn(slots[0], True):
                failed.append(name)
                print(job_failed_line(what, name, slots[0], t0), flush=True)
        return failed
    from collections import Counter
    width = Counter(slots)                       # concurrency per GPU
    gpus = list(dict.fromkeys(slots))
    share = {g: [] for g in gpus}
    for task in tasks:                           # deal: the GPU with the fewest tasks per slot so far
        g = min(gpus, key=lambda g: (len(share[g]) / width[g], gpus.index(g)))
        share[g].append(task)
    failed, lock = [], threading.Lock()
    def say(line):                       # whole lines: print() writes text and newline separately
        with lock:
            sys.stdout.write(line + "\n"); sys.stdout.flush()
    def run(slot, task):
        name, fn = task
        t0 = time.time()
        say(f"=== [gpu {slot}] {what} {name} started ===")
        ok = False
        try:
            ok = fn(slot, False)
        except Exception as e:
            say(f"=== [gpu {slot}] {what} {name}: {type(e).__name__}: {e} ===")
        say(f"=== [gpu {slot}] {what} {name} {'done' if ok else 'FAILED'} after {(time.time() - t0) / 60:.0f} min ===")
        if not ok:
            say(job_failed_line(what, name, slot, t0))
            with lock:
                failed.append(name)
    def lane(g, items):                          # one of this GPU's slots: take its next task in turn
        while True:
            with lock:
                if not items or _STOP.is_set():
                    return
                task = items.pop(0)
            run(g, task)
    threads = [threading.Thread(target=lane, args=(g, share[g])) for g in gpus for _ in range(width[g])]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return failed

def report_failures(failed, what, logs):
    """logs: name -> log path; prints each failure's log tail (parallel jobs did not echo)."""
    for name in failed:
        print(f"=== {what} {name} FAILED; end of {logs[name]}: ===")
        try:
            with open(logs[name], "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 4000))
                tail = f.read().decode(errors="replace").replace("\r", "\n")
            print("\n".join(l for l in tail.split("\n") if l.strip())[-2000:])
        except OSError:
            pass
    return not failed

SAMPLING_DIR = os.path.join(HERE, "sampling")

#: Sampling keys a published generation_config.json carries (all of them read by vLLM's server defaults)
GC_SAMPLING_KEYS = ("temperature", "top_k", "top_p", "min_p", "presence_penalty", "frequency_penalty",
                    "repetition_penalty")


def served_embedding(path):
    """qbench options that score an EXL3 checkpoint's embedding as vLLM serves it. A dense embedding is
    encoded to blockq on load by default, so scoring it at BF16 credited every dense checkpoint (ours,
    references and baselines alike) with an embedding nobody serving through the plugin gets, while a
    checkpoint storing a quantized one was scored as stored. A hidden size blockq cannot divide stays
    dense, as the plugin falls back to it."""
    if embedding_stored_quantized(path):
        return {}
    try:
        with open(os.path.join(path, "config.json")) as f:
            cfg = json.load(f)
        hidden = (cfg.get("text_config") or cfg)["hidden_size"]
    except (OSError, KeyError, ValueError):
        return {}
    if hidden % 32:
        return {}
    return { "options": { "embed_quant": { "bits": 4, "granularity": "blockq:32" } } }

def embedding_stored_quantized(path):
    """Whether a checkpoint stores its token embedding quantized (exllamav3's trellis or the plugin's bq_*), by tensor name."""
    import struct
    for f in globmod.glob(os.path.join(path, "*.safetensors")):
        with open(f, "rb") as fh:
            header = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
        if any(k.endswith((".embed_tokens.trellis", ".embed_tokens.bq_q")) for k in header):
            return True
    return False

def published_generation_config(job):
    """(generation_config.json to publish with each revision, record for the card), or (None, None).
    From the checked-in sampling profile's catch-all mode (its rule without a slice): the base model card's
    stated recommendation for general use, which several models give only in prose -- shipping no
    generation_config.json, so servers fall back to temperature 1.0 untruncated, or one holding the
    benchmark-reproduction settings instead. Only the sampling keys are set; the base model's other keys
    (token ids, ...) are kept. The card states what was added or changed and from where."""
    prof = os.path.join(SAMPLING_DIR, job.base_repo.replace("/", "__") + ".json")
    if not os.path.isfile(prof):
        return None, None
    with open(prof) as f:
        p = json.load(f)
    # Only on the profile's explicit word. Its rules say how eval traces are sampled, and the catch-all there is a
    # fallback (a thinking model's non-thinking requests), not the model's default: reading it as one replaced
    # Qwen3.8-27B's thinking defaults with its instruct set. The base model's choice stands unless the profile names
    # a mode to publish and why: no generation_config.json at all, or defaults matching nothing its card recommends.
    publish = p.get("publish")
    if not publish:
        return None, None
    mode_name = publish["mode"]
    mode = {k: v for k, v in p["modes"][mode_name].items() if k in GC_SAMPLING_KEYS}
    base = None
    rev = job.base_revision(record=False)
    if HfApi().file_exists(job.base_repo, "generation_config.json", revision=rev):
        with open(hf_hub_download(job.base_repo, "generation_config.json", revision=rev)) as f:
            base = json.load(f)
    if base is None:
        action, prior, gc = "added", {}, {**mode, "do_sample": True}
    else:
        changed = [k for k in mode if base.get(k) != mode[k]]
        if not changed:
            return base, {"action": "unchanged", "mode": mode_name, "source": p["source"], "values": mode, "prior": {}, "why": publish["why"]}
        action, prior, gc = "modified", {k: base.get(k) for k in changed}, {**base, **mode, "do_sample": True}
    return gc, {"action": action, "mode": mode_name, "source": p["source"], "values": mode, "prior": prior, "why": publish["why"]}

def recipe_floor_args(meas):
    """sc_optimize --floor_fit for a MoE measurement (grouped expert targets carry "members"): routing
    flips put a KL floor under every perturbation, which on Qwen3.6-35B-A3B was ~70% of the top level's
    KL, nearly equal for every tensor, so unfitted sensitivities come out flat. Dense models keep the
    plain fit; their floor is ~0.1% and the fit would only reshuffle on two-point noise."""
    with open(meas) as f:
        moe = any("members" in r for r in json.load(f)["results"])
    return ["-ff"] if moe else []

def resolve_sampling_profile(job, args, path):
    """The sampling profile every trace is generated with, written to _traces/sampling.json:
    an explicit --sampling-profile; else a checked-in quantization/sampling/<org>__<model>.json
    (per-mode recommendations, which live only in model-card prose); else one mode from the
    base model's generation_config.json. With none of those, refuse rather than fall back to
    exllamav3's default, which is no model's recommendation -- unless asked for explicitly."""
    out = os.path.join(job.traces, "sampling.json")
    if args.sampling_profile == "exllamav3-default":
        return None
    src = args.sampling_profile or os.path.join(SAMPLING_DIR, job.base_repo.replace("/", "__") + ".json")
    if os.path.isfile(src):
        shutil.copyfile(src, out)          # contents only: some volumes refuse chmod/utime
        return out
    if args.sampling_profile:
        raise FileNotFoundError(src)
    gc = os.path.join(path, "generation_config.json")
    keys = ("temperature", "top_k", "top_p", "min_p", "repetition_penalty")
    if os.path.isfile(gc):
        with open(gc) as f:
            g = json.load(f)
        mode = {k: g[k] for k in keys if k in g}
        if mode:
            with open(out, "w") as f:
                json.dump({"source": f"{job.base_repo} generation_config.json", "modes": {"default": mode},
                           "rules": [{"mode": "default"}]}, f, indent=1)
            return out
    raise SystemExit(f"=== no sampling profile for {job.base_repo}: no {src}, and the base model ships no "
                     f"generation_config.json with sampling values. Write a profile from its model card, "
                     f"or pass --sampling-profile exllamav3-default to use exllamav3's default ===")

def trace_setup(job, args):
    """(base path, sampling args, tries) shared by both trace commands, or None to stop."""
    if not has_chat_template(job):
        print(f"=== {job.base_repo} has no chat template: conversational traces do not apply; "
              f"quantize with --calibration default ===")
        return None
    path = job.base_snapshot()
    os.makedirs(job.traces, exist_ok=True)
    profile = resolve_sampling_profile(job, args, path)
    print(f"=== sampling: {profile or 'exllamav3 default (explicitly requested)'} ===")
    return path, (["--sampling_profile", profile] if profile else []), args.retries + 1

def generator_env(args):
    """-d: the GPUs a trace command generates on (default: all visible)"""
    return None if args.device is None else {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": args.device}

def do_recall_slice(job, args):
    """The model's recall slice (eval/recall_select.py): the pool's questions its reference clearly knows, chosen by one
    reference pass, so that a model too thin for the metric is refused before any arm is scored. Each step is skipped
    when its output exists, and the reference's logits stay cached for `qbench --slices recall`."""
    x = args.exllamav3dir
    chosen = job.eval_trace(RECALL_SLICE)
    if os.path.isfile(chosen):
        # Like every other target's output: a reselection (other --min-p or --min-questions) is a deliberate rm
        print(f"=== recall slice {chosen}: present, kept ===")
        return True
    path = job.base_snapshot()
    pool = job.eval_trace(RECALL_POOL)
    os.makedirs(os.path.dirname(pool), exist_ok=True)
    if not os.path.isfile(pool):
        facts = os.path.join(x, "eval", "recall_data", "wikidata_facts.jsonl")
        if run_logged([ "python3", os.path.join(x, "eval", "recall_trace.py"), "-m", path, "-o", pool, "--facts", facts, "--popqa" ],
                      job.log("recall-pool"), None, True):
            print("=== recall pool failed ==="); return False
    results = os.path.join(job.main, f"qb_{RECALL_POOL}.json")
    if not os.path.isfile(results):
        os.makedirs(job.main, exist_ok=True)
        yml = os.path.join(job.main, f"qbench-{RECALL_POOL}.yaml")
        with open(yml, "w") as f:
            yaml.safe_dump(qbench_project(job, args, RECALL_POOL, [], results=results), f, sort_keys=False)
        if run_logged([ "python3", os.path.join(x, "eval", "qbench.py"), os.path.abspath(yml), "-d", args.device.split(",")[0] ],
                      job.log("recall-reference"), None, True) or not os.path.isfile(results):
            print("=== recall reference pass failed ==="); return False
    rc = run_logged([ "python3", os.path.join(x, "eval", "recall_select.py"), "-t", pool, "-r", results, "-o", chosen,
                      "--min_p", str(args.min_p), "--min_questions", str(args.min_questions) ] +
                    ([ "--allow_thin" ] if args.allow_thin else []), job.log("recall-select"), None, True)
    return rc == 0


def do_eval_traces(job, args):
    """The bf16-generated eval traces the card's composite is scored on. Holds the reference model
    (bf16, or its FP8 release via vLLM) and nothing this job builds, so it can run on its own on a
    box sized for that model. Each step is skipped when its output exists."""
    setup = trace_setup(job, args)
    if setup is None:
        return False
    path, sampling, tries = setup
    ctx_trace = os.path.join(args.exllamav3dir, "ctx_trace.py")
    # bf16 may need every visible GPU; a layer split on stock torch <= 2.14.1 is exposed to
    # pytorch#196258 (docs/upstream.md "PyTorch"), which the local library rebuild fixes
    check = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "torch-c10cuda-fix.sh")
    if args.backend != "openai" and subprocess.call([check, "--check"]):
        print("!! torch is not patched for pytorch#196258; a multi-GPU bf16 run may fault (fork free_mem() covers load)")
    eval_path, eval_backend = trace_generator(job, args)
    eval_desc = generator_named(args) + (" via vLLM" if args.backend == "vllm" else "")
    for sl, (n, _) in EVAL_SLICES.items():
        print(f"=== eval trace ({sl}, {n} conversations, {eval_desc}) -> {job.eval_trace(sl)} ===")
        if not run_until(job.eval_trace(sl),
                         [ "python3", "-u", ctx_trace, "-m", eval_path, "-cs", "65536",
                           "-o", os.path.join(job.traces, "eval"), "--docs", "eval",
                           "--slices", sl, "-n", str(n), "--seed", str(EVAL_SEED) ] + sampling + eval_backend,
                         job.log(f"traces-eval-{sl}"), tries, env=generator_env(args)):
            print(f"=== eval trace {sl} FAILED ==="); return False

    print(f"=== diagnostic eval traces ({', '.join(DIAG_SLICES)}, {DIAG_N} each, {eval_desc}) ===")
    if not run_until(job.eval_trace(list(DIAG_SLICES)[-1]),
                     [ "python3", "-u", ctx_trace, "-m", eval_path, "-cs", "65536",
                       "-o", os.path.join(job.traces, "eval"), "--docs", "eval",
                       "--slices", ",".join(DIAG_SLICES), "-n", str(DIAG_N), "--seed", str(EVAL_SEED),
                       "--code_glob", CODE_DOCS, "--self_from", EVAL_SELF_PROMPTS ] + sampling + eval_backend,
                     job.log("traces-eval-diag"), tries, env=generator_env(args)):
        print("=== diagnostic eval traces FAILED ==="); return False
    return True

# Which generator wrote the calibration trace, as `quantize` records it per revision
CAL_GENERATOR_FILE = "cal_generator.json"

def cal_generator_named(job):
    """How the calibration trace's generator is described in a revision's calibration.json. Traces
    from before `cal-traces --generator` recorded nothing and were all the uncalibrated 8bpw."""
    f = os.path.join(job.traces, CAL_GENERATOR_FILE)
    if os.path.isfile(f):
        with open(f) as fh:
            return json.load(fh)["generator"]
    return "uncalibrated 8bpw of the base model"

def do_cal_traces(job, args):
    """The conversational calibration trace. --generator uncalibrated writes it with the uncalibrated
    8bpw EXL3 (built here if `baseline` has not), the stand-in for a bf16 that cannot run where the
    ladder is built; --generator bf16 writes it with the eval traces' own generator and engine, where
    that model fits, which needs no quant of this job at all. Needs the eval traces: its agent slice
    keeps out every repository the eval swe slice uses."""
    setup = trace_setup(job, args)
    if setup is None:
        return False
    path, sampling, tries = setup
    if not os.path.isfile(job.eval_trace("swe")):
        print(f"=== no eval swe trace at {job.eval_trace('swe')}: run `eval-traces` first (the calibration "
              f"keeps out its repositories) ==="); return False
    ctx_trace = os.path.join(args.exllamav3dir, "ctx_trace.py")
    if args.uncalibrated and args.backend == "openai":
        print("=== --uncalibrated generates with a local 8bpw stand-in; it does not take --backend openai ==="); return False
    if not args.uncalibrated:
        gen, cal_backend = trace_generator(job, args)
        env = generator_env(args)
        named = generator_named(args)
    else:
        # -d may list several GPUs for the calibration trace (a large generator autosplits over them);
        # the generator's conversion is single-GPU and sees only the first
        slots = device_slots(args.device or "0")
        env = gpu_env(",".join(slots))
        gen = job.generator
        if not os.path.isfile(os.path.join(gen, "quantization_config.json")):
            # Normally made by `baseline` alongside the uncalibrated ladder (the same kind of job, so it
            # spreads over GPUs with them); built here when traces are wanted without baselines
            print("=== calibration generator missing (normally made by `baseline`): building it ===")
            if not build_generator(job, args, path, gpu_env(slots[0])):
                print("=== calibration generator FAILED ==="); return False
        # vLLM serves it through vllm-exl3-plugin; EXL3 does not split every geometry over TP>1 (Qwen3-0.6B at TP=2
        # fails), where '{"tensor_parallel_size": 1}' in --vllm-args runs it on one GPU
        cal_backend = generator_backend(args)
        named = "uncalibrated 8bpw of the base model"
    print(f"=== calibration trace ({named}) -> {job.cal_data} ===")
    if not run_until(job.cal_data,
                     [ "python3", "-u", ctx_trace, "-m", gen, "-cs", "65536",
                       "-o", os.path.join(job.traces, "cal"), "--docs", "cal", "--cal_out", job.cal_data,
                       "--shares", json.dumps(CAL_SHARES), "--doc_kinds", CAL_DOC_KINDS,
                       "-tv", CAL_TEMPLATE_VARS, "--max_new_tokens", str(CAL_MAX_NEW_TOKENS),
                       "--exclude_self", EVAL_SELF_PROMPTS, "--exclude_swe_from", job.eval_trace("swe") ] + sampling + cal_backend,
                     job.log("traces-cal"), tries, env=env):
        print("=== calibration trace FAILED ==="); return False
    with open(os.path.join(job.traces, CAL_GENERATOR_FILE), "w") as f:
        json.dump({"generator": named}, f, indent=1)
    decontaminate_self(job)
    return True

def decontaminate_self(job):
    """Drop own-voice eval rows whose prompt the calibration trace also used. Calibration excludes
    the held-out prompts now, but a trace built before that (Ornith-1.5-9B, 2026-10-02) did not."""
    cal_trace = os.path.join(job.traces, "cal_cal.json")
    if not (os.path.isfile(cal_trace) and os.path.isfile(job.eval_trace("self"))):
        return
    with open(cal_trace) as f:
        used = {r.get("conversation") for r in json.load(f)["rows"] if r.get("slice") == "self"}
    with open(job.eval_trace("self")) as f:
        trace = json.load(f)
    overlap = sorted({r["conversation"] for r in trace["rows"]} & used)
    if not overlap:
        return
    trace["rows"] = [r for r in trace["rows"] if r["conversation"] not in used]
    trace["meta"]["dropped_calibration_overlap"] = overlap
    trace["meta"]["rows"] = len(trace["rows"])
    with open(job.eval_trace("self"), "w") as f:
        json.dump(trace, f)
    print(f"!! own-voice eval: dropped prompts {overlap}, which the calibration trace also used")

# Uncalibrated conversions are stable artifacts for a model *and converter*: a baseline from an
# older converter is a different converter's draw, and every card ratio against it would mix the
# converter change into the calibration comparison. Each records the converter that made it: git's
# tree hashes of exllamav3/ and convert.py (not the commit, which also moves for eval-only changes)
CONVERTER_FILE = "converter.json"

def converter_id(xdir):
    """The converter in exllamav3dir: {'tree', 'commit', 'dirty'}; tree None when not knowable."""
    def git(*a):
        return subprocess.check_output(["git", "-C", xdir, *a], text=True, stderr=subprocess.DEVNULL).strip()
    try:
        trees = git("rev-parse", "HEAD:exllamav3", "HEAD:convert.py").split()
        dirty = bool(git("status", "--porcelain", "--", "exllamav3", "convert.py"))
        return {"tree": None if dirty else ":".join(trees), "commit": git("rev-parse", "HEAD"), "dirty": dirty}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"tree": None, "commit": None, "dirty": None}

def record_converter(out, args):
    with open(os.path.join(out, CONVERTER_FILE), "w") as f:
        json.dump({**converter_id(args.exllamav3dir), "recorded": stamp()}, f, indent=1)

def converter_mismatches(paths, args):
    """{path: why} for uncalibrated conversions not provably from the current converter."""
    cur = converter_id(args.exllamav3dir)
    out = {}
    for p in paths:
        try:
            with open(os.path.join(p, CONVERTER_FILE)) as f:
                rec = json.load(f)
        except FileNotFoundError:
            rec = {"tree": None}
        if cur["tree"] is None:
            out[p] = "the current converter has uncommitted changes" if cur["dirty"] else "the current converter is not a git checkout"
        elif rec.get("tree") is None:
            out[p] = "made by an unrecorded or modified converter"
        elif rec["tree"] != cur["tree"]:
            how = "adopted under" if rec.get("adopted") else "made by"
            out[p] = f"{how} converter {(rec.get('commit') or '?')[:10]}, current {cur['commit'][:10]}"
    return out

def adopt_converter(paths, args):
    """Record the current converter on conversions that carry no record, after a human has checked
    that the converter has not changed since they were made (e.g. the fork's history under
    exllamav3/ and convert.py). One recorded decision instead of an override passed on every run,
    which would teach the flag and dilute the refusal. A record that names another converter is a
    true record of a different converter: it is replaced only with --reviewed, the person's account
    of the diff between the two (e.g. "4bff9eb..0705af6: MoE calibration switches and the tie flag,
    neither reaches this dense model"), and the old record is kept inside the new one."""
    cur = converter_id(args.exllamav3dir)
    if cur["tree"] is None:
        print("=== cannot adopt: the current converter has uncommitted changes or is not a git checkout ==="); return False
    for p in paths:
        try:
            with open(os.path.join(p, CONVERTER_FILE)) as f:
                rec = json.load(f)
        except FileNotFoundError:
            rec = {"tree": None}
        if rec.get("tree") == cur["tree"]:
            print(f"=== {p}: already recorded under the current converter ==="); continue
        if rec.get("tree") is not None and not args.reviewed:
            print(f"=== {p}: recorded under converter {(rec.get('commit') or '?')[:10]}; not adopted. Rebuild it, or "
                  f"review the converter's diff since then and pass --reviewed with what you found ===")
            continue
        if rec.get("tree") is None:
            entry = {"note": "adopted: made before converters were recorded, judged by a person to be from this "
                             "converter; not verified by a build"}
        else:
            entry = {"note": "adopted across a converter change, judged by a person to produce the same output for "
                             "this model; not verified by a build", "reviewed": args.reviewed, "previous": rec}
        with open(os.path.join(p, CONVERTER_FILE), "w") as f:
            json.dump({**cur, "adopted": True, "recorded": stamp(), **entry}, f, indent=1)
        print(f"=== {p}: adopted under converter {cur['commit'][:10]}"
              + (f" (was {(rec.get('commit') or '?')[:10]}; reviewed: {args.reviewed})" if rec.get("tree") else "") + " ===")
    return True

def refuse_converter_mismatch(paths, args, what):
    bad = converter_mismatches(paths, args)
    if not bad:
        return False
    for p, why in bad.items():
        print(f"!! {what} {p}: {why}")
    if args.allow_converter_mismatch:
        print(f"!! --allow-converter-mismatch: using them anyway")
        return False
    print(f"=== {what}: not from the current converter, so comparisons against them would include the "
          f"converter change; rebuild them (delete the directories) or pass --allow-converter-mismatch ===")
    return True

def build_generator(job, args, path, env, echo=True):
    """The calibration generator: an uncalibrated 8bpw conversion of the base model."""
    work = os.path.join(job.traces, "_work-gen")
    os.makedirs(job.traces, exist_ok=True)
    existed = os.path.isfile(os.path.join(job.generator, "quantization_config.json"))
    if echo:
        print(f"=== calibration generator: uncalibrated 8bpw -> {job.generator} ===")
    ok = run_until(os.path.join(job.generator, "quantization_config.json"),
                   [ "python3", os.path.join(args.exllamav3dir, "convert.py"),
                     "-b", "8", "-hb", "8", "-vb", "16", "--uncalibrated", *SCALED_HESSIAN_ARGS,
                     "-i", path, "-w", work, "-o", job.generator, "-d", "0" ],
                   job.log("traces-gen"), args.retries + 1, env=env,
                   cleanup=lambda: shutil.rmtree(work, ignore_errors=True), echo=echo)   # uncalibrated jobs cannot resume
    shutil.rmtree(work, ignore_errors=True)
    if ok and not existed:      # only what this run built: never stamp an older conversion as current
        record_converter(job.generator, args)
    return ok

#: What a rung's conversion was started with, beside convert.py's own args.json in its work directory
INTENT_FILE = "quant_intent.json"

def conversion_intent(recipe, bits, headbits, hq, hess, out_scales, embed_bits):
    """The settings that make a rung what it is, as compared before a resume. A work directory resumes with only -w -r,
    so convert.py finishes whatever it was started with: the LFM2.5-8B-A1B probe's draws were started as recipe rungs
    under the old probe layout, resumed after it changed to uniform bits, and finished as recipe rungs that every arm
    was then measured against (2026-11-20)."""
    if recipe:
        return {"recipe": True, "hessians": hess or None, "out_scales": out_scales, "embed_bits": int(embed_bits)}
    return {"recipe": False, "bits": float(bits), "head_bits": float(headbits), "hq": int(hq),
            "hessians": hess or None, "out_scales": out_scales, "embed_bits": int(embed_bits)}

def started_intent(workdir):
    """conversion_intent of a work directory: recorded at its start, or for one started before that was recorded, read
    back from convert.py's args.json (only the fields it holds)."""
    rec = os.path.join(workdir, INTENT_FILE)
    if os.path.isfile(rec):
        return json.load(open(rec))
    try:
        a = json.load(open(os.path.join(workdir, "args.json")))
    except (OSError, ValueError):
        return {}
    out = {"recipe": bool(a.get("recipe")), "hessians": a.get("hessians") or None}
    if not a.get("recipe"):
        for k, cast in (("bits", float), ("head_bits", float), ("hq", int)):
            if a.get(k) is not None:
                out[k] = cast(a[k])
    if a.get("out_scales"):
        out["out_scales"] = a["out_scales"]
    if a.get("embed_bits") is not None:
        out["embed_bits"] = int(a["embed_bits"])
    return out

def intent_mismatch(workdir, intent):
    """{setting: (started with, wanted now)} where a work directory's start differs from `intent`."""
    started = started_intent(workdir)
    return {k: (started.get(k), v) for k, v in intent.items() if k in started and started[k] != v}

def bit_specs(spec, suffix=None):
    """'2:5,3:5,4' -> [(rev, bits, headbits)]; a suffix is appended to every revision name"""
    out = []
    for b in spec.split(','):
        tb = b.split(':')
        bits, headbits = tb[0], (tb[1] if len(tb) > 1 else "6")
        out.append((f"{float(bits):0.2f}bpw" + (f"-H{int(headbits)}" if len(tb) > 1 else "") + (f"-{suffix}" if suffix else ""),
                    bits, headbits))
    return out

def do_baseline(job, args):
    """The uncalibrated sweep that card section 2 measures every ladder against: the same bit
    rates as `quantize`, converted with --uncalibrated (no calibration of any kind, so it favors
    no ladder), into <model>-exl3/_baseline; and with --generator, the uncalibrated 8bpw that
    `traces --generator uncalibrated` writes calibration with (off by default: traces default to the
    bf16 model, and build the 8bpw themselves when asked for it). One task pool, spread over -d. A rung or
    generator already present (made earlier, or brought by `fetch --uncalibrated`) is kept if the
    current converter made it. Uncalibrated jobs cannot resume; a failed one restarts."""
    path = job.base_snapshot()
    specs = bit_specs(args.bits)
    present = [os.path.join(job.baseline, rev) for rev, _, _ in specs
               if os.path.isfile(os.path.join(job.baseline, rev, "quantization_config.json"))]
    if args.adopt_converter:
        gen = [job.generator] if os.path.isfile(os.path.join(job.generator, "quantization_config.json")) else []
        if not adopt_converter(present + gen, args):
            return False
    if refuse_converter_mismatch(present, args, "baseline"):
        return False
    # A baseline must differ from its rung only in calibration. Until 2026-11-11 baselines were converted without
    # -eb, so they kept a bf16 embedding while every calibrated rung had the trellis one, and "calibration over
    # baseline" also measured the embedding (Qwen3.6-35B-A3B pilot; the published 9B and 27B cards carry it).
    stale = {}
    for rev, bits, _ in specs:
        out = os.path.join(job.baseline, rev)
        if os.path.isfile(os.path.join(out, "quantization_config.json")):
            have, want = embed_bits_of(out), embed_bits_for(bits, args.embed_bits)
            if have != want:
                stale[out] = (have, want)
    if stale and not args.replace_mismatched:
        for out, (have, want) in stale.items():
            print(f"!! baseline {os.path.basename(out)}: embedding K={have}, the ladder's is K={want}")
        print("=== BASELINE refused: rebuild those rungs with --replace-mismatched (each moves aside to "
              "<rung>.eb<K>, nothing is deleted) ===")
        return False
    for out, (have, _) in stale.items():
        aside = f"{out}.eb{have}"
        shutil.move(out, aside)
        print(f"=== baseline {os.path.basename(out)}: embedding K={have} moved aside to {os.path.basename(aside)}; rebuilding ===")
    gen_wanted = args.generator and has_chat_template(job)
    if gen_wanted and os.path.isfile(os.path.join(job.generator, "quantization_config.json")):
        for p, why in converter_mismatches([job.generator], args).items():
            # traces only; no comparison runs against it, so a note rather than a refusal
            print(f"!! calibration generator {p}: {why} (kept: it writes calibration text, not a comparison)")
    def task(rev, bits, headbits):
        def run(slot, echo):
            out = os.path.join(job.baseline, rev); work = os.path.join(job.baseline, f"_work-{rev}")
            existed = os.path.isfile(os.path.join(out, "quantization_config.json"))
            if echo:
                print(f"=== BASELINE {rev} (uncalibrated) ===")
            ok = run_until(os.path.join(out, "quantization_config.json"),
                           [ "python3", os.path.join(args.exllamav3dir, "convert.py"), "--uncalibrated",
                             "-hq", "-b", bits, "-hb", headbits, "-vb", "16", "--out_scales", OUT_SCALES, *SCALED_HESSIAN_ARGS,
                             "-eb", str(embed_bits_for(bits, args.embed_bits)),
                             *([] if HALF_STEPS else ["--no_half_steps"]),
                             "-i", path, "-w", work, "-o", out, "-d", "0" ],
                           job.log(f"baseline-{rev}"), args.retries + 1, env=gpu_env(slot),
                           cleanup=lambda: shutil.rmtree(work, ignore_errors=True), echo=echo)
            if ok:
                shutil.rmtree(work, ignore_errors=True)
                if not existed:     # only what this run built: never stamp an older rung as current
                    record_converter(out, args)
            return ok
        return rev, run
    def gen_task():
        def run(slot, echo):
            return build_generator(job, args, path, gpu_env(slot), echo)
        return "generator", run
    tasks = ([gen_task()] if gen_wanted else []) + [task(*sp) for sp in specs]   # biggest first
    failed = run_jobs(tasks, device_slots(args.device), "BASELINE")
    return report_failures(failed, "BASELINE", {**{rev: job.log(f"baseline-{rev}") for rev, _, _ in specs},
                                                "generator": job.log("traces-gen")})

# A per-tensor bit recipe (sc_measure -> sc_optimize) beats uniform bits at equal size by 5-16%,
# and what it is measured on decides where: our mix's own-voice rows protect chat, the whole mix
# protects agent work, and on a hybrid 9B the two trade hard (docs/qbench.md "The SC recipe clears
# the bar on the conversational eval"). Two ends are measured once; quantize blends them.
# Measured per content category, at the finest grain the calibration trace labels: own voice,
# documents by kind in a user turn and as tool results, tool loops, raw web text, random tokens.
# sc_measure scores every row independently and perturbs by (tensor, level) seed with Hessians from
# fixed rows, so per-category runs are an exact partition of one big measurement: any grouping or
# weighting is arithmetic afterwards, and a run can be chunked to bound memory.
# Default: own voice only, all a recipe at the default share uses. On Qwen3-0.6B, Ornith-1.5-9B and
# Qwen3.8-27B an own-voice recipe was best or near-best everywhere; mixes helped only the 9B's agent
# slices and cost the 27B badly (docs/qbench.md). Other categories (--rows) are for exploring
MEASURE_ROWS = {"self": 20, "ctx_user:*": 0, "ctx_tool:*": 0, "loop": 0, "raw": 0, "random": 0}
MEASURE_CHUNK = 20         # rows per sc_measure run: its boundary cache grows with rows
MEASURE_H_ROWS = 64        # Hessian-capture rows, the same in every run: the calibration's first
OWNVOICE_SHARE = 1.0       # unconditional: see MEASURE_ROWS
# exllamav3 1.6.4 changed four defaults that move every dense recipe or conversion. Three stay pinned to
# the pre-1.6.4 behaviour until each is measured as its own arm (TODO exl3-1.6.4-defaults); half steps
# were measured and adopted (HALF_STEPS, RECIPE_K_STEP):
MEASURE_GROUPS = "experts"   # sc_measure -g: a MoE layer's routed experts are one target (a per-expert
                             # measurement is impractical); dense tensors stay individually measured, so
                             # their keys and seeds match every earlier measurement chunk (upstream: all)
RECIPE_TIES = "k_proj+v_proj,gate_proj+up_proj"   # sc_optimize -tie (upstream adds q_proj and GDN qkv+z)
EMBED_BITS_AT_5 = 5, 5.0     # convert.py --embed_bits: a trellis embedding at this depth from this body rate up,
EMBED_BITS_BASE = 4          # and at this one below it; the 9B's table costs excess KL 1.26x at 5.00 at K=4, 1.03x at K=5
OUT_SCALES = "always"        # convert.py --out_scales (upstream: auto, off for some gate/up projections)
SCALED_HESSIAN = False       # convert.py --scaled_hessian: upstream turned it on by default after 1.6.7 (and the LDLQ
                             # diagonal floor, b3356e85, only acts under it); pinned off until measured as its own arm
SCALED_HESSIAN_ARGS = [] if SCALED_HESSIAN else ["--no-scaled_hessian"]
HALF_STEPS = True            # convert.py's 1.5/2.5/3.5 steps below 4 bpw, as upstream: -b 3.5 is a native 3.5,
                             # so the half-rung baselines are what a plain conversion now gives; False passes
                             # --no_half_steps, the pre-1.6.4 whole-bit mix. Integer rungs unchanged (-b 3 -hq
                             # on Qwen3-0.6B is byte-identical either way)
RECIPE_K_STEP = 0.5          # sc_optimize -ks: half-bit steps below 4 bpw (whole above). At equal size, against
                             # the integer recipe: Qwen3-0.6B 3.5 bpw -6..-8% wild, -10% swe (two seeds), 2.5 bpw
                             # -8% / -12%; Ornith-1.5-9B 3.5 bpw -6% / -4% (docs/calibration.md)

def row_labels(job, ids, k=32):
    """Each calibration row's content category, by matching its opening tokens against the
    calibration trace's conversations (raw web text and random tokens are not in the trace)."""
    with open(os.path.join(job.traces, "cal_cal.json")) as f:
        rows = json.load(f)["rows"]
    idx = {}
    for r in rows:
        seq = r["input_ids"] + r["response_ids"]
        for i in range(len(seq) - k + 1):
            idx.setdefault(hash(tuple(seq[i:i + k])), set()).add(r.get("slice") or "?")
    out = []
    for row in ids:
        hit = idx.get(hash(tuple(row[:k].tolist())))
        out.append("/".join(sorted(hit)) if hit else ("random" if row.float().std() > 0.25 * row.max() else "raw"))
    return out

def exl3_calibration_data(args):
    """exllamav3's conversion/calibration_data.py, loaded by path: the row packer the calibration file was
    made with, without importing the exllamav3 package (which loads its CUDA extension)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "exl3_calibration_data", os.path.join(args.exllamav3dir, "exllamav3", "conversion", "calibration_data.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def trace_bos_id(path, rows):
    """The BOS id to open every packed row with, or None: the tokenizer's BOS when the chat template
    starts every trace conversation with it (gemma), none when it emits none (Qwen)."""
    from transformers import AutoTokenizer
    bos = AutoTokenizer.from_pretrained(path).bos_token_id
    return bos if bos is not None and rows and all(r["input_ids"][:1] == [bos] for r in rows) else None

def measure_categories(job, cal, args, path):
    """{category: [rows of token ids]}: trace conversations packed per category as the calibration
    packs a slice (concatenated, cut to full width, each row opened with BOS on a model that uses one),
    kind-pure; raw and random rows from the calibration file past its Hessian rows."""
    cols = cal.shape[1]
    with open(os.path.join(job.traces, "cal_cal.json")) as f:
        rows = json.load(f)["rows"]
    pack_rows = exl3_calibration_data(args).pack_rows
    bos_id = trace_bos_id(path, rows)
    streams = {}
    for r in rows:
        sl = r.get("slice")
        cat = f"{sl}:{r.get('kind')}" if sl in ("ctx_user", "ctx_tool") else sl
        streams.setdefault(cat, []).extend(r["input_ids"] + r["response_ids"])
    out = {c: pack_rows(st, cols, bos_id) for c, st in streams.items()}
    rest = cal[MEASURE_H_ROWS:]
    for i, lab in enumerate(row_labels(job, rest)):
        if lab in ("raw", "random"):
            out.setdefault(lab, []).append(rest[i].tolist())
    return out

def measure_counts(cats, spec):
    """Rows wanted per category: the defaults, overridden by --rows 'pattern=N,...' (fnmatch)."""
    import fnmatch
    rules = list(MEASURE_ROWS.items()) + [(k.strip(), int(v)) for k, v in
                                          (x.split("=") for x in (spec or "").split(",") if x.strip())]
    want = {}
    for c in cats:
        for pat, n in rules:                    # later rules win
            if fnmatch.fnmatch(c, pat):
                want[c] = n
    return want

def category_dir(job):
    return os.path.join(job.measure, "categories")

def category_chunks(job, cat):
    """[(start, end, path)] of this category's measured row ranges, in order."""
    d, out = category_dir(job), []
    for f in os.listdir(d) if os.path.isdir(d) else []:
        m = re.fullmatch(re.escape(cat.replace(":", "__")) + r"\.(\d+)-(\d+)\.json", f)
        if m:
            out.append((int(m.group(1)), int(m.group(2)), os.path.join(d, f)))
    return sorted(out)

# The trellis's weight-space error at K=2, a property of the converter rather than of the model:
# 0.2617-0.2628 for every body tensor of a 9B and a 27B, probed on real rungs (2026-10-22, converter
# 1.4.9); anchors written from it match the 27B's probe within 1% (head 1.2%). Re-probe after a
# converter change before trusting it (`measure --rfn-anchor probe`).
RFN_K2 = 0.2617

def rfn_at_k2(probe, k, out):
    """The probe's body anchors restated at K=2, the rate sc_measure's noise levels (-rs 1.0,0.5)
    and every recipe so far were calibrated at. The trellis error is a converter constant: one
    probed rung is ~0.262 rfn at K=2 for every body tensor of a 9B and a 27B alike, and halves per
    bit (1.973-1.984x from K=2 to K=3 on the 27B), so the lowest rung of any ladder anchors the
    same levels. The head keeps its own K and rfn: it is quantized at its own rate on every rung."""
    with open(probe) as f:
        data = json.load(f)
    for r in data["results"]:
        if r["K"] == k and "lm_head" not in r["key"]:
            r["rfn"], r["K"] = r["rfn"] * 2 ** (k - 2), 2
    data["anchored_from_k"] = k
    with open(out, "w") as f:
        json.dump(data, f, indent=2)

def measure_split(job, args, path, gpus, rows, hess, rfn):
    """sc_measure -gs when --gpu-split is not given and the model is more than one card holds comfortably, else None
    (one card: sc_measure itself loads it resident or streams it, slowly but surely, as before). The split leaves every
    card the same headroom once the weights (bf16, mtp.* excluded) and, on the last, the logits are placed: the split
    least likely to fail, and about what an operator converges on (9,10 for Ornith-1.5-9B on 2x16 GB, the help's own
    example). Its headroom cannot be predicted -- sc_measure's own estimate puts Ornith at 34.2 GiB, which measures on
    31 -- so one check run measures only the largest weight in the first and last layers, with the full Hessian
    capture -- on the first chunk's own rows, since part of each row's state stays on the cards -- and a split that
    fails it is not used. Recorded, so later chunks and reruns reuse it."""
    record = os.path.join(job.measure, ".gpu_split")
    if os.path.isfile(record):
        split = open(record).read().strip()
        return split or None
    gpus = list(dict.fromkeys(gpus))             # a card listed twice is two conversion slots, not two cards
    try:
        idx = os.path.join(path, "model.safetensors.index.json")
        files = sorted(set(json.load(open(idx))["weight_map"].values())) if os.path.isfile(idx) else ["model.safetensors"]
        weights, biggest = 0, {}
        for name in files:
            with open(os.path.join(path, name), "rb") as f:
                header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
            for key, info in header.items():
                if key == "__metadata__" or key.startswith("mtp."):
                    continue
                a, b = info["data_offsets"]
                n = math.prod(info["shape"])
                weights += max(2 * n, b - a)
                m = re.search(r"\blayers\.(\d+)\.", key)
                if m and key.endswith(".weight") and len(info["shape"]) == 2 and "visual" not in key:
                    l = int(m.group(1))
                    if n > biggest.get(l, (0, ""))[0]:
                        biggest[l] = (n, key[:-len(".weight")])
        cfg = json.load(open(os.path.join(path, "config.json")))
        vocab = int((cfg.get("text_config") or cfg).get("vocab_size") or cfg["vocab_size"])
        smi = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True, env={**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
        free = {int(i): int(m) * 2**20 for i, m in (l.split(",") for l in smi.stdout.strip().splitlines())}
        cards = [free[int(g)] for g in gpus]
    except (OSError, KeyError, ValueError, StopIteration, subprocess.CalledProcessError) as e:
        print(f"=== measure: no split estimate ({e}); one card, as sc_measure decides ===")
        return None
    GiB = 2**30
    if weights <= 0.6 * cards[0]:
        return None
    logits = 2 * 1024 * vocab + 16 * 256 * vocab          # sc_measure's own figure, at its default length
    head = (sum(cards) - weights - logits - len(cards) * GiB) / len(cards)
    caps = [(c - GiB - head) / GiB for c in cards[:-1]]
    caps = [math.floor(c * 10) / 10 for c in caps]
    caps.append(math.ceil((weights / GiB - sum(caps)) * 10) / 10)
    split = ",".join(f"{c:g}" for c in caps)
    how = (f"{weights / GiB:.1f} GiB of weights over {len(cards)} cards with "
           f"{' + '.join(f'{c / GiB:.1f}' for c in cards)} GiB free: {head / GiB:.1f} GiB of headroom each")
    if head < 2 * GiB or min(caps) <= 0:
        print(f"=== measure: no split leaves room ({how}); one card, as sc_measure decides ===")
        return None
    ends = [biggest[l][1] for l in (min(biggest), max(biggest))] if biggest else []
    check = os.path.join(job.measure, "_split_check")
    os.makedirs(check, exist_ok=True)
    from safetensors.torch import save_file
    import torch
    rows_file = os.path.join(check, "rows.safetensors")
    save_file({"input_ids": torch.cat([torch.tensor(rows, dtype=torch.long), hess], 0).contiguous()}, rows_file)
    print(f"=== measure: checking --gpu-split {split} ({how}) on {', '.join(ends) or 'no target'} ===")
    log = job.log("measure-split-check")
    rc = run_logged([ "python3", os.path.join(args.exllamav3dir, "sc_measure.py"), "-m", path, "-gs", split,
                      "-r", str(len(rows)), "-hr", str(MEASURE_H_ROWS), "--shaped", "-rk", "-g", MEASURE_GROUPS, "-tr", rows_file,
                      "-o", os.path.join(check, "out.json") ] +
                    ([ "--only", "|".join(re.escape(k) + "$" for k in ends) ] if ends else []) +
                    (["-bc"] if args.boundary_cpu else []) +
                    (["-rr", rfn, "-rs", "1.0,0.5"] if os.path.isfile(rfn) else []),
                    log, gpu_env(",".join(gpus)), echo=False)
    shutil.rmtree(check, ignore_errors=True)
    if rc:
        print(f"=== measure: --gpu-split {split} failed its check (log {log}); one card, as sc_measure decides ===")
        split = ""
    with open(record, "w") as f:
        f.write(split)
    return split or None

def do_measure(job, args):
    """Per-tensor sensitivity of the unquantized model per content category (see MEASURE_ROWS;
    --rows raises or lowers a category's count, e.g. 'ctx_*:code=10'). Reused by every later
    quantize; raising a count measures only the rows not yet measured. Needs the calibration trace.
    The rfn anchors are the converter's constant by default (no quant of this job needed); --rfn-anchor
    probe measures them on the lowest integer-rate `baseline` rung instead."""
    import torch
    from safetensors.torch import load_file, save_file
    if not os.path.isfile(job.cal_data):
        print("=== no calibration (run traces first) ==="); return False
    path = job.base_snapshot()
    os.makedirs(category_dir(job), exist_ok=True)
    cal = load_file(job.cal_data)["input_ids"]
    hess = cal[:MEASURE_H_ROWS]
    cats = measure_categories(job, cal, args, path)
    want = measure_counts(cats, args.rows)
    rfn = os.path.join(job.measure, "rfn.json")
    # The anchor rung: the lowest integer rate (a fractional rate mixes K per tensor)
    whole = sorted((float(m.group(1)), r) for r in job.baseline_revisions()
                   if (m := re.match(r"(\d+)\.00bpw", r)))
    gpus = device_slots(args.device)
    if not os.path.isfile(rfn) and args.rfn_anchor == "constant":
        rc = run_logged([ "python3", os.path.join(args.exllamav3dir, "sc_rfn_probe.py"), "-mr", path,
                          "--constant", str(RFN_K2), "-o", rfn ], job.log("measure-rfn"))
        if rc or not os.path.isfile(rfn):
            print(f"=== rfn anchors FAILED (log {job.log('measure-rfn')}) ==="); return False
    if not os.path.isfile(rfn):
        if whole:
            probe = os.path.join(job.measure, "rfn-probe.json")
            if not os.path.isfile(probe):
                rc = run_logged([ "python3", os.path.join(args.exllamav3dir, "sc_rfn_probe.py"), "-mq",
                                  os.path.join(job.baseline, whole[0][1]), "-mr", path, "-d", "0", "-o", probe ],
                                job.log("measure-rfn"), gpu_env(gpus[0]))
                if rc or not os.path.isfile(probe):
                    print(f"=== rfn probe FAILED (log {job.log('measure-rfn')}) ==="); return False
            rfn_at_k2(probe, int(whole[0][0]), rfn)
        else:
            print("!! no integer-rate baseline rung for rfn anchors: measuring at sc_measure's global noise levels")
    plan = []
    for cat in sorted(cats):
        n = min(want.get(cat, 0), len(cats[cat]))
        if want.get(cat, 0) > len(cats[cat]):
            print(f"!! {cat}: {want[cat]} rows wanted, the trace holds {len(cats[cat])}")
        done = category_chunks(job, cat)
        start = done[-1][1] if done else 0
        for a in range(start, n, MEASURE_CHUNK):
            plan.append((cat, a, min(a + MEASURE_CHUNK, n)))
    print(f"=== measuring {len(plan)} run(s): " + ", ".join(f"{c}[{a}:{b}]" for c, a, b in plan) + " ===" if plan
          else "=== every category measured to its row count ===")
    split = args.gpu_split
    if plan and split is None and len(gpus) > 1:
        cat, a, b = plan[0]
        split = measure_split(job, args, path, gpus, cats[cat][a:b], hess, rfn)
    for cat, a, b in plan:
        name = f"{cat.replace(':', '__')}.{a}-{b}"
        rows_file = os.path.join(category_dir(job), name + ".safetensors")
        save_file({"input_ids": torch.cat([torch.tensor(cats[cat][a:b], dtype=torch.long), hess], 0).contiguous()}, rows_file)
        out = os.path.join(category_dir(job), name + ".json")
        dev = ["-gs", split] if split else ["-d", "0"]
        rc = run_logged([ "python3", os.path.join(args.exllamav3dir, "sc_measure.py"), "-m", path, *dev,
                          "-r", str(b - a), "-hr", str(MEASURE_H_ROWS), "--shaped", "-rk", "-g", MEASURE_GROUPS,
                          "-tr", rows_file, "-o", out + ".part" ] +
                        (["-bc"] if args.boundary_cpu else []) +
                        (["-rr", rfn, "-rs", "1.0,0.5"] if os.path.isfile(rfn) else []),
                        job.log(f"measure-{name}"), gpu_env(",".join(gpus)) if split else gpu_env(gpus[0]))
        os.remove(rows_file)
        if rc or not os.path.isfile(out + ".part"):
            print(f"=== measurement {name} FAILED (log {job.log(f'measure-{name}')}) ==="); return False
        os.replace(out + ".part", out)
    return True

def category_klds(job, cat, n=None):
    """(template measurement, {tensor: [[row KLs] per level]}) over a category's first n measured rows."""
    chunks = category_chunks(job, cat)
    tmpl, per = None, {}
    for _, _, p in chunks:
        with open(p) as f:
            d = json.load(f)
        tmpl = tmpl or d
        for r in d["results"]:
            lv = per.setdefault(r["key"], [[] for _ in r["levels"]])
            for i, l in enumerate(r["levels"]):
                lv[i].extend(l["kld_rows"])
    if n is not None:
        per = {k: [l[:n] for l in lv] for k, lv in per.items()}
    return tmpl, per

def measured_categories(job):
    d = category_dir(job)
    return sorted({re.sub(r"\.\d+-\d+\.json$", "", f).replace("__", ":") for f in os.listdir(d)
                   if re.search(r"\.\d+-\d+\.json$", f)}) if os.path.isdir(d) else []

def mix_weights(job, cats, cat_shares):
    """The calibration's own proportions over the measured categories (rows per slice from its
    manifest; a document slice split over its kinds by their tokens in the trace): weighting
    category means by these, un-normalized, is measuring the whole calibration."""
    import fnmatch
    rules = [(k.strip(), float(v)) for k, v in (x.split("=") for x in cat_shares.split(",") if x.strip())] if cat_shares else []
    with open(os.path.join(job.traces, "cal.manifest.json")) as f:
        comp = {k: v["rows"] for k, v in json.load(f)["composition"].items()}
    with open(os.path.join(job.traces, "cal_cal.json")) as f:
        rows = json.load(f)["rows"]
    tok = {}
    for r in rows:
        if r.get("slice") in ("ctx_user", "ctx_tool"):
            k = f"{r['slice']}:{r.get('kind')}"
            tok[k] = tok.get(k, 0) + len(r["input_ids"]) + len(r["response_ids"])
    ctx_tok = sum(v for k, v in tok.items() if k in cats)
    w = {}
    for c in cats:
        if c in tok:
            w[c] = comp.get("ctx", 0) * tok[c] / ctx_tok
        else:
            w[c] = comp.get(c, 0)
        factor = 1.0
        for pat, n in rules:                    # later rules win, as in measure --rows: '*=0,ctx_user:code=1'
            if fnmatch.fnmatch(c, pat):
                factor = n
        w[c] *= factor
    return w

def blend_measurement(job, groups, out):
    """A measurement for sc_optimize from category measurements: each group ({category: weight},
    weights over category mean KLs, un-normalized) sums to a sensitivity per tensor and level; each
    group is normalized to equal total KL (absolute KL differs ~10x by content, and allocation
    depends only on relative sensitivity), then the groups are blended at their shares."""
    cache, tmpl = {}, None
    def mean_kl(cat):
        if cat not in cache:
            t, per = category_klds(job, cat)
            cache[cat] = {k: [sum(l) / len(l) for l in lv] for k, lv in per.items()}
            nonlocal tmpl
            tmpl = tmpl or t
        return cache[cat]
    acc = {}
    for share, members in groups:
        tw = sum(members.values())
        if tw <= 0:
            raise SystemExit(f"=== recipe blend: every category in a group with share {share} has weight 0 "
                             f"(check --category-shares) ===")
        g = {}
        for cat, w in members.items():
            print(f"including {round(w/tw*share*100, 2)}% {cat}")
            for k, lv in mean_kl(cat).items():
                cur = g.setdefault(k, [0.0] * len(lv))
                for i, v in enumerate(lv):
                    cur[i] += w / tw * v
        total = sum(v for lv in g.values() for v in lv)
        for k, lv in g.items():
            cur = acc.setdefault(k, [0.0] * len(lv))
            for i, v in enumerate(lv):
                cur[i] += share * v / total
    for r in tmpl["results"]:
        for i, l in enumerate(r["levels"]):
            l["kld"] = acc[r["key"]][i]
            l.pop("kld_rows", None)
    tmpl["trace"] = "blend: " + "; ".join(f"{s} x {sorted(m)}" for s, m in groups)
    with open(out, "w") as f:
        json.dump(tmpl, f)
    return out

def ownvoice_groups(job, share, cat_shares):
    """The own-voice dial: own voice at `share`, the whole calibration at the rest (as far as it was
    measured; at share 1 the rest is not consulted, so an own-voice-only measurement suffices)."""
    if share >= 1.0:
        return [(1.0, {"self": 1.0})]
    cats = measured_categories(job)
    if cats == ["self"]:
        raise SystemExit("=== --ownvoice-share below 1 needs other categories measured (measure --rows) ===")
    return [(share, {"self": 1.0}), (1 - share, mix_weights(job, cats, cat_shares))]

def publish_recipe(job, src, dst, what):
    """recipe.yaml for a revision: sc_optimize's header names this machine's model path and the
    measurement file by its working name; the published copy names the base model by Hub revision
    and describes the measurement instead."""
    import yaml
    with open(src) as f:
        r = yaml.safe_load(f)
    model = HF_SNAPSHOT.search(str(r.get("model", "")).rstrip("/"))
    r["model"] = f"hf:{model.group(1)}/{model.group(2)}@{model.group(3)}" if model else job.base_repo
    r["measurement"] = what
    with open(dst, "w") as f:
        f.write("# Per-tensor bit recipe (sc_optimize), the allocation this revision was converted with\n")
        yaml.safe_dump(r, f, sort_keys=False)

def recipe_description(share, measurement=None):
    if measurement:
        return os.path.basename(measurement)
    if share >= 1.0:
        return "own-voice sensitivity (sc_measure on the calibration's own-voice rows)"
    return f"blend of own-voice and calibration-mix sensitivities, own-voice share {share}"

def plan_recipes(job, args, recipe_source, share, rfn):
    """quantize --plan: solve each revision's recipe as the real run would (seconds), convert
    nothing, and compare it with every recipe already solved here. Near the solver's decision
    boundaries many knob settings give the same allocation, hence the same quant: an exact match
    means the conversion (about an hour at 27B) would duplicate an existing variant."""
    import yaml
    if not recipe_source:
        print("=== --plan: these revisions would be uniform bits; nothing to solve ==="); return True
    rdir = os.path.join(job.dir, "_recipes"); pdir = os.path.join(rdir, "_plan")
    os.makedirs(pdir, exist_ok=True)
    existing = {}
    for f in sorted(globmod.glob(os.path.join(rdir, "*.yaml"))):
        with open(f) as fh:
            existing[os.path.basename(f)[:-5]] = yaml.safe_load(fh)["tensors"]
    for rev, bits, headbits in bit_specs(args.bits, args.suffix):
        meas = args.measurement or blend_measurement(job, ownvoice_groups(job, share, args.category_shares),
                                                     os.path.join(pdir, f"{rev}.measurement.json"))
        out = os.path.join(pdir, f"{rev}.yaml")
        rc = run_logged([ "python3", os.path.join(args.exllamav3dir, "sc_optimize.py"), "-m", meas, "-b", bits, "-hb", headbits,
                          "-al", str(args.alpha), "-mink", str(args.min_k), "-tie", RECIPE_TIES, "-ks", str(RECIPE_K_STEP), *(["-all", str(args.alpha_low)] if args.alpha_low else []), *recipe_floor_args(meas), "-o", out ] + ([ "-rr", rfn ] if rfn else []),
                        job.log(f"plan-{rev}"), None, False)
        if rc or not os.path.isfile(out):
            print(f"=== {rev}: solve FAILED (log {job.log(f'plan-{rev}')}) ==="); return False
        with open(out) as fh:
            t = yaml.safe_load(fh)["tensors"]
        k = float(bits)   # the target rate, which a half-step recipe can hit exactly (3.5)
        diffs = sorted((sum(t[x] != e.get(x) for x in t), name) for name, e in existing.items() if set(e) == set(t))
        same = [n for d, n in diffs if d == 0]
        hist = dict(sorted({b: list(t.values()).count(b) for b in set(t.values())}.items()))
        print(f"=== {rev}: {sum(b != k for b in t.values())} of {len(t)} tensors off uniform {k}; bits {hist} ===")
        if same:
            print(f"    SAME RECIPE as {', '.join(same)}: converting would duplicate it")
        else:
            print("    nearest: " + ", ".join(f"{n} ({d} tensors differ)" for d, n in diffs[:4]) if diffs else "    nothing to compare with")
    return True

# YAQA (docs/yaqa.md "Blended Hout"): two-sided LDLQ against an output-side Fisher factor. The factor
# from the calibration alone gained nothing on Ornith-1.5-9B (its documents and tool turns put the
# gradients through states own voice avoids); from own-voice rows it gave chat -11%; the 50/50 blend
# kept that and added agent work, and was best or tied on every cell of Qwen3-0.6B (-19% to -28%).
YAQA_SEEDS = 3              # own-voice passes: one pass over the 157-prompt pool packs ~70-80 rows
YAQA_OWNVOICE_ROWS = 85     # rows asked of each pass; ctx_trace fills a shortfall with raw rows, dropped after
YAQA_BLEND = 0.5            # own-voice share of the blended factor, each side normalized to unit trace
YAQA_DONE = "DONE.json"     # provenance, written last: a factor directory without it is incomplete
# `yaqa --probe` (TODO.md yaqa-probe): one own-voice pass of 60 rows, its factor alone, no calibration factor or
# blend. 60 rows kept 80-90% of the full blend's gain on MiniCPM5-2B, at cosine 0.974 to the full factor, for about
# an eighth of the work: enough to tell a YAQA-friendly model from one that is not (docs/yaqa.md)
YAQA_PROBE_ROWS = 60
YAQA_PROBE = "probe"        # its factor directory under the job's Hessians: quantize --yaqa-source probe

def yaqa_ready(job, source="blend"):
    """A finished factor directory: the blend, or one side of it (--yaqa-source), else None."""
    d = os.path.join(job.hess, source)
    return d if os.path.isfile(os.path.join(d, YAQA_DONE)) else None

def ownvoice_rows(job, args, path, env, out_path=None, seeds=YAQA_SEEDS, rows_per_pass=YAQA_OWNVOICE_ROWS, tag="ownvoice"):
    """Own-voice rows for the output factor: `seeds` self-only calibration passes through the eval
    generator, the raw rows ctx_trace pads a short pass with dropped (matched against the bundled
    corpus exactly). The held-out own-voice eval prompts are a separate pool, never generated from.
    The probe takes one pass of YAQA_PROBE_ROWS into its own file."""
    out_path = out_path or job.ownvoice
    if os.path.isfile(out_path):
        return True
    import torch
    from safetensors.torch import load_file, save_file
    ctx_trace = os.path.join(args.exllamav3dir, "ctx_trace.py")
    gen, backend = trace_generator(job, args)
    sampling = (["--sampling_profile", resolve_sampling_profile(job, args, path)]
                if resolve_sampling_profile(job, args, path) else [])
    parts = []
    for s in range(seeds):
        out = os.path.join(job.traces, f"{tag}_s{s}.safetensors")
        parts.append(out)
        if os.path.isfile(out):
            continue
        rc = run_logged([ "python3", "-u", ctx_trace, "-m", gen, "-cs", "65536",
                          "-o", os.path.join(job.traces, f"{tag}_s{s}"), "--docs", "cal", "--cal_out", out,
                          "--cal_rows", str(rows_per_pass), "--cal_cols", "2048",
                          "--shares", json.dumps({"raw": 0, "ctx": 0, "loop": 0, "self": 1.0, "random": 0}),
                          "-tv", CAL_TEMPLATE_VARS, "--max_new_tokens", str(CAL_MAX_NEW_TOKENS),
                          "--exclude_self", EVAL_SELF_PROMPTS, "--seed", str(s) ] + sampling + backend,
                        job.log(f"yaqa-{tag}-s{s}"), env)
        if rc or not os.path.isfile(out):
            print(f"=== own-voice pass {s} FAILED (log {job.log(f'yaqa-{tag}-s{s}')}) ==="); return False
    sys.path.insert(0, os.path.abspath(args.exllamav3dir))
    from exllamav3 import Config, Tokenizer
    from exllamav3.conversion.calibration_data import get_default_calibration
    tok = Tokenizer.from_config(Config.from_directory(path))
    default = {tuple(r.view(-1).tolist()) for r in get_default_calibration({"cal_rows": 250, "cal_cols": 2048}, tok)}
    rows = torch.cat([load_file(p)["input_ids"] for p in parts], 0)
    keep = [r for r in rows if tuple(r.tolist()) not in default]
    print(f"=== own-voice rows: {len(keep)} of {rows.shape[0]} ({rows.shape[0] - len(keep)} raw fill rows dropped) ===")
    if not keep:
        print("=== no own-voice rows survived: nothing to build a factor from ==="); return False
    save_file({"input_ids": torch.stack(keep).contiguous()}, out_path)
    return True

def range_logged_ok(log_path, a, b, ranged):
    """Whether this range's last attempt, as run_logged recorded it, ran the factor tool on exactly
    layers a:b and exited 0: resume evidence for a run that predates the per-range markers. Tensor
    files alone are not, as a run killed mid-write leaves a partial range."""
    if not os.path.isfile(log_path):
        return False
    with open(log_path, "rb") as f:
        lines = [l.decode(errors="ignore") for l in f.read().splitlines() if l.startswith(b"=== ")]
    starts = [i for i, l in enumerate(lines) if "yaqa_hessians.py" in l]
    if not starts:
        return False
    cmd = lines[starts[-1]]
    has = re.search(rf" -l {a}:{b}(\s|$)", cmd) is not None
    if (ranged and not has) or (not ranged and " -l " in cmd):
        return False
    after = lines[starts[-1] + 1:starts[-1] + 2]
    return bool(after) and re.search(r" exit 0 after ", after[0]) is not None

_DTYPE_BYTES = {"F64": 8, "F32": 4, "I32": 4, "U32": 4, "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
                "F8_E4M3": 1, "F8_E5M2": 1, "I8": 1, "U8": 1, "BOOL": 1}

def yaqa_reserve(path, rows, devices):
    """The --reserve-vram a user would pick for the factor pass over several GPUs, as (GiB, how): the most each listed
    card can keep free while the cards still hold the model in bf16, capped at the tool's own default of 8. The weights
    are every tensor but mtp.* (the causal-LM class does not load it) at 2 bytes an element whatever it is stored in.
    accelerate places whole modules, so up to the largest one -- a decoder layer, or an untied embedding or head
    (Ornith-1.5-9B: 1.89 GiB each, against 0.55 a layer) -- is lost per card, which is also what it holds back on the
    first. Free VRAM is read now, so other processes count. Whether the pass then fits beside the weights is measured,
    not estimated (`yaqa_layers_per_run`). None when anything it needs cannot be read."""
    try:
        files = sorted(set(json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"].values())) \
            if os.path.isfile(os.path.join(path, "model.safetensors.index.json")) else ["model.safetensors"]
        units = collections.Counter()           # bf16 bytes per placement unit: each decoder layer, embed, head, rest
        for name in files:
            with open(os.path.join(path, name), "rb") as f:
                header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
            for key, info in header.items():
                if key != "__metadata__" and not key.startswith("mtp."):
                    a, b = info["data_offsets"]
                    m = re.search(r"(?<!visual\.)\blayers\.(\d+)\.", key)
                    unit = (f"layer {m.group(1)}" if m and "visual" not in key else "embed" if "embed_tokens" in key
                            else "head" if "lm_head" in key else "rest")
                    units[unit] += 2 * (b - a) // _DTYPE_BYTES.get(info["dtype"], 2)
        weights = sum(units.values()) / 2**30
        layer = max(v for k, v in units.items() if k != "rest") / 2**30
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True, env={**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
        free = {int(i): int(m) / 1024 for i, m in (line.split(",") for line in out.stdout.strip().splitlines())}
        cards = [free[int(d)] for d in devices]
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as e:
        print(f"=== yaqa: no reserve estimate ({e}); the tool's default applies ===")
        return None, None
    fit = (sum(cards) - weights - layer * len(cards)) / len(cards)
    reserve = math.floor(min(8.0, fit) * 2) / 2
    how = (f"{weights:.1f} GiB of bf16 weights over {len(cards)} cards with {' + '.join(f'{c:.1f}' for c in cards)} GiB "
           f"free, up to a {layer:.2f} GiB module lost per card: {reserve:.1f} GiB kept free each")
    return reserve, how

#: Headroom a factor-pass probe must leave on every card: the CUDA context and allocator slack its peak does not count
_YAQA_PROBE_MARGIN_GB = 1.0

def yaqa_layers_per_run(job, args, path, rows, reserve, n_layers, out):
    """Decoder layers per factor run, measured: dry runs of util/yaqa_hessians.py on one calibration row (all are full
    length) over the bottom range, the worst case (the backward goes deepest), from every layer down by halves until
    one runs with its peak at least _YAQA_PROBE_MARGIN_GB under each card's capacity. Each run reloads the model, so
    one layer per run cost LFM2.5-8B-A1B ~15x the time of all 24 in one (2026-11-20), while what fewer layers save,
    the factors, is often the least of the pass's memory: activations for every layer above the range and the
    logits do not shrink. Recorded in `out`, so a resumed job keeps its ranges. None when one layer does not fit."""
    record = os.path.join(out, ".layers_per_run")
    if os.path.isfile(record):
        return int(open(record).read())
    tool = os.path.join(args.exllamav3dir, "util", "yaqa_hessians.py")
    env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID",
           "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or "expandable_segments:True"}
    smi = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, env={**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
    total = {int(i): int(m) / 1024 for i, m in (l.split(",") for l in smi.stdout.strip().splitlines())} \
        if smi.returncode == 0 else {}
    step = n_layers
    while step >= 1:
        log = job.log(f"yaqa-{os.path.basename(out)}-fit")
        rc = run_logged([ "python3", tool, "-m", path, "-c", rows, "-o", out, "-d", args.device, "--tf32", "--dry_run",
                          "-r", "1", "-l", f"0:{step}" ] + ([ "-rv", reserve ] if reserve else []), log, env, echo=False)
        with open(log, errors="replace") as f:
            tail = f.read()[-20000:]
        peak = re.findall(r"Peak VRAM: (.*)", tail)
        over = [f"cuda:{d} {gb:.1f} of {total[int(d)]:.1f}" for d, gb in
                ((d, float(g)) for d, g in re.findall(r"cuda:(\d+) ([\d.]+) GB", peak[-1] if peak else ""))
                if int(d) in total and gb > total[int(d)] - _YAQA_PROBE_MARGIN_GB]
        if rc == 0 and not over:
            print(f"=== yaqa: {step} of {n_layers} layers per run fit ({peak[-1] if peak else 'no peak reported'}) ===")
            os.makedirs(out, exist_ok=True)
            with open(record, "w") as f:
                f.write(str(step))
            return step
        if rc and "OutOfMemoryError" not in tail and "does not fit" not in tail:
            print(f"=== yaqa: the fit probe failed for another reason (log {log}) ==="); return None
        print(f"=== yaqa: {step} layers per run do not fit" + (f" ({', '.join(over)} GiB)" if over else "") + " ===")
        step = step // 2 if step > 1 else 0
    print(f"=== yaqa: not even one layer per run fits on {args.device}: the model and the pass need more VRAM ===")
    return None

def collect_hout(job, args, path, rows, out, name):
    """util/yaqa_hessians.py at its defaults (output side, weighted, seed 0) over `rows` into `out`,
    --layers-per-run decoder layers at a time when the factors do not fit beside the model."""
    if os.path.isfile(os.path.join(out, YAQA_DONE)):
        return True
    cfg = json.load(open(os.path.join(path, "config.json")))
    n_layers = (cfg.get("text_config") or cfg)["num_hidden_layers"]
    tool = os.path.join(args.exllamav3dir, "util", "yaqa_hessians.py")
    reserve = args.reserve_vram
    devices = args.device.split(",")
    if reserve is None and len(devices) > 1:
        # One device holds the model whole and keeps no reserve; several split it, and the tool's 8 GiB a card left
        # LFM2.5-8B-A1B's 16.6 GB no room on 2x16 (2026-11-20)
        r, how = yaqa_reserve(path, rows, devices)
        if r is not None:
            if r <= 0:
                print(f"=== yaqa: the model does not fit on {args.device} in bf16 ({how}) ==="); return False
            reserve = f"{r:g}"
            print(f"=== yaqa: --reserve-vram {reserve} from {how} ===")
    step = args.layers_per_run or yaqa_layers_per_run(job, args, path, rows, reserve, n_layers, out)
    if not step:
        return False
    for a in range(0, n_layers, step):
        b = min(a + step, n_layers)
        mark = os.path.join(out, f".range-{a}-{b}.done")
        if os.path.isfile(mark) or range_logged_ok(job.log(f"yaqa-{name}-{a}"), a, b, step < n_layers):
            print(f"=== Hout {name} layers {a}:{b}: already collected ===")
            continue
        rc = run_logged([ "python3", tool, "-m", path, "-c", rows, "-o", out, "-d", args.device, "--tf32" ] +
                        ([ "-l", f"{a}:{b}" ] if step < n_layers else []) +
                        ([ "-rv", reserve ] if reserve else []),
                        job.log(f"yaqa-{name}-{a}"), {"CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                        # The pass's peak is one row's vocabulary-wide softmax on top of every collected layer's
                        # activations, and fixed-size segments fragment around it: Qwen3.5-2B ran out on a 15.5 GiB card
                        # at its second row with 9.9 GiB in use and 2.1 GiB reserved but unusable, and fit at a steady
                        # 13.7 GiB peak with expandable segments (2026-11-15). A user's own setting wins
                        "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or "expandable_segments:True"})
        if rc:
            print(f"=== Hout {name} layers {a}:{b} FAILED (log {job.log(f'yaqa-{name}-{a}')}) ==="); return False
        open(mark, "w").close()
    files = [f for f in os.listdir(out) if f.endswith(".safetensors")]
    with open(os.path.join(out, YAQA_DONE), "w") as f:
        from safetensors import safe_open
        with safe_open(rows, "pt") as r:
            n_rows = r.get_slice("input_ids").get_shape()[0]
        json.dump({"rows": os.path.basename(rows), "row_count": n_rows, "tensors": len(files), "seed": 0, "written": stamp()}, f, indent=1)
    print(f"=== Hout {name}: {len(files)} tensors ===")
    return True

def blend_hout(a, b, out, wa):
    """Per tensor: each output factor normalized to unit trace, then wa * a + (1 - wa) * b, packed upper
    triangles throughout (the converter rescales by the mean diagonal, so only the shape matters)."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    os.makedirs(out, exist_ok=True)
    names = sorted(f for f in os.listdir(a) if f.endswith(".safetensors"))
    if names != sorted(f for f in os.listdir(b) if f.endswith(".safetensors")):
        raise SystemExit(f"=== Hout blend: {a} and {b} cover different tensors ===")
    for f in names:
        t = {}
        for src in (a, b):
            with safe_open(os.path.join(src, f), "pt") as h:
                t[src] = (h.get_tensor("hout").double(), h.get_tensor("hout_diag").numel())
        (ha, n), (hb, _) = t[a], t[b]
        i = torch.arange(n, dtype=torch.long)
        di = i * n - i * (i - 1) // 2                  # the diagonal of a row-major packed upper triangle
        hout = (wa * ha / ha[di].sum() + (1 - wa) * hb / hb[di].sum()).float()
        save_file({"hout": hout, "hout_diag": hout[di].contiguous()}, os.path.join(out, f))
    return len(names)

def ownvoice_row_count(job):
    """Rows behind the own-voice factor: from its provenance (row_count), else the rows file if present."""
    rc = json.load(open(os.path.join(job.hess, "ownvoice", YAQA_DONE))).get("row_count")
    if rc is None and os.path.isfile(job.ownvoice):
        from safetensors import safe_open
        with safe_open(job.ownvoice, "pt") as r:
            rc = r.get_slice("input_ids").get_shape()[0]
    return rc

def probe_rows(job):
    return os.path.join(job.traces, f"ownvoice_{YAQA_PROBE}.safetensors")

def do_yaqa_traces(job, args):
    """The own-voice rows the YAQA output factor is collected on, through the eval generator: three self-only passes, or
    with --probe one pass of YAQA_PROBE_ROWS for the cheap probe factor. `yaqa` collects the factors afterwards, on a box
    that holds the unquantized model's backward pass. Skipped when the rows exist."""
    setup = trace_setup(job, args)
    if setup is None:
        return False
    path, _, _ = setup
    if args.probe:
        return ownvoice_rows(job, args, path, generator_env(args), out_path=probe_rows(job), seeds=1,
                             rows_per_pass=YAQA_PROBE_ROWS, tag=f"ownvoice_{YAQA_PROBE}")
    # With the own-voice factor done (e.g. restored from a bucket without its rows), regenerating them would leave
    # rows the factor was not built from
    if os.path.isfile(os.path.join(job.hess, "ownvoice", YAQA_DONE)):
        print("=== own-voice factor already collected: no rows needed ==="); return True
    return ownvoice_rows(job, args, path, generator_env(args))

def do_yaqa(job, args):
    """Output-side Fisher factors for two-sided LDLQ: the factor on the own-voice rows (`yaqa-traces`) and on the
    calibration (`cal-traces`), and the blend `quantize` converts with; with --probe, the probe factor alone. Holds the
    unquantized model and its full backward pass (a 9B needs ~44 GB at 4 layers per run). Each part is skipped when its
    output exists."""
    path = job.base_snapshot()
    if args.probe:
        # The probe rows' factor alone: the YAQA arm of a probe pair (quantize --yaqa-source probe)
        if not os.path.isfile(os.path.join(job.hess, YAQA_PROBE, YAQA_DONE)) and not os.path.isfile(probe_rows(job)):
            print(f"=== no probe rows at {probe_rows(job)}: run `yaqa-traces --probe` first ==="); return False
        if not collect_hout(job, args, path, probe_rows(job), os.path.join(job.hess, YAQA_PROBE), YAQA_PROBE):
            return False
        print(f"=== probe factor ready: quantize --yaqa-source {YAQA_PROBE} for the YAQA arm, --no-yaqa for the control ===")
        return True
    if not os.path.isfile(job.cal_data):
        print(f"=== no calibration trace at {job.cal_data}: run `cal-traces` first ==="); return False
    if not os.path.isfile(os.path.join(job.hess, "ownvoice", YAQA_DONE)) and not os.path.isfile(job.ownvoice):
        print(f"=== no own-voice rows at {job.ownvoice}: run `yaqa-traces` first ==="); return False
    for name, rows in (("ownvoice", job.ownvoice), ("cal", job.cal_data)):
        if not collect_hout(job, args, path, rows, os.path.join(job.hess, name), name):
            return False
    out = os.path.join(job.hess, "blend")
    if not os.path.isfile(os.path.join(out, YAQA_DONE)):
        n = blend_hout(os.path.join(job.hess, "ownvoice"), os.path.join(job.hess, "cal"), out, YAQA_BLEND)
        with open(os.path.join(out, YAQA_DONE), "w") as f:
            json.dump({"blend": {"ownvoice": YAQA_BLEND, "calibration": 1 - YAQA_BLEND}, "normalization": "unit trace per tensor",
                       "ownvoice_rows": ownvoice_row_count(job),
                       "tensors": n, "written": stamp()}, f, indent=1)
        print(f"=== Hout blend: {n} tensors -> {out} ===")
    return True

def embed_bits_of(rung) -> int | None:
    """A converted rung's token-embedding depth: 16 for a dense table, the trellis K otherwise, None if the checkpoint
    has no recognizable embedding. Read from quantization_config.json, which every rung has, falling back to the
    safetensors manifest, which a rung need not have. A trellis row is one word plus 16 K per 256-wide group
    (trellis_embed.depth_from_shape); the K * hidden / 16 + 8 this used to assume holds only at hidden 2048, so every
    27B baseline read as K=None and stale."""
    shapes = {}
    try:
        with open(os.path.join(rung, "quantization_config.json")) as f:
            storage = json.load(f).get("tensor_storage") or {}
        for key, entry in storage.items():
            if key.endswith("embed_tokens") and not key.startswith("mtp."):
                shapes = {n: t.get("shape") for n, t in (entry.get("stored_tensors") or {}).items()}
                break
    except (OSError, ValueError):
        pass
    if not shapes:
        from safetensors import safe_open
        idx_path = os.path.join(rung, "model.safetensors.index.json")
        if os.path.isfile(idx_path):
            with open(idx_path) as f:
                wm = json.load(f)["weight_map"]
        elif os.path.isfile(os.path.join(rung, "model.safetensors")):
            with safe_open(os.path.join(rung, "model.safetensors"), "pt") as f:
                wm = {n: "model.safetensors" for n in f.keys()}
        else:
            return None
        for n in wm:
            if re.search(r"embed_tokens\.(weight|trellis)$", n) and not n.startswith("mtp."):
                with safe_open(os.path.join(rung, wm[n]), "pt") as f:
                    shapes[n] = f.get_slice(n).get_shape()
                break
    for n, shape in shapes.items():
        if n.endswith("embed_tokens.weight"):
            return 16
        if n.endswith("embed_tokens.trellis") and shape:
            with open(os.path.join(rung, "config.json")) as f:
                cfg = json.load(f)
            groups = (cfg.get("text_config") or cfg)["hidden_size"] // 256
            words = shape[-1] // groups if groups else 0
            k = (words - 1) // 16
            return k if groups and shape[-1] % groups == 0 and words == 1 + 16 * k and 1 <= k <= 8 else None
    return None


def embed_bits_for(bits, choice):
    """The embedding's depth at a body rate: the ladder, or a fixed --embed-bits (16 keeps it dense)."""
    if choice != "auto":
        return int(choice)
    return EMBED_BITS_AT_5[0] if float(bits) >= EMBED_BITS_AT_5[1] else EMBED_BITS_BASE


def do_quantize(job, args):
    path = job.base_snapshot()
    if args.calibration == "mix" and not os.path.isfile(job.cal_data):
        print(f"=== no calibration trace at {job.cal_data}: run `cal-traces` first "
              f"(or --calibration default for the bundled corpus) ===")
        return False
    if args.calibration == "mix":
        with open(os.path.splitext(job.cal_data)[0] + ".manifest.json") as f:
            manifest = json.load(f)
        calibration = { "calibration": "conversational mix",
                        "generator": cal_generator_named(job),
                        **{k: manifest[k] for k in ("shares", "doc_kinds", "ml_frac", "cal_rows", "cal_cols", "composition")
                           if k in manifest} }
    else:
        calibration = { "calibration": "exllamav3 default corpus" }
    script = os.path.join(args.exllamav3dir, "convert.py")
    # Where each revision's bits come from: an explicit --measurement; else, if `measure` has run,
    # a blend at --ownvoice-share (default by the model's use: agent-first or not); else uniform
    measured = "self" in measured_categories(job)
    recipe_source = args.recipe and (args.measurement or measured)
    share = args.ownvoice_share if args.ownvoice_share is not None else OWNVOICE_SHARE
    rfn = args.rfn or (os.path.join(job.measure, "rfn.json") if os.path.isfile(os.path.join(job.measure, "rfn.json")) else None)
    if recipe_source:
        print(f"=== per-tensor recipe from " + (args.measurement if args.measurement else
              f"the measurements, own-voice share {share}" + (" (default)" if args.ownvoice_share is None else "")) + " ===")
    elif args.recipe and not measured:
        print("=== uniform bits: no measurements (run `measure` for a per-tensor recipe) ===")
    hess = yaqa_ready(job, args.yaqa_source) if args.yaqa else None
    if args.yaqa and args.yaqa_source != "blend" and not hess:
        # Naming a factor is asking for it: quietly converting one-sided instead made two arms of an experiment
        # byte-identical to the control (2026-11-03), which nothing downstream could tell apart from a null result
        print(f"=== --yaqa-source {args.yaqa_source}: no finished factor at {os.path.join(job.hess, args.yaqa_source)}; not converting ===")
        return False
    if hess:
        with open(os.path.join(hess, YAQA_DONE)) as f:
            rounding = {"method": "two-sided LDLQ (YAQA output-side factor, convert.py -hess)", **json.load(f)}
        rounding.pop("written", None)
        rounding["source"] = args.yaqa_source
        print(f"=== two-sided LDLQ: output factor from {hess} ===")
    elif args.yaqa:
        print("=== one-sided LDLQ: no `yaqa` output factor (run `yaqa` for two-sided rounding) ===")
    if args.plan:
        return plan_recipes(job, args, recipe_source, share, rfn)

    def task(rev, bits, headbits, offset=None):
        # offset: this draw's sign-draw seed (EXL3_SEED_IDX_OFFSET), for --draws; the converter records it at job
        # creation and refuses a resume under another, so a draw cannot be mixed with its neighbour
        def env(slot):
            return {**gpu_env(slot), **({"EXL3_SEED_IDX_OFFSET": str(offset)} if offset is not None else {})}
        def run(slot, echo):
            revdir = job.revdir(rev)
            workdir = os.path.join(revdir, "_work")
            donefile = os.path.join(revdir, "quantization_config.json")
            # Outside revdir on purpose: `upload` publishes each revision directory whole.
            log_path = job.log(rev)
            say = print if echo else (lambda *a, **k: None)
            # With --measurement, the bits come from a per-tensor recipe solved for this rate
            # (sc_optimize), passed to convert.py in place of -b/-hb
            recipe = os.path.join(job.dir, "_recipes", f"{rev}.yaml") if recipe_source else None
            if recipe and not os.path.isfile(donefile) and not os.path.isfile(os.path.join(workdir, "args.json")):
                os.makedirs(os.path.dirname(recipe), exist_ok=True)
                # blended here, per revision, so a share is a quantize-time choice (and could vary by rung)
                meas = args.measurement or blend_measurement(job, ownvoice_groups(job, share, args.category_shares),
                                                             os.path.join(job.dir, "_recipes", f"{rev}.measurement.json"))
                rc = run_logged([ "python3", os.path.join(args.exllamav3dir, "sc_optimize.py"),
                                  "-m", meas, "-b", bits, "-hb", headbits,
                                  "-al", str(args.alpha), "-mink", str(args.min_k), "-tie", RECIPE_TIES, "-ks", str(RECIPE_K_STEP), *(["-all", str(args.alpha_low)] if args.alpha_low else []), *recipe_floor_args(meas), "-o", recipe ] +
                                ([ "-rr", rfn ] if rfn else []),
                                job.log(f"{rev}-recipe"), None, echo)
                if rc or not os.path.isfile(recipe):
                    print(f"=== RECIPE FOR {rev} FAILED (sc_optimize exit {rc}, log {job.log(f'{rev}-recipe')}); not converting ===")
                    return False
            # A failed attempt resumes from its checkpoint rather than ending the sweep. The
            # usual failure is a host OOM at the head, the job's memory peak, and resuming is
            # safe: a conversion OOM-killed there and resumed came out byte-identical to an
            # uninterrupted one (single GPU, 2026-09-21).
            intent = conversion_intent(recipe, bits, headbits, args.hq, hess, OUT_SCALES, embed_bits_for(bits, args.embed_bits))
            if not os.path.isfile(donefile) and os.path.isfile(os.path.join(workdir, "args.json")):
                diff = intent_mismatch(workdir, intent)
                if diff:
                    say(f"=== {revdir}: its work directory was started with other settings ("
                        + ", ".join(f"{k} {a!r}, now {b!r}" for k, (a, b) in diff.items())
                        + f"); resuming would finish that conversion. Remove {workdir} to start this one ===")
                    return False
            attempt = 0
            while not os.path.isfile(donefile) and attempt <= args.retries:
                if attempt:
                    print(f"=== ATTEMPT {attempt + 1} of {args.retries + 1} FOR {revdir} ===")
                attempt += 1
                if os.path.isfile(os.path.join(workdir, "args.json")):
                    say(f"=== RESUMING QUANTIZTION OF {revdir} ===")
                    # --out_scales again: convert.py takes it from the command line on every start, resumes included,
                    # and a resume without it converted the rest of the rung at its default, auto (2026-11-20)
                    run_logged([ "python3", script, "-w", workdir, "-r", "-d", "0", "--out_scales", OUT_SCALES ],
                               log_path, env(slot), echo)
                else:
                    say(f"=== QUANTIZING {revdir} ({calibration['calibration']}) ===")
                    os.makedirs(workdir, exist_ok=True)
                    with open(os.path.join(workdir, INTENT_FILE), "w") as f:
                        json.dump(intent, f, indent=1)
                    run_logged([ "python3", script,
                                 "-vb", "16", "--out_scales", OUT_SCALES, *SCALED_HESSIAN_ARGS,
                                 "-eb", str(embed_bits_for(bits, args.embed_bits)),
                                 "-i", path,
                                 "-w", workdir,
                                 "-o", revdir,
                                 "-d", "0" ] +
                               ([ "-rcp", recipe ] if recipe else [ "-hq", str(args.hq), "-b", bits, "-hb", headbits ]
                                + ([] if HALF_STEPS else ["--no_half_steps"])) +
                               ([ "--cal_data", job.cal_data ] if args.calibration == "mix" else []) +
                               ([ "-hess", hess ] if hess else []),
                               log_path, env(slot), echo)
            if not os.path.isfile(donefile):
                say(f"=== QUANTIZATION OF {revdir} FAILED after {attempt} attempt(s) ===")
                return False
            say(f"=== QUANTIZATION OF {revdir} COMPLETE ===")
            if os.path.isdir(workdir):
                shutil.rmtree(workdir)
            # Nothing in an EXL3 checkpoint records its calibration (docs/calibration.md), nor the
            # solver inputs behind a recipe's allocation: the recipe is published beside it
            rec = dict(calibration)
            if recipe:
                publish_recipe(job, recipe, os.path.join(revdir, "recipe.yaml"), recipe_description(share, args.measurement))
                rec["recipe"] = { "measurement": recipe_description(share, args.measurement),
                                  "rfn": rfn and os.path.basename(rfn), "alpha": args.alpha, "min_k": args.min_k,
                                  **({"alpha_low": args.alpha_low} if args.alpha_low else {}) }
            if hess:
                rec["rounding"] = rounding
            rec["embedding"] = { "embed_bits": embed_bits_for(bits, args.embed_bits) }
            rec["base"] = { "repo": job.base_repo, "revision": job.base_revision() }
            with open(os.path.join(revdir, "calibration.json"), "w") as f:
                json.dump(rec, f, indent=1)
            return True
        return rev, run
    specs = bit_specs(args.bits, args.suffix)
    offsets = None
    if args.draws > 1:
        # Several sign draws of each rung, `<rev>-d0` .. `-d{N-1}` at seed offsets 0 .. N-1, dealt to the GPUs with the rest
        # for yardsticks and probe.py: a draw's swe rank does not transfer between session sets, so they are measured,
        # not chosen from (docs/calibration.md, "A draw's swe rank does not transfer")
        if os.environ.get("EXL3_SEED_IDX_OFFSET"):
            print("=== --draws sets each draw's EXL3_SEED_IDX_OFFSET itself; unset it ==="); return False
        specs = [(f"{rev}-d{k}", bits, headbits) for rev, bits, headbits in specs for k in range(args.draws)]
        offsets = list(range(args.draws)) * (len(specs) // args.draws)
    failed = run_jobs([task(*sp, offset=offsets[i] if offsets else None) for i, sp in enumerate(specs)],
                      device_slots(args.device), "QUANTIZE")
    return report_failures(failed, "QUANTIZE", {rev: job.log(rev) for rev, _, _ in specs})

#: Outside the EXL3_/VLLM_ prefixes, the variables a run's record keeps: device choice, allocator, Hub cache and mode
RECORDED_ENV = ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "PYTORCH_CUDA_ALLOC_CONF", "HF_HOME", "HF_HUB_CACHE",
                "HF_HUB_OFFLINE")

def invocation(argv):
    """This run as a record: the command line, the plugin's commit (marked when its tree is dirty), and the
    environment variables that change what quant.py or its children do."""
    import shlex
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        head = subprocess.check_output(["git", "-C", here, "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.call(["git", "-C", here, "diff", "--quiet", "HEAD"], stderr=subprocess.DEVNULL) != 0
    except (OSError, subprocess.CalledProcessError):
        head, dirty = None, False
    # An allowlist, and never a credential: a prefix sweep took HF_TOKEN along (2026-11-16)
    env = {k: v for k, v in os.environ.items()
           if (k.startswith(("EXL3_", "VLLM_")) or k in RECORDED_ENV)
           and not re.search(r"TOKEN|KEY|SECRET|PASSWORD|CREDENTIAL|AUTH", k)}
    return {"at": datetime.datetime.now().replace(microsecond=0).isoformat(), "cwd": os.getcwd(),
            "command": shlex.join(["python3", "quant.py", *argv]), "argv": argv,
            "plugin": head and head + ("-dirty" if dirty else ""), "env": env}

def record_command(job, rec, ok):
    """Every quant.py run on a job, appended to <job>/commands.jsonl: how a rung, a trace or a score came to be is
    otherwise only in the logs, and a qbench line with its references, thresholds and GGUF quants is not
    reconstructible from them. Skipped when the job directory does not exist (a mistyped -m)."""
    if os.path.isdir(job.dir):
        with open(os.path.join(job.dir, "commands.jsonl"), "a") as f:
            f.write(json.dumps({**rec, "ok": ok}) + "\n")

def write_qbench_script(job, rec):
    """<job>/qbench.sh: the last full qbench series that succeeded, as a script that reruns it (a rescore after a
    scorer or reference change). Subset runs (--revisions, --slices) only go to commands.jsonl. Beside main/, not
    in it: main/ is published, and this holds local paths."""
    import shlex
    env = " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(rec["env"].items()))
    path = os.path.join(job.dir, "qbench.sh")
    with open(path, "w") as f:
        f.write(f"#!/bin/sh\n# The last full qbench series on this job that succeeded: {rec['at']}, plugin {rec['plugin']}.\n"
                f"# Every quant.py run on the job is in commands.jsonl beside this.\n"
                f"cd {shlex.quote(rec['cwd'])} || exit 1\n"
                f"exec {'env ' + env + ' ' if env else ''}{rec['command']}\n")
    os.chmod(path, 0o755)

def baseline_args(p):
    """`baseline`'s options, shared with evals.py"""
    p.add_argument('-b', '--bits', default='3:5',
                   help="rungs to convert uncalibrated. Default: one at 3 bpw (H5). Better: the ladder's own "
                        "lowest rung, named as the ladder names it (-b 3.5:5 for a ladder from 3.50bpw-H5): "
                        "that is where a failed calibration shows most, and qbench's canary then compares at "
                        "the same rate. A card with an EXL3 --reference needs the baseline to cover every "
                        "compared rate (qbench refuses otherwise): pass the ladder, e.g. -b 2.5:5,3:5,3.5:5,4,5,6. "
                        "Only `measure --rfn-anchor probe` (not the default) wants an integer rate")
    p.add_argument('-d', '--device', default='0',
                   help='GPUs, e.g. 0 or 0,1,2,3: one conversion per GPU at a time; list a GPU twice for two on it (nvidia-smi numbering)')
    p.add_argument('--retries', type=int, default=2)
    p.add_argument('--embed-bits', default='auto',
                   help="token embedding, as for quantize (and it must match it: a baseline should differ "
                        "from its rung only in calibration): 'auto' is the trellis ladder, 16 keeps it dense")
    p.add_argument('--replace-mismatched', action='store_true',
                   help="rebuild present rungs whose embedding is not the ladder's, moving each aside to "
                        "<rung>.eb<K> first (baselines converted before 2026-11-11 kept a bf16 embedding)")
    p.add_argument('--generator', default=False, action=argparse.BooleanOptionalAction,
                   help='also the uncalibrated 8bpw calibration generator (models with a chat template); '
                        'only `traces --generator uncalibrated` uses it, and builds it itself if missing')
    p.add_argument('--allow-converter-mismatch', action='store_true',
                   help='reuse rungs a different (or unrecorded) converter made, this run only')
    p.add_argument('--adopt-converter', action='store_true',
                   help='record the current converter on present rungs (and the generator) that carry no '
                        'record, once you have checked the converter has not changed since they were made; '
                        'a record of a different converter only with --reviewed')
    p.add_argument('--reviewed', default=None, metavar='WHAT',
                   help="with --adopt-converter: adopt rungs recorded under a different converter, after "
                        "reading its diff since then; WHAT is what you found (\"4bff9eb..0705af6: MoE "
                        "calibration switches and the tie flag, neither applies to this dense model\"), kept "
                        "in each rung's record with the old one")

# Every trace command generates text the same way, so they take the same options: which model writes it, through
# which engine, on which GPUs. Only the calibration can also use the uncalibrated 8bpw EXL3 stand-in.
def trace_args(p):
    p.add_argument('-d', '--device', default=None,
                   help='GPUs to generate on, e.g. 0,1 (default: all visible); with cal-traces --uncalibrated the '
                        "stand-in's conversion uses the first")
    p.add_argument('--generator', default=None,
                   help='repo or path that writes the trace (default: the base model, bf16). Where bf16 does not '
                        'fit, the FP8 release with --backend vllm. Never an EXL3 checkpoint')
    # vLLM: substantially faster on TP>1 and never measurably slower
    p.add_argument('--backend', default='vllm', choices=['exllamav3', 'vllm', 'openai'],
                   help='engine (default vllm: one engine per ctx_trace process, with --vllm-args); openai: an '
                        'OpenAI-compatible completions endpoint, with --openai-args, which needs only the '
                        "generator's config and tokenizer here")
    p.add_argument('--openai-args', default='{}',
                   help='openai backend, JSON: base_url and model (required), api_key_env (default OPENAI_API_KEY), '
                        'body (merged into every request), concurrency, attempts, timeout. OpenRouter pinned to '
                        'one provider: \'{"base_url": "https://openrouter.ai/api/v1", "model": "qwen/qwen3.8-27b", '
                        '"api_key_env": "OPENROUTER_API_KEY", "body": {"provider": {"only": ["mancer/fp8"]}}}\'')
    p.add_argument('--vllm-args', default='{}',
                   help='vLLM engine arguments, JSON. Qwen3.8-27B-FP8 on 2x16 GB: '
                        '\'{"max_num_batched_tokens": 1024, "enforce_eager": true, "gpu_memory_utilization": 0.968}\'')
    p.add_argument('--retries', type=int, default=2)
    p.add_argument('--sampling-profile', default=None,
                   help='JSON of sampling modes and per-conversation rules (default: '
                        'quantization/sampling/<org>__<model>.json, else the base model\'s '
                        'generation_config.json; "exllamav3-default" for exllamav3\'s own)')

def recall_args(p):
    """`recall-slice`'s options, shared with evals.py"""
    p.add_argument('-d', '--device', default='0', help='GPU for the reference pass')
    p.add_argument('--min-p', type=float, default=0.7, help="reference probability a known answer must reach")
    p.add_argument('--min-questions', type=int, default=300, help="fewer confident questions than this is a refusal")
    p.add_argument('--allow-thin', action='store_true', help="write a slice under --min-questions anyway")
    p.add_argument('--logit_cache', default=None, help="as for qbench: share it, so scoring the slice reuses this pass")
    p.add_argument('--logit_cache_size', default=200, type=int, help='cap in GB')
    p.add_argument('--trust-remote-code', action='append', metavar='REPO')
    p.add_argument('--remote-code-attn', metavar='IMPL')

def main():
    parser = argparse.ArgumentParser(description="EXL3 quantization pipeline. Usual order: baseline, eval-traces, cal-traces, "
                                     "measure, (yaqa-traces, yaqa), quantize, qbench, card, upload")
    parser.add_argument('-x', '--exllamav3dir', default='../deps/exllamav3')
    parser.add_argument('-w', '--workdir', default='work')
    parser.add_argument('-m', '--model', required=True)
    parser.add_argument('--base-revision', default=None,
                        help="pin the base model to this commit (recorded in <job>/base.json); without it, a job "
                             "uses its recorded commit, or records `main` on first use")
    parser.add_argument('-o', '--org', default='yeasah')
    subparsers = parser.add_subparsers()

    cmd_baseline = subparsers.add_parser('baseline', help="uncalibrated conversions: the card's baseline ladder and "
                                         "the calibration generator (single-GPU jobs, spread over -d)")
    baseline_args(cmd_baseline)
    cmd_baseline.set_defaults(func=do_baseline)


    for name, fn, helptext in (
            ("eval-traces", do_eval_traces, "the eval traces, from the base model (or --generator); needs only that "
                                            "model, so it can run alone on a box sized for it"),
            ("cal-traces", do_cal_traces, "the calibration trace (after eval-traces), from the base model (or "
                                          "--generator), or the uncalibrated 8bpw stand-in with --uncalibrated"),
            ("yaqa-traces", do_yaqa_traces, "the own-voice rows for `yaqa`'s output factor, from the base model (or "
                                            "--generator); --probe: one pass of 60 rows, for the cheap probe factor")):
        p = subparsers.add_parser(name, help=helptext)
        trace_args(p)
        if name == "cal-traces":
            # bf16 where it fits: on Qwen3-0.6B (2026-10-23, docs/calibration.md) it ties the uncalibrated
            # generator on wild and beats it on swe by 6-8% at 3-4 bpw, against a 3% reseed spread
            p.add_argument('--uncalibrated', action='store_true',
                           help="write the calibration trace with the uncalibrated 8bpw EXL3 stand-in (built if missing) "
                                "instead of --generator, for a model whose bf16 and FP8 do not fit")
        if name == "yaqa-traces":
            p.add_argument('--probe', action='store_true', help=f"one own-voice pass of {YAQA_PROBE_ROWS} rows, for `yaqa --probe`")
        p.set_defaults(func=fn)

    cmd_recall = subparsers.add_parser('recall-slice', help="choose the model's recall slice with one reference pass; "
                                       "refuses a model with too few confident questions, before any arm is scored")
    recall_args(cmd_recall)
    cmd_recall.set_defaults(func=do_recall_slice)

    cmd_measure = subparsers.add_parser('measure', help="per-tensor sensitivity on the calibration's own-voice rows and "
                                         "on the whole calibration, for quantize's recipes (reused across shares)")
    cmd_measure.add_argument('-d', '--device', default='0', help='GPU for the measurement (the first listed; all with --gpu-split)')
    cmd_measure.add_argument('--rows', default=None,
                             help="rows per category over the defaults (own voice 20, the rest 0), 'pattern=N,...' (fnmatch): "
                                  "e.g. 'self=40,ctx_*=10' to explore mixes. "
                                  "Categories: self, ctx_user:<kind>, ctx_tool:<kind>, loop, raw, random")
    cmd_measure.add_argument('--gpu-split', default=None,
                             help='GB per listed GPU to split the unquantized model across (default with several GPUs and a '
                                  'model over ~60%% of one: equal headroom on every card, kept if a short check run of the '
                                  'first chunk passes, else one card, streamed; recorded): load caps, filled in order '
                                  'and lifted once loaded, so a card keeps (its VRAM - what it was given) for the '
                                  'measurement. Cap every card but the last at VRAM minus its working set and ~1 GB of '
                                  'CUDA context; the last takes the remainder, and with it the head and the logits, the '
                                  'largest working set. The caps only need to add up to the model. '
                                  'E.g. 9,10 for a 9B on 2x16 GB; 41,41 for a 35B-A3B (67 GB bf16, ~6 GB working set) on '
                                  '2x48 GB')
    cmd_measure.add_argument('--rfn-anchor', default='constant', choices=['constant', 'probe'],
                             help="noise anchors: the converter's constant (default; needs nothing but the model), or "
                                  "probed on the lowest integer-rate baseline rung (re-check the constant after a "
                                  "converter change)")
    cmd_measure.add_argument('--boundary-cpu', default=True, action=argparse.BooleanOptionalAction,
                             help="keep sc_measure's per-module input cache in host memory (needed past ~10 rows of a 9B on 16 GB)")
    cmd_measure.set_defaults(func=do_measure)

    cmd_yaqa = subparsers.add_parser('yaqa', help="output-side Fisher factors for two-sided LDLQ: on the own-voice rows "
                                     "(`yaqa-traces`) and the calibration (`cal-traces`), blended for `quantize`")
    cmd_yaqa.add_argument('-d', '--device', default='0',
                          help='GPUs for the factor pass: the unquantized model is split across them in the order given, '
                               'leaving --reserve-vram free on each')
    cmd_yaqa.add_argument('--probe', action='store_true',
                          help=f"the probe factor alone, from `yaqa-traces --probe`'s {YAQA_PROBE_ROWS} rows, into the job's "
                               f"Hessians as '{YAQA_PROBE}' (quantize --yaqa-source {YAQA_PROBE}); the full factors and "
                               "their blend are left alone")
    cmd_yaqa.add_argument('--layers-per-run', type=int, default=None,
                          help='decoder layers per factor pass, when every layer\'s factors do not fit beside the model and '
                               'its backward pass (default: measured, by dry runs from all at once down by halves, and '
                               'recorded with the factor). Each pass reloads the model: one layer per pass cost an 8B MoE '
                               '~15x the time of all in one')
    cmd_yaqa.add_argument('--reserve-vram', default=None,
                          help='with several devices: GB per device kept free of weights (util/yaqa_hessians.py -rv); '
                               'default: the most each card can keep while the cards still hold the bf16 model, at '
                               'most 8, warned when under what the pass is estimated to need')
    cmd_yaqa.set_defaults(func=do_yaqa)

    cmd_quantize = subparsers.add_parser('quantize', help="the calibrated ladder")
    cmd_quantize.add_argument('-b', '--bits', default='2.5:5,3:5,3.5:5,4,5,6')
    cmd_quantize.add_argument('-d', '--device', default='0',
                              help='GPUs, e.g. 0 or 0,1,2,3: one conversion per GPU at a time; list a GPU twice for two on it (nvidia-smi numbering)')
    cmd_quantize.add_argument('--calibration', default='mix', choices=['mix', 'default'],
                              help='mix: the conversational trace from `cal-traces`; default: the bundled corpus')
    cmd_quantize.add_argument('--retries', type=int, default=2,
                              help='resume a failed revision this many times before stopping')
    cmd_quantize.add_argument('--plan', action='store_true',
                              help='solve the recipes and compare them with every recipe already solved (identical = '
                                   'the conversion would duplicate a variant); convert nothing')
    cmd_quantize.add_argument('--embed-bits', default='auto',
                              help="token embedding: 'auto' is a trellis ladder (K=4, K=5 from 5 bpw up); a number "
                                   "is that K at every rate, and 16 keeps it dense")
    cmd_quantize.add_argument('--hq', type=int, default=1,
                              help="the converter's -hq multiplier for uniform-bit rungs: select layers (on Qwen3.5/3.6 "
                                   "MoEs GDN, full attention and the shared expert) get a floor of the base rate plus "
                                   "N x their select_hq_bits (2 there), so 1 puts them at base+2, 2 at base+4 (capped "
                                   "at 8); 0 = no floor. Ignored with a recipe")
    cmd_quantize.add_argument('--suffix', default=None,
                              help='appended to every revision name (e.g. 4.00bpw-rcp), to keep variants apart')
    cmd_quantize.add_argument('--draws', type=int, default=1,
                              help="sign draws per rung: each becomes <rev>-d0 .. -d{N-1} at seed offsets 0 .. N-1, dealt to "
                                   "the GPUs like any other conversion (probe.py's draw-noise yardstick)")
    cmd_quantize.add_argument('--yaqa', default=True, action=argparse.BooleanOptionalAction,
                              help="two-sided LDLQ with `yaqa`'s blended output factor when it exists (default); "
                                   "--no-yaqa converts one-sided as before")
    cmd_quantize.add_argument('--yaqa-source', default='blend',
                              help="which output factor, a directory under _hess: the blend (default), ownvoice or cal "
                                   "alone, or any other finished one, to compare them")
    cmd_quantize.add_argument('--recipe', default=True, action=argparse.BooleanOptionalAction,
                              help='per-tensor recipe from `measure`\'s measurements when present (--no-recipe: uniform bits)')
    cmd_quantize.add_argument('--ownvoice-share', type=float, default=None,
                              help='own-voice share of the recipe measurement, 0..1 (default 1: own voice only; below 1 '
                                   'needs other categories measured, measure --rows)')
    cmd_quantize.add_argument('--category-shares', default=None,
                             help="scale recipe shares per category (0..1), 'pattern=N,...' (fnmatch): e.g. 'ctx_*:code=0.5,self=0'. "
                                  "Categories: self, ctx_user:<kind>, ctx_tool:<kind>, loop, raw, random "
                                  "Kinds: code, diff, ml, technical, web, wiki")
    cmd_quantize.add_argument('--measurement', default=None,
                              help='sc_measure.py sensitivity JSON: each revision\'s bits come from a recipe sc_optimize '
                                   'solves for its rate (published beside it as recipe.yaml) instead of uniform -b/-hb')
    cmd_quantize.add_argument('--rfn', default=None,
                              help='per-tensor error anchors (sc_rfn_probe.py JSON) for sc_optimize, as used for the measurement')
    cmd_quantize.add_argument('--alpha', type=float, default=2.0,
                              help='sc_optimize KLD-vs-noise exponent (its docs recommend 2.0 over the fitted value)')
    cmd_quantize.add_argument('--min-k', type=int, default=2, help='sc_optimize minimum per-tensor bits')
    cmd_quantize.add_argument('--alpha-low', type=float, default=None,
                              help='sc_optimize exponent for demotions below the 2-bit rfn anchor (with --min-k 1; '
                                   'upstream measured 2.35 on Qwen3.8-27B for 2->1 bits)')
    cmd_quantize.set_defaults(func=do_quantize)

    cmd_qbench = subparsers.add_parser('qbench', help="score every set on the eval slices against the bf16 reference")
    cmd_qbench.add_argument('--allow-converter-mismatch', action='store_true',
                            help='score baseline rungs a different (or unrecorded) converter made')
    cmd_qbench.add_argument('--slices', default=None,
                            help="only these slices, e.g. wild,swe ('scored': the composite's; 'diag': the diagnostic ones). "
                                 "For exploration: no pruning, and the card wants every slice")
    cmd_qbench.add_argument('--sample', default=None,
                            help="screen on a fixed subset of a slice's rows, 'slice=N,...' (e.g. swe=50): its own trace "
                                 "(eval_<slice>.s<N>.json), results (qb_<slice>.s<N>.json) and reference logits")
    cmd_qbench.add_argument('--revisions', default=None,
                            help="only these revisions (e.g. a new --suffix variant; 'none' for references only), merged "
                                 "into the existing results; the baseline is not rescored, references only if given")
    cmd_qbench.add_argument('--logit_cache', default=None,
                            help='logit cache dir (default: <model>-exl3/_logit_cache, owned by this model)')
    # Reference logits are full-vocabulary: ~35 GB for a 60-conversation WildChat trace on a
    # 248k vocabulary, ~150 GB for a full set of slices. Pruning after each series keeps only
    # what the current series used, so the cap can be generous.
    cmd_qbench.add_argument('--logit_cache_size', default=200, type=int, help='cap in GB')
    cmd_qbench.add_argument('--prune', default=True, action=argparse.BooleanOptionalAction,
                            help='after a successful series, evict reference logits it did not use')
    cmd_qbench.add_argument('-d', '--device', default='0',
                            help='GPUs, e.g. 0 or 0,1,2,3, the quants of each slice split across them (nvidia-smi numbering); a GPU '
                                 'listed twice (0,0,1,1) scores two parts side by side, each with half its share of row-state '
                                 'memory (the reference pass still runs alone)')
    cmd_qbench.add_argument('--reference-gguf', action='append',
                            help='a GGUF repo to compare against (repeatable): the --gguf-quants files, scored by llama.cpp')
    # The best GGUF per byte at each size: below ~3.5 bpw the lattice-codebook I-quants (EXL3's
    # nearest relatives; K-quants are scalar), IQ4_XS's non-linear grid at 4, scalar K-quants above.
    # No Q8_0: ~8.5 real bpw is outside any card's comparison window, so it would be scored and dropped
    cmd_qbench.add_argument('--gguf-quants', default='IQ2_M,IQ3_XXS,IQ3_M,IQ4_XS,Q4_K_M,Q5_K_M',
                            help='quant types to take from each --reference-gguf repo (a type the repo lacks is left out)')
    # Off by default: it checks the bench's relationship to llama.cpp, not this model's quants
    # (within the noise floor on every slice, Qwen3-0.6B 2026-10-10), and a bf16 GGUF is the most
    # expensive file in the set. Rerun when llama.cpp or the bench changes
    cmd_qbench.add_argument('--gguf-parity', default=False, action=argparse.BooleanOptionalAction,
                            help="also score the repo's bf16 GGUF: llama.cpp's own numerics against the bf16 reference")
    cmd_qbench.add_argument('--canary', default=True, action=argparse.BooleanOptionalAction,
                            help="before a full series, score one rung against its uncalibrated baseline on wild and stop "
                                 "if it is not clearly better (main/canary.json); its scores are reused by the series. "
                                 "--no-canary skips it")
    cmd_qbench.add_argument('--canary-max-ratio', type=float, default=CANARY_MAX_RATIO,
                            help=f"the canary's bound: the rung's excess KLD over the baseline's at the same rate "
                                 f"(default {CANARY_MAX_RATIO}; scaled by {CANARY_HALF_BIT} per half bit between them)")
    cmd_qbench.add_argument('--allow-thin-baseline', action='store_true',
                            help="score an EXL3 --reference whose compared rates the baseline does not cover (section 2 "
                                 "then has no plot point there); without it qbench refuses")
    cmd_qbench.add_argument('--reference-min-bits', type=float, default=0.0,
                            help='skip reference rungs below this bit rate (e.g. 2.0)')
    cmd_qbench.add_argument('--reference-max-bits', type=float, default=8.9,
                            help='skip reference rungs above this bit rate (e.g. 6.0)')
    cmd_qbench.add_argument('--trust-remote-code', action='append', metavar='REPO',
                            help="let transformers run the code REPO's checkpoint ships (its auto_map modeling files), for "
                                 "that repo's reference or threshold arm only (repeatable). Off for everything by default; "
                                 "review the code first")
    cmd_qbench.add_argument('--remote-code-attn', metavar='IMPL',
                            help="attention backend for the arms --trust-remote-code enables (e.g. sdpa). qbench defaults "
                                 "them to eager, since some shipped code runs sdpa without a mask, but eager cannot score "
                                 "long rows (it refuses a slice it cannot fit); use sdpa once the code is seen to build "
                                 "its own causal mask")
    cmd_qbench.add_argument('--threshold', action='append',
                            help="a checkpoint everybody knows, e.g. the publisher's FP8 (REPO[@REVISION], repeatable): "
                                 "scored on every slice by the bf16 reference's own engine and drawn as a line on the "
                                 "card's size plot and TECHNICAL.md's slice plots, not compared in section 2")
    cmd_qbench.add_argument('--threshold-gguf', action='append',
                            help="one GGUF file as a threshold line, REPO@QUANT (e.g. unsloth/...-GGUF@UD-Q4_K_M; "
                                 "repeatable): for a card without a whole --reference-gguf ladder, scored by llama.cpp")
    cmd_qbench.add_argument('--recall-min-bits', type=float, default=0.0,
                            help="the recall slice's own lower bound on reference rungs (default 0: each reference's "
                                 "whole ladder, scored on recall only, so the recall plot shows where it falls off "
                                 "while --reference-min-bits keeps the KLD plots bounded)")
    cmd_qbench.add_argument('--reference', action='append',
                            help='HF repo of an existing set of this model\'s quants to compare against '
                                 '(card section 2); repeatable')
    cmd_qbench.set_defaults(func=do_qbench)

    cmd_clean = subparsers.add_parser('clean', help="after publishing: remove what costs nothing to rebuild (blended "
                                      "YAQA factor, probe leftovers, staging and work directories); a dry run "
                                      "unless --yes")
    cmd_clean.add_argument('--yes', action='store_true', help='remove them; without it, only list them with sizes')
    cmd_clean.add_argument('--factors', action='store_true',
                           help="also the collected YAQA factors (cal, ownvoice): a factor pass each to rebuild")
    cmd_clean.add_argument('--logits', action='store_true',
                           help="also the reference logit cache: a bf16 pass per slice to rebuild")
    cmd_clean.add_argument('--logit-cache', default=None, help=argparse.SUPPRESS)
    cmd_clean.set_defaults(func=do_clean)

    cmd_promote = subparsers.add_parser('promote', help="make a --suffix variant the ladder's rung: rename it into place, "
                                        "move the rung it replaces aside, relabel its scores; a dry run unless --yes")
    cmd_promote.add_argument('--suffix', required=True, help="the variant's suffix, as given to quantize")
    cmd_promote.add_argument('--aside', default="prev",
                             help="suffix for the rung being replaced (default: prev, so <rev>-prev)")
    cmd_promote.add_argument('--yes', action='store_true', help='make the renames; without it, only list them')
    cmd_promote.set_defaults(func=do_promote)

    cmd_compare = subparsers.add_parser('compare', help="table of scored revisions: per slice and composite, against the "
                                         "uncalibrated baseline or a --base revision (for exploring variants)")
    cmd_compare.add_argument('--revisions', default=None, help='revisions to show (default: every scored one)')
    cmd_compare.add_argument('--base', default=None, help='show every number as a ratio to this revision')
    cmd_compare.add_argument('--slices', default=None, help="only these slices ('scored', 'diag', or names)")
    cmd_compare.add_argument('--no-references', action='store_true', help='leave out reference rows (ref:<repo>@<branch>)')
    cmd_compare.add_argument('--sample', default=None, help="read a slice's sampled results instead, 'slice=N' (as qbench --sample)")
    cmd_compare.set_defaults(func=do_compare)

    cmd_card = subparsers.add_parser('card', help="the model card and TECHNICAL.md from the qbench results")
    cmd_card.add_argument('--template', default='templates/model_card.jinja')
    cmd_card.add_argument('--gguf-kld', action='store_true',
                          help="draw scored GGUF ladders on section 1's plot, as absolute excess KLD at size, so any "
                               "of their points compares with any of ours; they never join section 2's baseline-relative "
                               "comparison. By default they appear only in the recall plot")
    # Raw-text perplexity is meaningless for some models (gpt-oss: ~3600 even for
    # the unquantized reference, on every engine); KLD stays valid, so drop only PPL.
    cmd_card.add_argument('--ppl', default=True,
                          action=argparse.BooleanOptionalAction)
    cmd_card.set_defaults(func=do_card)

    cmd_fetch = subparsers.add_parser('fetch', help="card-only job dir from the published repo (no weights); "
                                     "with --uncalibrated, the published uncalibrated conversions into a working job dir")
    cmd_fetch.add_argument('--uncalibrated', action='store_true',
                           help='baseline rungs and the generator from <repo>-uncalibrated, so `baseline` can skip them')
    cmd_fetch.set_defaults(func=do_fetch)

    cmd_upload = subparsers.add_parser('upload', help="the ladder and main to <org>/<model>-exl3")
    cmd_upload.add_argument('--private', default=True,
                            action=argparse.BooleanOptionalAction)
    cmd_upload.add_argument('--uncalibrated', action='store_true',
                            help='also the baseline rungs and the generator, to <org>/<model>-exl3-uncalibrated '
                                 '(a separate, not-for-inference repo)')
    cmd_upload.add_argument('-M', '--message', default=None,
                            help='commit message for every upload (default: names the model and revision)')
    cmd_upload.add_argument('--quants', default=True, action=argparse.BooleanOptionalAction,
                            help='the model repo itself (--no-quants with --uncalibrated: only the uncalibrated repo)')
    cmd_upload.set_defaults(func=do_upload)

    args = parser.parse_args()
    canonicalize_args(args)
    fetched = os.path.join(args.workdir, f"{args.model.split('/')[1]}-exl3", "FETCHED.json")
    if os.path.isfile(fetched) and args.func not in (do_card, do_fetch, do_upload):
        sys.exit(f"{os.path.dirname(fetched)} was made by `fetch` from the published repo and holds no weights: "
                 "only card, upload (main only) and fetch run there")
    sys.stdout = Stamped(sys.stdout)       # after parsing: --help and usage errors stay unstamped
    job, rec, ok = Job(args), invocation(sys.argv[1:]), False
    try:
        ok = args.func(job, args) is not False
    finally:
        record_command(job, rec, ok)
    if ok and args.func is do_qbench and not (args.revisions or args.slices):
        write_qbench_script(job, rec)
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    interrupt_on_sigterm()
    try:
        main()
    except KeyboardInterrupt:
        stop_children()
        raise SystemExit(130)
