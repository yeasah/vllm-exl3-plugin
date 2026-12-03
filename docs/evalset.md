# Evaluation sets

`quantization/evals.py` keeps a card's evaluation, without the card, for every quant of a base model the appliance
catalogs: ours, other publishers' EXL3 ladders, GGUFs, the publisher's own FP8. One repo (`yeasah/exl3-evals`,
a model repo; `--repo-type dataset` for a dataset one) holds a directory per base model, and the appliance pulls
the directories it needs. Its README is the repo's own and is never touched: an upload replaces only its model's
directory and `index.json`.

Analysis is out of scope. A set carries no composite weights, no ladders, no thresholds and no verdicts. Those are
the reader's decisions: the appliance can ask its user which use case to weight for, instead of the static choice a
card bakes in.

## Layout

```
index.json                 {models: {"<org>/<model>": {base_revision, evalset_version, slices, members, updated}}}
<org>/<model>/
  eval.json                what was evaluated: eval version, base commit, each trace's fingerprint, raw spec,
                           and every reference pass each slice's rows were scored against
  members.json             {members: {label: member}}
  qb_<slice>.json          qbench rows, the card's format: "HF BF16" and "Noise floor", then one row per member
  slices.json              rows / context tokens / scored tokens per slice
  provenance.json          per scored checkpoint, the last commit that touched its weights (date, message)
  traces/eval_<slice>.json the eval traces, paths made portable; sampling.json; DATA_NOTICE.md
```

A member is labelled `ref:<repo>@<revision>`. The revision is an EXL3 branch, a GGUF quant type (`Q4_K_M`,
`UD-IQ3_XXS`), or a transformers checkpoint's revision (`main`). Uncalibrated rungs are labelled `baseline:<rev>`.
A member records:

| field | meaning |
|---|---|
| `repo`, `revision`, `commit` | what was scored: the label names the revision, `commit` pins it |
| `weights_commit` | the last commit touching its weights at `commit`; a branch that only gained a README has not moved |
| `engine` | `exllamav3`, `llamacpp` or `transformers`, which also gives the row's `group` |
| `files` | GGUF only: the quant's file(s), every shard of a split one |
| `sizes` | the card's size record (`total`, `embed`, `head`, `encoder`, `mtp`, `bits`, `head_bits`), for the size axis |
| `download_bytes` | what resolving it fetches; used by the batch disk check |
| `embed_stored_quantized` | EXL3: from the Hub's tensor names, so its qbench options do not change once weights arrive |
| `scored` | per slice: `at`, qbench `metrics` tag, `ref_pass`, `host`; or an `origin` for imported rows |
| `origin`, `replaces` | added, `import:<card>@<sha>`, `baseline`, or `rescored` (with the commit it replaced) |

## Fingerprint

A set is one evaluation, and `eval.json` defines it:

- `EVALSET_VERSION` covers the structure: the slices, their row counts and seeds, and the raw spec.
- The base commit.
- One fingerprint per trace: sha256 over its `vocab_size` and token rows. The file's bytes are not hashed, because
  publishing rewrites paths and indentation.

Every run checks the fingerprint against what is on disk, and each slice's row count against the version's
structure: cards published under earlier slice sizes (swe was once 40 conversations) cannot enter as version 1. A slice with no trace yet (the recall slice, chosen after
the first series) joins the set. A changed trace, base commit or version is refused. Rescoring everything under it
is a new evaluation, and should be started as a fresh set: the old one stays in the repo's history.

Two things vary within one evaluation, and both are recorded and reported rather than refused:

- **Reference pass.** Each slice's rows record the id of the reference pass they were scored against: a hash of its
  self-score row. A reference recomputed later, possibly on another host, gets a new id when its numbers differ.
  `status` flags a slice whose rows span several ids. Measured on Qwen3-0.6B (2026-12-03): the card's reference
  against one recomputed on this host, five months of software apart, differed by 5e-5 in reference perplexity.
  turboderp's 3.0bpw rescored against each moved by at most 0.07% of its excess KLD on the KLD slices, well
  under wild's ~1% draw noise. On recall it moved 0.8% and `recall_retained` moved by one question (65.6% to
  66.7%): recall thresholds short answers on confidence, so it is the slice where a mixed pass can show.
- **qbench metrics version.** Each row records the version it was scored under (`m5r2`). Rows under an older version
  are kept, and `status` flags the mix. Rescore them explicitly if the metric change matters.

## Steps

Run from `quantization/`, with `-m <org>/<model>` and optionally `-w` (default `work`, set dir `<model>-evals`).

- `eval-traces`, `recall-slice`, `baseline`: quant.py's own steps on the set's paths. `eval-traces --backend openai`
  needs only the tokenizer.
- `import --card <repo>`: seeds or extends the set from a published card.
  - Into an empty set it brings the card's traces and base pin.
  - Into an existing set, the card's traces and base commit must match the set's, or the import is refused.
  - Labels are rewritten: the card's own rungs become `ref:<card>@<rev>` (published branches only), `thr:` becomes
    `ref:`, and the publisher's FP8 becomes `ref:<repo>@main` when main still holds the weights scored.
  - Rows the set already has are kept.
  - A card from before `provenance.json` (Muse-Glimmer-30B) records no reference commit. Import refuses it and
    suggests the commit its traces were generated at. `--base-revision` asserts a commit, which is then recorded
    as the set's base. That is right only if qbench ran at the same commit as the trace generator.
- `qbench`: adds members (`--reference`, `--reference-gguf` with `--gguf-quants` or `all`, `--reference-hf`), then
  scores every (member, slice) pair without a row.
  - The reference pass and noise floor run first. Members follow in batches of `--batch`, every slice per batch.
  - GGUF members without sizes get them from the file, fetched and evicted like a batch's downloads. A card
    records sizes only for its references, so an imported GGUF threshold arrives without them.
  - `--only` restricts a run to some members. `--rescore` scores members again, replacing their rows as the new
    ones arrive. `--rescore-moved` re-pins members whose revision now holds different weights.
- `status`: missing rows, mixed reference passes or metrics, moved revisions (Hub lookup; `--offline` skips it),
  and downloads flagged for removal.
- `clean`: upload staging and part files; `--logits` the reference logit cache; `--downloads` every flagged download,
  needed or not. A dry run unless `--yes`.
- `upload`: replaces `<org>/<model>/` in the repo and updates `index.json`, in one commit.
- `fetch`: pulls a published set into this host's workdir to extend it there. It refuses to overwrite local members
  the published set lacks.

## Preservation

A row, once present, is never rescored because qbench's own cache keying changed (a `METRICS_VERSION` bump, a source
stamp). The set decides what to score from which rows exist, not from qbench's cache, and gives qbench only the
missing pairs. Rows are replaced only by `--rescore`, by `--rescore-moved` (whose old rows describe weights the
revision no longer holds), or by a new evaluation. A refusal changes nothing. A failure mid-batch keeps every row it
did not replace.

## Batching and the HF cache

Large models make holding every quant at once impossible: a 27B's catalog is several terabytes. So:

- **The bf16 goes first.** The reference pass and noise floor run on every slice before any member. Inside qbench
  the bf16 is a configs-only snapshot: a `repo:` reference makes qbench `snapshot_download` it in full every time a
  project loads, logits cached or not. With the snapshot it is fetched only when the reference actually runs.
- **Members come in batches.** EXL3 and transformers members are configs-only snapshots too, and their weights arrive
  only on a cache miss. GGUFs are downloaded when their batch starts, since llama.cpp has no lazy fetch.
- **Downloads are attributed to members.** Before a phase, the set records each member's snapshot files. Afterwards,
  anything new (configs and tokenizer files excepted) is flagged for that member in `<set>/_evict.json`. GGUF quants
  of one repo share a snapshot, so each claims only its own files.
- **Eviction waits until nothing needs the files.** A flagged member's files are removed once no outstanding work
  needs them: none of its rows missing, or, for the bf16, every slice's reference rows present and no recall slice
  pending. Removal takes the snapshot link, and the blob only if no other snapshot links to it.
- **Failures keep the flags.** After a failure the files stay flagged, and the run that completes the work removes
  them. A crash leaves its scan open in `_evict.json`; the next run closes it, so the download is still flagged.
  `--keep-downloads` opts out.
- **Refusals happen up front:**
  - when every slice's reference logits (scored tokens × vocabulary × 2 bytes) exceed `--logit_cache_size`: each
    batch scores every slice, so an undersized cache would evict one slice's logits for the next and rerun the bf16;
  - when a batch's downloads exceed the HF cache disk's free space.

A `--rescore` of an unchanged member hits qbench's results cache and recomputes nothing, but a GGUF member is still
downloaded first.
