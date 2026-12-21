"""The matrix: which engine configurations the gate covers, and what each is for.

An entry earns its place by exercising a plugin surface no other entry reaches.
`exercises` is not decoration -- it is the argument for keeping the entry when
the suite gets slow, and the first thing to read when an entry fails.

Every entry runs in its own process. vLLM has no supported way to stand up
several engines back to back in one process, and today's session added a second
reason: a crashed EngineCore leaves the parent deadlocked on a zombie, which
process isolation plus a timeout contains.

The `full` tier is not yet populated -- MoE, `mul1`, the Transformers backend and
TP all need entries, and they get added against a gate that is already working
rather than as part of standing it up. See TODO `bench-gaps`.
"""

from __future__ import annotations

from dataclasses import dataclass, field


#: Measured 2026-10-23 on the 5060 Ti, cold and seeded from the committed fixture: the
#: graphs-mode blockq entry and the MoE entry are not bit-reproducible run to run (1 of 3
#: and 1 of 6 cold runs of identical code differed on one prompt: KL max 0.009-0.018, 2-3
#: argmax flips, greedy unchanged), while every other entry is. Likely torch.compile for
#: the first and an order-dependent reduction in the MoE path; not yet traced (TODO
#: `bench-cache-control`). Until it is, these entries allow that many flips rather than
#: failing on chance.
#: Trisert/LFM3-1.7B-exl3 2.0bpw, pinned: a fixture needs its dense embedding, and a republished branch can drop it
LFM3_DENSE_EMBED = "09971dabc12b5f9dd1a76e2aade71a2f1d063198"

RUN_TO_RUN_FLIPS = {"argmax_disagreements": 3}

#: MiniCPM5-1B under the blockq fixture, prompt 0: generated token 21 of 24 sits on a near-tie between
#: "question. \n\nThe" and "question. The answer is", and nearly any numeric change in the stack tips it. The
#: committed baselines show it: blockq graphs flipped at six blesses between 2026-08-24 and 2026-11-25
#: (vLLM 0.32, the exllamav3 1.6.4 merge, vLLM 0.34, the exllamav3 dev merge, ...), its TP siblings with it,
#: and blockq eager once (2026-09-10). The prompt's 15 scored positions stayed bit-identical through the
#: latest flip; only the continuation moved, on the three entries together, and back to the text it held
#: for most of its history. Read the diff's scored positions: identical there plus this flip is the bump's
#: usual footprint, not a blockq regression.
MINICPM_BLOCKQ_P0_NEAR_TIE = {0: "token 21 near-tie, '\\n\\nThe' vs ' The answer is', flips at bumps "
                                 "(suite.MINICPM_BLOCKQ_P0_NEAR_TIE has the history)"}


@dataclass(frozen=True)
class Entry:
    label: str
    model: str
    revision: str
    exercises: str
    tier: str = "fast"
    model_impl: str = "auto"
    enforce_eager: bool = True
    tensor_parallel_size: int = 1
    max_model_len: int = 2048
    gpu_memory_utilization: float = 0.85
    #: `EXL3_*` switches applied only while this entry's engine is built.
    env: dict = field(default_factory=dict)
    #: Per-entry threshold overrides; see bench/run.py for the defaults and the
    #: reasoning behind them.
    tolerance: dict = field(default_factory=dict)
    #: KV cache dtype, e.g. "turboquant_4bit_nc" or "fp8". None leaves vLLM's
    #: default ("auto"), which is what every entry used before these landed.
    kv_cache_dtype: str | None = None
    #: Speculative decoding, e.g. {"method": "mtp", "num_speculative_tokens": 3}.
    #: An MTP drafter is a *second* model instance whose modules go through
    #: `get_quant_method` independently -- coverage no single-model entry has.
    speculative_config: dict | None = None
    #: Skip the vision/audio tower. Not a shortcut: it is how these checkpoints
    #: are actually served on a 16 GiB card (see ~/ckpt/run-*.sh), and it is the
    #: only way some of them fit at all alongside a KV cache.
    language_model_only: bool = False
    #: Recipe for a checkpoint the Hub does not hold, derived from `model`
    #: at `revision` before capture. Only "blockq" exists: a block-quantized
    #: token embedding produced by `tools/quantize_embedding.py`. See
    #: bench/fixtures.py for why these are derived rather than published.
    fixture: str | None = None
    #: Why this configuration cannot currently be captured. An entry is kept and
    #: kept running rather than deleted -- deleting it loses the coverage and the
    #: knowledge -- but it cannot be blessed, and `check` reports it as a known
    #: failure instead of failing the gate. Clearing this field is how the fix
    #: gets verified.
    known_broken: str | None = None
    #: Prompts whose greedy continuation sits on a known near-tie, by prompt index: why, and its history.
    #: Never a tolerance -- a changed continuation still fails -- but `check` prints the note beside the
    #: failure, so the history is read before anyone chases it again.
    near_ties: dict = field(default_factory=dict)
    #: The TP=1 entry this one shards. Its committed baseline is a second
    #: reference: `bless` refuses and `check` fails when this capture leaves it
    #: by more than the sibling tolerance in run.py. A TP entry's own baseline
    #: only says it has not changed; without this, a first bless would record a
    #: TP bug and the gate would then defend it.
    tp_reference: str | None = None
    #: Overrides for that sibling comparison, as `tolerance` is for the baseline.
    tp_tolerance: dict = field(default_factory=dict)
    #: Further `LLM(...)` arguments. The margin entries reproduce a served configuration (batched-token budget,
    #: concurrency) because that is what decides how far serving reaches past the peak. Captured entries use it for
    #: `vllm serve`'s 2048-token batch on a small card, where offline `LLM()` defaults to 8192.
    engine_args: dict = field(default_factory=dict)
    #: The hostile phases a margin entry drives, from bench/margin.py.
    margin_phases: tuple = ("long_prefill", "concurrent_sampling", "prompt_logprobs", "n4", "json", "prefix_hits")

    @property
    def name(self) -> str:
        """Filesystem-safe identity, and the baseline filename."""
        return self.label.replace(" ", "-").replace("/", "-").replace(",", "")

    def child_env(self) -> dict:
        """The environment this entry's process runs under, set rather than inherited: the bench's own
        defaults (`controlled_defaults`), then the entry's `env` on top. The parent has already removed the
        operator's settings of these families (run.py `CONTROLLED_PREFIXES`), so nothing here is ambient."""
        env = {**controlled_defaults(self), **{k: str(v) for k, v in self.env.items()}}
        # A name the operator kept on purpose (run.py PASS_ENV) wins over both: it is the experiment
        import os
        for k in (v.strip() for v in os.environ.get("BENCH_PASS_ENV", "").split(",")):
            if k and k in os.environ:
                env[k] = os.environ[k]
        return env


def controlled_defaults(entry: "Entry") -> dict:
    """What every entry runs under unless its `env` says otherwise.

    The allocator is the configuration vLLM ships for the entry's TP degree on a host with the #196258 fix
    outside WSL: expandable segments on at TP=1, off under TP (the fork's `maybe_default_expandable_segments`).
    Set explicitly rather than left to that default, because the default reads the host (the fix probe, WSL)
    and `weight_gib` moves with the allocator: expandable segments report ~0.01 GiB less for the same weights
    (measured 2026-11-25 on qwen3-0.6B, 0.28 -> 0.27). `qwen3-0.6B 3.0bpw eager default-allocator` keeps the
    other configuration gated. The compile cache stays off, as every baseline has been measured; the
    persistent-cache machinery in run.py covers the caches the bench owns."""
    return {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:" + ("True" if entry.tensor_parallel_size == 1 else "False"),
        "VLLM_DISABLE_COMPILE_CACHE": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    }


#: Both execution modes for one checkpoint, because an eager-only result says
#: nothing about the CUDA-graph path -- capture and replay is where a change to
#: vLLM's graph handling would show up, and only there.
ENTRIES: list[Entry] = [
    Entry(
        label="qwen3-0.6B 3.0bpw eager",
        model="turboderp/Qwen3-0.6B-exl3",
        revision="3.0bpw",
        exercises="uniform K=3, the simplest possible target; the baseline "
        "against which the other Qwen3-0.6B entries isolate one variable each",
    ),
    Entry(
        label="qwen3-0.6B 3.0bpw eager default-allocator",
        model="turboderp/Qwen3-0.6B-exl3",
        revision="3.0bpw",
        env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False"},
        exercises="the eager entry under torch's default allocator, the configuration vLLM keeps where it "
        "does not turn expandable segments on (WSL, torch without the #196258 fix) and a valid choice "
        "anywhere. Every other TP=1 entry runs with expandable segments, so this is the one that gates "
        "the plugin under the other allocator; its weight line reads ~0.01 GiB above the eager entry's",
    ),
    Entry(
        label="qwen3-0.6B 3.0bpw graphs",
        model="turboderp/Qwen3-0.6B-exl3",
        revision="3.0bpw",
        enforce_eager=False,
        exercises="the CUDA-graph capture/replay path, identical weights to the "
        "eager entry so any difference is execution mode alone. This entry is "
        "why `ops.embed_rows` has a capture-safe path at all: it found that "
        "serving a tied model's embedding did not survive torch.compile, on "
        "vLLM's default execution mode. Its baseline is its own -- eager and "
        "graphs differ by ~0.157 nats on this model for reasons that have "
        "nothing to do with the plugin",
    ),
    Entry(
        label="qwen3-0.6B 3.5bpw mixed",
        model="turboderp/Qwen3-0.6B-exl3",
        revision="3.5bpw",
        exercises="bit widths mixed *inside* a layer (q=4, k=5, v=5), so it is "
        "the entry that fails if merged-linear shards get concatenated or "
        "assumed to share a bit width",
    ),
    Entry(
        label="llama-3.2-1B 3.0bpw tied",
        model="turboderp/Llama-3.2-1B-Instruct-exl3",
        revision="3.0bpw",
        exercises="tied embeddings: EXL3EmbeddingMethod serves the embedding "
        "from the quantized lm_head and never loads fp16 embed_tokens. The "
        "weight-bytes gate is the point of this entry -- a broken tie_weights "
        "or tied-skip mapper costs VRAM while leaving logits correct",
    ),
    Entry(
        label="minicpm5-1B 3.0bpw mcg",
        model="turboderp/MiniCPM5-1B-exl3",
        revision="3.00bpw",
        model_impl="auto",
        env={"EXL3_BLOCKQ_ON_LOAD": "0"},
        exercises="the mcg codebook, an untied model, and a separately "
        "quantized 6-bit head -- none of which the Qwen3/Llama entries reach. "
        "Pinned dense since on-load became the default: unpinned this entry "
        "equals the blockq fixture exactly, and nothing would gate an untied "
        "model's dense embedding, which is both the opt-out and the fallback "
        "for a hidden size blockq cannot divide. The default path is the tq4 "
        "and blockq entries, which also exercise the encoder. Through the "
        "Transformers backend since vLLM 0.35, which serves Llama-lineage "
        "models (#66547)",
    ),
    Entry(
        label="minicpm5-1B 3.0bpw blockq eager",
        near_ties=MINICPM_BLOCKQ_P0_NEAR_TIE,
        model="turboderp/MiniCPM5-1B-exl3",
        revision="3.00bpw",
        fixture="blockq",
        exercises="the block-quantized embedding end to end: "
        "EXL3BlockQEmbeddingMethod gathering rows out of the packed table "
        "without ever materializing it. Same base checkpoint as the mcg entry "
        "above, so the pair isolates the embedding -- and the weight-bytes "
        "gate is what makes it worth running, because a blockq path that "
        "silently fell back to loading dense bf16 would serve every logit "
        "correctly while giving back the entire saving.\n\n"
        "It also gates tools/quantize_embedding.py, which nothing else does: "
        "the fixture is derived from the published checkpoint and rebuilt "
        "whenever the producer's own source changes, so a producer that starts "
        "writing a different (or unloadable) checkpoint fails here rather than "
        "in someone's repaired model",
    ),
    Entry(
        label="minicpm5-1B 3.0bpw blockq graphs",
        near_ties=MINICPM_BLOCKQ_P0_NEAR_TIE,
        tolerance=RUN_TO_RUN_FLIPS,
        model="turboderp/MiniCPM5-1B-exl3",
        revision="3.00bpw",
        fixture="blockq",
        enforce_eager=False,
        exercises="the same packed embedding under torch.compile and CUDA "
        "graph replay. Not redundant with the eager entry: the decode is plain "
        "torch precisely so inductor can fuse it into the surrounding graph, "
        "which means the compiled path is a different computation reaching the "
        "same answer, and a gather whose indices got baked into a replayed "
        "graph would return the previous batch's rows while failing nothing "
        "else. tests/test_blockq.py covers this at the unit level; this is the "
        "same claim through vLLM's own graph handling",
    ),
    Entry(
        label="minicpm5-1B 3.0bpw trellis eager",
        model="turboderp/MiniCPM5-1B-exl3",
        revision="3.00bpw",
        fixture="trellis",
        exercises="exllamav3's trellis embedding end to end: "
        "EXL3TrellisEmbeddingMethod decoding rows that have no dense copy "
        "anywhere and no fallback. What the pipeline publishes from now on, so "
        "a loader that stopped recognizing the format fails here. The "
        "weight-bytes gate catches a table left resident beside a dense one, "
        "the shape of the Muse bug that on-load blockq had",
    ),
    Entry(
        label="minicpm5-1B 3.0bpw trellis graphs",
        tolerance=RUN_TO_RUN_FLIPS,
        model="turboderp/MiniCPM5-1B-exl3",
        revision="3.00bpw",
        fixture="trellis",
        enforce_eager=False,
        exercises="the same table under torch.compile and CUDA graph replay. "
        "The decode is plain torch and fuses, so the compiled path differs from "
        "the kernel by 1-2 fp16 ULPs on about 6% of elements, and a gather with "
        "baked-in indices would return the previous batch's rows while failing "
        "nothing else",
    ),
    Entry(
        label="minicpm5-1B 3.0bpw tq4",
        model="turboderp/MiniCPM5-1B-exl3",
        revision="3.00bpw",
        kv_cache_dtype="turboquant_4bit_nc",
        exercises="a quantized KV cache under EXL3 weights, which nothing else "
        "in the matrix touches -- every other entry runs the default `auto` "
        "dtype. Its embedding is encoded on load, which equals the fixture of "
        "`minicpm5-1B-3.0bpw-blockq-eager`, so a divergence from that entry is "
        "attributable to turboquant rather than to the checkpoint.\n\n"
        "It earns fast-tier placement because turboquant is the linchpin of "
        "this project's low end -- it is what makes a long context fit beside a "
        "2-3bpw model on 16 GiB -- and because this model can host it at all: "
        "MiniCPM5-1B has no sliding window, which is the one thing TurboQuant "
        "cannot serve (see FUTURE.md `turboquant-sliding-window`, where gemma-4 and "
        "Laguna are both blocked on exactly that)",
    ),
    # Native counterparts of the MiniCPM5 embedding entries. vLLM 0.35 serves every Llama-lineage architecture through
    # the Transformers backend (#66547), MiniCPM5 included, so the entries above test our embeddings through the backend;
    # these keep them covered through a vLLM model file. Qwen3.5-2B 4.00bpw is the pipeline's published trellis format
    # with a vocabulary that splits into whole Hadamard blocks per rank (248320 = 970 x 256); LFM3-1.7B 2.0bpw has the
    # dense embedding a blockq fixture is derived from, and a vocabulary its untied 6-bit head can split at TP=2
    # (128000 = 500 x 256), which Qwen3-0.6B's (151936) cannot.
    Entry(
        label="qwen3.5-2B 4.0bpw trellis eager",
        model="yeasah/Qwen3.5-2B-exl3",
        revision="4.00bpw",
        language_model_only=True,
        exercises="the published trellis embedding through a native vLLM model file (Qwen3.5, GDN hybrid): "
        "EXL3TrellisEmbeddingMethod under VocabParallelEmbedding rather than the Transformers backend's embedding, "
        "beside a separately quantized 6-bit head. The checkpoint is the pipeline's own output, so no fixture",
    ),
    Entry(
        label="qwen3.5-2B 4.0bpw trellis graphs",
        tolerance=RUN_TO_RUN_FLIPS,
        model="yeasah/Qwen3.5-2B-exl3",
        revision="4.00bpw",
        language_model_only=True,
        enforce_eager=False,
        exercises="the native trellis table under torch.compile and CUDA graph replay, where a gather with baked-in "
        "indices would return the previous batch's rows while failing nothing else",
    ),
    Entry(
        label="lfm3-1.7B 2.0bpw blockq eager",
        model="Trisert/LFM3-1.7B-exl3",
        revision=LFM3_DENSE_EMBED,
        fixture="blockq",
        exercises="the block-quantized embedding through a native vLLM model file: EXL3BlockQEmbeddingMethod "
        "gathering rows out of the packed table. The weight-bytes gate catches a blockq path that fell back to "
        "dense bf16, which would serve every logit correctly",
    ),
    Entry(
        label="lfm3-1.7B 2.0bpw blockq graphs",
        tolerance=RUN_TO_RUN_FLIPS,
        model="Trisert/LFM3-1.7B-exl3",
        revision=LFM3_DENSE_EMBED,
        fixture="blockq",
        enforce_eager=False,
        exercises="the native packed embedding under torch.compile and CUDA graph replay: the decode is plain torch "
        "so inductor fuses it, a different computation reaching the same answer",
    ),
    # ---- full tier: the surfaces the fast tier cannot reach on a 16 GiB card
    # in a couple of minutes. Same gate, run before a bump rather than casually.
    Entry(
        label="qwen3.5-35B-A3B 2.0bpw MoE",
        tolerance=RUN_TO_RUN_FLIPS,
        model="turboderp/Qwen3.5-35B-A3B-exl3",
        revision="2.00bpw",
        tier="full",
        gpu_memory_utilization=0.92,
        exercises="the MoE path: exl3_mgemm behind FusedMoE, the w13/w2 "
        "expert-tensor mapping, and the recovered scale factor. Nothing in the "
        "fast tier touches fused_moe at all",
    ),
    Entry(
        label="gemma-4-12B 3.0bpw mul1 tied",
        model="turboderp/gemma-4-12B-it-exl3",
        revision="3.00bpw_mul1",
        tier="full",
        gpu_memory_utilization=0.92,
        exercises="the mul1 codebook, and the gemma4-style two-module tied "
        "shape where a separate ParallelLMHead is pointed at the embedding's "
        "storage -- a different tie path from Llama-3.2-1B's. Also the only "
        "entry that needed patches/vllm-gemma4-transformers-5.15-per-layer.patch, "
        "which it verified as retirable at the 0.28 bump: upstream landed "
        "generic per-layer arch config, the patch was dropped, and this entry "
        "captured at 0.000e+00 against its pre-bump baseline",
    ),
    Entry(
        label="gemma-4-12B 3.0bpw mul1 tied blockq embed",
        model="turboderp/gemma-4-12B-it-exl3",
        revision="3.00bpw_mul1",
        tier="full",
        fixture="blockq",
        gpu_memory_utilization=0.92,
        exercises="EXL3BlockQTiedEmbeddingMethod -- a tied checkpoint whose "
        "embedding has also been block-quantized, so one module carries both "
        "encodings: bq_* for the lookup and the renamed lm_head trellis for the "
        "logits. Deliberately the same repo and revision as the entry above, so "
        "the pair differs only in the fixture and any drift is attributable to "
        "this path rather than to the model.\n\n"
        "Nothing else covers it. Every other blockq fixture is MiniCPM5-1B, "
        "which is untied, and the untied path routes to a different method that "
        "owns no trellis. Until this entry existed the combination had unit "
        "tests and one hand-run comparison, which is the kind of evidence this "
        "suite exists to replace.\n\n"
        "The two failures it stands against were both silent: predicates that "
        "treated tied and blockq as mutually exclusive (died late, at logits "
        "time) and an embed_prefix left at its default (755 MiB of trellis "
        "routed to a path a nested model does not have, dropped without "
        "complaint, garbage served). Neither announced itself at load, so a "
        "logprob baseline is the instrument that would catch a recurrence.\n\n"
        "Not an endorsement of the configuration at this bitrate: blockq beats "
        "spending the same bytes on body bits only above ~4.00bpw "
        "(docs/embeddings.md). 3.00bpw_mul1 is chosen to match its sibling.",
    ),
    Entry(
        label="gemma-4-12B 3.0bpw mul1 tied DFlash exl3",
        model="turboderp/gemma-4-12B-it-exl3",
        revision="3.00bpw_mul1",
        tier="full",
        gpu_memory_utilization=0.92,
        speculative_config={"model": "DBMe/gemma4-12B-it-DFlash-exl3", "revision": "4.0bpw_h6",
                            "method": "dflash", "num_speculative_tokens": 15},
        # As served (`vllm serve` on a 16 GiB card)
        engine_args={"max_num_batched_tokens": 2048},
        # A gemma image item is 2496 tokens, more than a 2048 batch holds, and the tower is beside the point here
        language_model_only=True,
        known_broken="loads correctly (21 EXL3 drafter linears, embedding and head shared from the target), then "
        "warmup holds ~4 GiB that profiling never measured: 0.63 GiB of KV left at 2048 against 0.72 needed, an "
        "OOM at 8192. TODO `spec-warmup-overrun`",
        exercises="an EXL3-quantized external drafter. Same target as the two entries above (text "
        "only), so the drafter is the variable. The drafter is a second checkpoint under its own "
        "EXL3 config, whose names (`layers.0...`, `fc`) must be rewritten to the draft "
        "model's (`model.layers.0...`, `model.fc`), fused modules included. Without that it "
        "is built dense, which was an OOM on Muse-Glimmer-30B's assistant. It ships no "
        "embedding or head and ties one to the other, so both are borrowed placeholders "
        "replaced by the target's. See docs/format-and-loading.md, \"Ambient quant_config\".\n\n"
        "A drafter cannot change greedy output, so the tokens alone cannot tell a working "
        "drafter from one that proposes garbage. The capture records acceptance, and `check` "
        "gates on it",
    ),
    Entry(
        label="ornith-9B 4.0bpw DFlash",
        model="yeasah/Ornith-1.5-9B-exl3",
        revision="4.00bpw",
        tier="full",
        gpu_memory_utilization=0.92,
        speculative_config={"model": "ornith-ai/Ornith-1.5-9B-DFlash", "method": "dflash",
                            "num_speculative_tokens": 8},
        engine_args={"max_num_batched_tokens": 2048},   # as served; see the gemma DFlash entry
        exercises="an unquantized external drafter beside an EXL3 target, the case the "
        "2026-12-21 spec sweep found broken on every Qwen-family DFlash. The drafter's "
        "VllmConfig keeps the target's quant config, so its bare-built embedding took the "
        "target's EXL3 method and failed on a tensor it never had. Also covers the borrowed "
        "placeholders: the drafter ships neither embedding nor head, and vLLM's dense ones "
        "cost a vocabulary-sized transient each (0.95 GiB here, 2.37 GiB on Qwen3.8-27B) "
        "before being replaced by the target's. Acceptance is gated as for the gemma "
        "DFlash entry",
    ),
    Entry(
        label="muse-glimmer-30B 2.0bpw via transformers backend",
        model="turboderp/Muse-Glimmer-30B-exl3",
        revision="2.00bpw",
        tier="full",
        model_impl="transformers",
        gpu_memory_utilization=0.92,
        exercises="the multimodal backend path, and the only exerciser of "
        "three things: the quantized vision tower, the safetensors index as "
        "ground truth for is_quantized (this checkpoint's tensor_storage omits "
        "all 303 vision-tower modules), and "
        "vllm-replicated-linear-weight-loader-v2, which 154 "
        "unsharded submodules here depend on.\n\n"
        "Two predictions this entry exists to test at the bump, both from "
        "docs/transformers-backend.md, and both now read against v0.28.0 "
        "(2026-08-25) rather than the 0.27.2 that never came.\n\n"
        "**Both still expect logprobs to be UNCHANGED**, which is the opposite "
        "of what this entry said before the patches were triaged -- read that "
        "carefully, because a failure here is now a real regression rather than "
        "a predicted one.\n\n"
        "PR #51247 fixes the dropped embed_norm by a *different* mechanism than "
        "our patch: upstream stopped substituting the embedding and instead "
        "rebases its class (`_rebase_on_vocab_parallel` builds "
        "`type(cls.__name__, (cls, _VocabParallelEmbeddingBase), {})`), so the "
        "model's own forward survives by construction. Our patch is retired. If "
        "logprobs move, the two implementations disagree.\n\n"
        "PR #52173 applies the soft cap but reads only `logit_scale`, never "
        "MuseGlimmer's `output_multiplier`, and applies its scale after the cap "
        "rather than before. That *would* have made this entry fail -- which is "
        "what it previously predicted -- except the softcap patch was halved "
        "rather than retired: the `output_multiplier` alias and the "
        "fold-into-cap trick are kept, reproducing the same arithmetic. So this "
        "entry now tests **our halving** instead of upstream's omission, and a "
        "logprob failure means the fold is wrong.\n\n"
        "MuseGlimmer went native in 0.28 (`registry.py` maps both its "
        "architectures to `muse_glimmer`), which is exactly why model_impl is "
        "pinned here -- without the pin this entry would have silently stopped "
        "testing the backend at this bump",
    ),
    Entry(
        label="muse-glimmer-30B 2.5bpw native",
        model="yeasah/Muse-Glimmer-30B-exl3",
        revision="2.50bpw-H5",
        tier="full",
        model_impl="auto",
        gpu_memory_utilization=0.92,
        # 2.50bpw plus a dense vision tower, profiled on a max-size dummy image, needs more than 16 GiB;
        # the native language model is what this entry is for, and the backend entry covers vision
        language_model_only=True,
        exercises="the native implementation of a multimodal checkpoint, the pair the MiniCPM entries make "
        "for a text-only model, beside the Transformers-backend Muse entry above.\n\n"
        "On our checkpoint since 2026-11-09. It stood as a known failure on turboderp's 2.00bpw, whose "
        "vision adapter is quantized: vLLM's native MuseGlimmer builds that adapter as a plain `nn.Linear` "
        "(`self.c_fc = nn.Linear(...)`), which never reaches `get_quant_method`, so the trellis tensors had "
        "nowhere to land (`There is no module or parameter named 'vision_adapter.c_fc.mul1'`, measured at "
        "v0.28.0; `--language-model-only` does not bypass it). Ours keeps the whole vision path unquantized "
        "(the adapter is two BF16 linears), which is also how the plugin recommends serving vision, so the "
        "native path now runs. What this entry no longer watches for is upstream building that adapter as "
        "a vLLM linear: the Transformers-backend entry still exercises a quantized vision tower.",
    ),
    Entry(
        label="qwen3.8-27B 3.0bpw blockq tq4",
        model="turboderp/Qwen3.8-27B-exl3",
        revision="3.00bpw",
        tier="full",
        fixture="blockq",
        kv_cache_dtype="turboquant_4bit_nc",
        language_model_only=True,
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        exercises="the configuration this project is actually served with. It "
        "is not a synthetic combination: it mirrors the live command line in "
        "`~/ckpt/run-qwen3.8-27b.sh` -- blockq embedding, trellis weights, "
        "turboquant KV, language-model-only -- so the gate covers the stack as "
        "deployed rather than one axis at a time.\n\n"
        "Three lossy schemes compose here and nothing else exercises the "
        "combination. It also reaches a hybrid attention layout (48 "
        "linear-attention layers, 16 full) where TurboQuant disables its "
        "boundary skips, which is the case that works where Laguna's does not",
    ),
    Entry(
        label="qwen3.8-27B 3.0bpw blockq fp8",
        # Was "... MTP fp8", known broken from v0.34 (0 KV blocks at startup) and MTP dropped 2026-12-09. On v0.35 with
        # the scratch-pool fixes it came to 0.47 GiB short, 0.16 at max_num_seqs 8. Explained: the transient the
        # extensible cache keeps is a real one-layer MLP step at the 2048-token batch, measured in eager warmup even
        # when serving uses graphs -- gate_up's 544 MiB still live while down_proj makes its 320 + 272 -- plus 0.5 x
        # that as margin, on a 16 GiB card. The MTP drafter's memory was the difference, and the entry is for fp8 KV.
        model="turboderp/Qwen3.8-27B-exl3",
        revision="3.00bpw",
        tier="full",
        fixture="blockq",
        kv_cache_dtype="fp8",
        language_model_only=True,
        # Tight on a 16 GiB card, and the requirement is mostly a *constant*:
        # halving max_model_len 4096 -> 2048 moved it only 0.93 -> 0.88 GiB,
        # because 48 of this model's 64 layers are linear-attention whose state
        # does not scale with context. So headroom comes from utilization, not
        # from a shorter context -- the same 0.95 the tight-fit line in
        # ~/ckpt/run-qwen3.8-27b.sh uses.
        max_model_len=2048,
        gpu_memory_utilization=0.95,
        exercises="the fp8 KV cache, which no other entry uses. Originally "
        "paired with MTP on the belief that MTP could not use turboquant; that "
        "belief was wrong (see the sibling), so the MTP half was redundant and "
        "is gone: the fp8 half is what this entry is for.\n\n"
        "**It is also the entry that found a silent environment dependency.** "
        "vLLM selects FlashInfer for fp8 KV on this model (head_dim 256, "
        "hybrid), and FlashInfer needs either the `flashinfer_cubin` package or "
        "`nvcc` to JIT. Neither was reachable -- `flashinfer` 0.6.16 was "
        "installed but `flashinfer-cubin` was not -- so this failed with "
        "`RuntimeError: FlashInfer backend is not available` on a build where "
        "it had previously served.\n\n"
        "Resolved by installing the version vLLM itself pins: "
        "`pip install flashinfer-cubin==0.6.16.post3 --extra-index-url "
        "https://flashinfer.ai/whl/` (it is absent from PyPI past 0.6.13, which "
        "is why the extra index is in `requirements/cuda.txt`). Prebuilt cubins "
        "proved byte-identical to nvcc-JIT here -- 0.000e+00 against a baseline "
        "captured the other way -- so the route does not affect the numbers. "
        "`run.py` keeps an nvcc fallback for a machine that has the toolkit but "
        "not the package, and every entry now records the backend actually "
        "selected, so the next such change is reported rather than mysterious.\n\n"
        "The drafter is the real prize. It is a *second model instance*, built "
        "by vLLM's speculative machinery from the same checkpoint, whose "
        "modules go through `get_quant_method` independently of the main "
        "model's -- and this checkpoint's MTP head is genuinely EXL3-quantized "
        "(8 trellis modules, 202.5 MiB). Nothing else in the matrix serves two "
        "models in one engine, and a plugin that mis-handles the second would "
        "fail nowhere else",
    ),    # ---- tp tier: the same surfaces sharded across two GPUs. Baselines are
    # per degree (these are TP=2, blessable on the local 2x5060 Ti); each entry
    # also answers to its TP=1 sibling's baseline (`tp_reference`). The local
    # cards have no peer access, so vLLM's custom all-reduce is never reached
    # here: NCCL only. That path, and TP=4/8, need a cloud box of their own.
    Entry(
        label="qwen3-0.6B 3.0bpw tp2 eager",
        model="turboderp/Qwen3-0.6B-exl3",
        revision="3.0bpw",
        tier="tp",
        tensor_parallel_size=2,
        tp_reference="qwen3-0.6B-3.0bpw-eager",
        exercises="column/row-sharded EXL3 linears and the NCCL all-reduce, on "
        "the simplest target: the TP baseline every other tp entry differs "
        "from by one variable",
    ),
    Entry(
        label="qwen3-0.6B 3.0bpw tp2 graphs",
        model="turboderp/Qwen3-0.6B-exl3",
        revision="3.0bpw",
        tier="tp",
        tensor_parallel_size=2,
        enforce_eager=False,
        tp_reference="qwen3-0.6B-3.0bpw-graphs",
        exercises="the same under torch.compile and CUDA graph capture, where "
        "the collectives are captured into the graph rather than issued eagerly",
    ),
    Entry(
        label="qwen3-0.6B 3.5bpw mixed tp2",
        model="turboderp/Qwen3-0.6B-exl3",
        revision="3.5bpw",
        tier="tp",
        tensor_parallel_size=2,
        tp_reference="qwen3-0.6B-3.5bpw-mixed",
        exercises="bit widths mixed inside a merged linear, then sharded: the "
        "shard boundaries have to fall per sub-tensor, not across the merge",
    ),
    Entry(
        label="minicpm5-1B 3.0bpw mcg tp2",
        model="turboderp/MiniCPM5-1B-exl3",
        revision="3.00bpw",
        tier="tp",
        tensor_parallel_size=2,
        env={"EXL3_BLOCKQ_ON_LOAD": "0"},
        tp_reference="minicpm5-1B-3.0bpw-mcg",
        exercises="column/row-sharded EXL3 linears and the NCCL all-reduce on "
        "a model whose vocabulary splits into whole Hadamard blocks (130560 = "
        "510 per rank): the dense TP baseline, standing in for the Qwen3 "
        "entries above until their head can be split",
    ),
    Entry(
        label="minicpm5-1B 3.0bpw trellis tp2",
        model="turboderp/MiniCPM5-1B-exl3",
        revision="3.00bpw",
        fixture="trellis",
        tier="tp",
        tensor_parallel_size=2,
        tp_reference="minicpm5-1B-3.0bpw-trellis-eager",
        exercises="the trellis table sliced by rows across ranks, with its sign "
        "vectors and codebook replicated",
    ),
    Entry(
        label="minicpm5-1B 3.0bpw trellis graphs tp2",
        tolerance=RUN_TO_RUN_FLIPS,
        model="turboderp/MiniCPM5-1B-exl3",
        revision="3.00bpw",
        fixture="trellis",
        tier="tp",
        tensor_parallel_size=2,
        enforce_eager=False,
        tp_reference="minicpm5-1B-3.0bpw-trellis-graphs",
        # 2026-12-08, the 0.35 re-freeze: prompt 0 position 13 -- the assistant's first token, 'I' against '<think>' --
        # is a mode switch that kernel choice alone moves. With only the autotune blob changed, TP=1 went 0.52 -> 0.63
        # on 'I' (KL 0.026) and TP=2 0.48 -> 0.37 (KL 0.027), in opposite directions, so the TP gap there went from
        # 0.019 to 0.147 and the prompt's mean (over 15 positions) to 1.10e-2. Every configuration is bit-reproducible
        # run to run, eager TP=2 leans the same way with no capture involved, and every other position in both prompts
        # stays within 5e-3 -- not the shape of a sharding or capture bug, which would move positions broadly.
        tp_tolerance={"kl_mean": 2e-2, "kl_max": 0.25},
        exercises="the sliced table under torch.compile and CUDA graph replay",
    ),
    Entry(
        label="minicpm5-1B 3.0bpw blockq graphs tp2",
        near_ties=MINICPM_BLOCKQ_P0_NEAR_TIE,
        tolerance=RUN_TO_RUN_FLIPS,
        model="turboderp/MiniCPM5-1B-exl3",
        revision="3.00bpw",
        fixture="blockq",
        tier="tp",
        tensor_parallel_size=2,
        enforce_eager=False,
        tp_reference="minicpm5-1B-3.0bpw-blockq-graphs",
        exercises="sharded linears and the blockq embedding under torch.compile "
        "and CUDA graph capture, where the collectives are captured into the "
        "graph rather than issued eagerly",
    ),
    Entry(
        label="llama-3.2-1B 3.0bpw tied tp2",
        model="turboderp/Llama-3.2-1B-Instruct-exl3",
        revision="3.0bpw",
        tier="tp",
        tensor_parallel_size=2,
        tp_reference="llama-3.2-1B-3.0bpw-tied",
        exercises="the tied embedding served from a vocab-parallel quantized "
        "lm_head: each rank holds half the vocabulary, and the embedding "
        "lookup has to find its rows on the right rank",
    ),
    Entry(
        label="minicpm5-1B 3.0bpw blockq tp2",
        near_ties=MINICPM_BLOCKQ_P0_NEAR_TIE,
        model="turboderp/MiniCPM5-1B-exl3",
        revision="3.00bpw",
        fixture="blockq",
        tier="tp",
        tensor_parallel_size=2,
        tp_reference="minicpm5-1B-3.0bpw-blockq-eager",
        exercises="the block-quantized embedding at TP>1, written and never run "
        "on more than one GPU: all three of its tensors slice on dim 0, with "
        "none of the trellis path's 128-row Hadamard rule",
    ),
    Entry(
        label="qwen3.5-2B 4.0bpw trellis tp2",
        model="yeasah/Qwen3.5-2B-exl3",
        revision="4.00bpw",
        language_model_only=True,
        tier="tp",
        tensor_parallel_size=2,
        tp_reference="qwen3.5-2B-4.0bpw-trellis-eager",
        exercises="the native trellis table sliced by rows across ranks in whole Hadamard blocks, sign vectors and "
        "codebook replicated, beside column/row-sharded EXL3 linears and the NCCL all-reduce in a vLLM model file",
    ),
    Entry(
        label="qwen3.5-2B 4.0bpw trellis graphs tp2",
        tolerance=RUN_TO_RUN_FLIPS,
        model="yeasah/Qwen3.5-2B-exl3",
        revision="4.00bpw",
        language_model_only=True,
        tier="tp",
        tensor_parallel_size=2,
        enforce_eager=False,
        tp_reference="qwen3.5-2B-4.0bpw-trellis-graphs",
        exercises="the sliced native table under torch.compile and CUDA graph capture, collectives captured into "
        "the graph",
    ),
    Entry(
        label="lfm3-1.7B 2.0bpw blockq tp2",
        model="Trisert/LFM3-1.7B-exl3",
        revision=LFM3_DENSE_EMBED,
        fixture="blockq",
        tier="tp",
        tensor_parallel_size=2,
        tp_reference="lfm3-1.7B-2.0bpw-blockq-eager",
        exercises="the native block-quantized embedding at TP>1: its tensors slice on dim 0 with no Hadamard rule, "
        "the table needs no 128-row alignment of its own",
    ),
    Entry(
        label="lfm3-1.7B 2.0bpw blockq graphs tp2",
        tolerance=RUN_TO_RUN_FLIPS,
        model="Trisert/LFM3-1.7B-exl3",
        revision=LFM3_DENSE_EMBED,
        fixture="blockq",
        tier="tp",
        tensor_parallel_size=2,
        enforce_eager=False,
        tp_reference="lfm3-1.7B-2.0bpw-blockq-graphs",
        exercises="the sharded native blockq embedding under torch.compile and CUDA graph capture",
    ),
    Entry(
        label="qwen3.5-35B-A3B 2.0bpw MoE tp2",
        tolerance=RUN_TO_RUN_FLIPS,
        model="turboderp/Qwen3.5-35B-A3B-exl3",
        revision="2.00bpw",
        tier="tp",
        tensor_parallel_size=2,
        gpu_memory_utilization=0.92,
        tp_reference="qwen3.5-35B-A3B-2.0bpw-MoE",
        # v0.34 (2026-11-22): KL max vs TP=1 0.403 at one low-confidence position (argmax same, greedy same, KL mean
        # 9.7e-3 inside the global bound), against 0.039 on v0.32. Shown not to be a sharding bug: the plugin's MoE
        # is bit-identical between v0.32 and v0.34 at TP=2 (layer 0's routed, shared and gate outputs exactly), the
        # first divergence is inside layer 1's GDN mixer (vLLM code), and discrete routing turns it into expert
        # flips layer after layer; stock dense Qwen3.5-4B's TP gap did not move. docs/upstream.md, "What the 0.34
        # bump actually cost". A real sharding bug lands orders of magnitude above this, as the global bound says.
        tp_tolerance={"kl_max": 0.5},
        exercises="MoE under TP: exl3_mgemm on each rank's expert shards, and "
        "the unquantized router and shared-expert gate through ReplicatedLinear "
        "-- the loader 2261ea826 fixed after it had crashed every bf16 model "
        "with one at TP>=2 since 2026-09-04",
    ),
]


#: Throughput entries, kept separate from the correctness matrix rather than
#: flagged within it, because they want a different configuration: CUDA graphs
#: **on**, since perf measured in eager mode would gate a way nobody serves,
#: while most correctness entries force eager for the cleaner comparison.
#:
#: Deliberately few. Each one costs a model load plus six workload repetitions,
#: and throughput regressions are broad -- a kernel or scheduler change shows up
#: on any model that exercises the path, so covering every checkpoint buys
#: little over covering every *path*.
PERF_ENTRIES: list[Entry] = [
    Entry(
        label="llama-3.2-1B 3.0bpw perf",
        model="turboderp/Llama-3.2-1B-Instruct-exl3",
        revision="3.0bpw",
        enforce_eager=False,
        max_model_len=4096,
        exercises="the anchor. Same checkpoint, card and workload shape as the "
        "table in docs/kernels.md, so its recorded 2754 tok/s decode / 33938 "
        "prefill stay a live reference rather than history. Covers the fused "
        "kernel at decode and the reconstruct-threshold fallback at prefill, "
        "which are the two paths a throughput regression would land on",
    ),
    Entry(
        label="minicpm5-1B 3.0bpw blockq perf",
        model="turboderp/MiniCPM5-1B-exl3",
        revision="3.00bpw",
        fixture="blockq",
        enforce_eager=False,
        exercises="a served path that actually uses the packed embedding, so "
        "the throughput gate covers blockq at all. What it guards is narrow "
        "and deliberately so: an interaction between the engine and the "
        "embedding path large enough to matter in practice.\n\n"
        "It does not resolve the decode itself, and no whole-engine entry "
        "could -- measured 2026-08-24, repeating the gather 16x per lookup is "
        "invisible (+0.05% decode, +0.6% prefill, both inside run noise) and it "
        "takes 64x before anything clears it. The path is ~0.06% of a decode "
        "step and ~0.23% of prefill here, and a smaller share on the larger "
        "models this project targets. A same-run dense companion does not "
        "rescue it either: the two sides are separate engine processes, so "
        "their drift compounds rather than cancelling (prefill ratio spread "
        "2.5pp across three pairs, worse than either absolute number).\n\n"
        "That is a reason to keep the entry rather than to drop it. A "
        "regression this instrument cannot see is, by the same measurement, "
        "one nobody serving the model would feel -- while the condition that "
        "*is* relevant in practice, an engine/blockq interaction costing real "
        "throughput, is exactly what the -10% gate catches. Fine-grained "
        "protection of the gather belongs to a microbenchmark, which would "
        "miss interaction regressions entirely and is the likelier direction "
        "for this path to break, blockq being ours to change",
    ),
    Entry(
        label="minicpm5-1B 3.0bpw trellis perf",
        model="turboderp/MiniCPM5-1B-exl3",
        revision="3.00bpw",
        fixture="trellis",
        enforce_eager=False,
        exercises="the same claim as the blockq entry above for the trellis "
        "gather, which is about 25x slower than blockq's at 8192 tokens "
        "compiled. Whether that reaches a served prefill is what this measures",
    ),
    Entry(
        label="qwen3.5-35B-A3B 2.0bpw MoE perf",
        model="turboderp/Qwen3.5-35B-A3B-exl3",
        revision="2.00bpw",
        tier="full",
        enforce_eager=False,
        gpu_memory_utilization=0.92,
        exercises="MoE throughput, which is its own regime: exl3_mgemm rather "
        "than exl3_gemm, and the path where CUDA graphs matter most -- the "
        "sm_90+ barrier fix is worth 35 -> 172 tok/s on Laguna-XS. A "
        "correctness gate cannot see any of that",
    ),
]


#: Hostile serving against the extensible KV cache's keep (bench/margin.py). The margin on the allocated peak
#: is a measured safety property (docs/memory-accounting.md), so these are the configurations it was tightest on,
#: served as they are served: CUDA graphs on, utilization unset so the keep binds. No baseline: each run is
#: judged against the cap its own engine set, which is what makes it portable across cards.
MARGIN_ENTRIES: list[Entry] = [
    Entry(
        label="qwen3.6-35B-A3B 2.00bpw 16K-batch margin",
        model="yeasah/Qwen3.6-35B-A3B-exl3",
        revision="2.00bpw-H5",
        enforce_eager=False,
        max_model_len=65536,
        kv_cache_dtype="nvfp4",
        language_model_only=True,
        engine_args={"max_num_batched_tokens": 16384, "max_num_seqs": 8},
        exercises="the largest allocated peak scanned (1.70 GiB at a 16K budget), where the margin is a fraction "
        "of T rather than the floor: the case lowering the fraction from 0.75 to 0.5 rests on",
    ),
    Entry(
        label="gemma-4-26B-A4B 2.54bpw margin",
        model="turboderp/gemma-4-26B-A4B-it-exl3",
        revision="2.54bpw",
        enforce_eager=False,
        max_model_len=65536,
        # bf16 KV for 64K does not fit beside the vision tower on 16 GiB (4.58 GiB needed, 3.84 left)
        kv_cache_dtype="fp8",
        engine_args={"max_num_seqs": 8},
        margin_phases=("long_prefill", "concurrent_sampling", "prompt_logprobs", "n4", "json", "prefix_hits",
                       "images"),
        exercises="the tightest slack the 0.5 fraction left (1.29 GiB kept against 1.14 under expandable "
        "segments), and the model whose long prefill allocates furthest past the peak (+18-24%); images too, "
        "since an encoder batch is an input profiling only approximates",
    ),
    Entry(
        label="qwen3-0.6B 3.0bpw default-allocator margin",
        model="turboderp/Qwen3-0.6B-exl3",
        revision="3.0bpw",
        enforce_eager=False,
        max_model_len=32768,
        env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False"},
        engine_args={"max_num_batched_tokens": 8192, "max_num_seqs": 8},
        exercises="the smallest slack of any scan (0.09 GiB), set by the growth branch rather than the margin: "
        "a small peak with fragmentation on top under the default allocator, the configuration torch falls "
        "back to without the #196258 fix, and the largest allocation excess measured (+30%)",
    ),
]


def by_tier(tier: str | None) -> list[Entry]:
    if tier in (None, "all"):
        return list(ENTRIES)
    return [e for e in ENTRIES if e.tier == tier]


def by_name(name: str) -> Entry:
    for e in ENTRIES:
        if e.name == name:
            return e
    raise SystemExit(f"no such entry: {name!r}")


def perf_by_tier(tier: str | None) -> list[Entry]:
    if tier in (None, "all"):
        return list(PERF_ENTRIES)
    return [e for e in PERF_ENTRIES if e.tier == tier]


def perf_by_name(name: str) -> Entry:
    for e in PERF_ENTRIES:
        if e.name == name:
            return e
    raise SystemExit(f"no such perf entry: {name!r}")


def margin_by_name(name: str) -> Entry:
    for e in MARGIN_ENTRIES:
        if e.name == name:
            return e
    raise SystemExit(f"no such margin entry: {name!r}")
