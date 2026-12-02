"""Pre-flight and diagnostic tools, installed as console scripts.

    exl3-checkpoint-survey   what a checkpoint stores, and what this plugin will make of it
    exl3-tp-preflight        which tensor-parallel degrees a checkpoint can be split at
    exl3-host-survey         whether a host can change a model's output, or only its speed
    exl3-memprof             what formed the peak of a torch CUDA memory snapshot

Each is also importable: the CLI prints a report of a dict that a library function returns
(`checkpoint_survey.summarize`, `tp_preflight.preflight`, `host_survey.collect`,
`memprof.analyze`), and `--json` emits the dict itself. The checkpoint tools read safetensors
headers only, so importing them pulls in neither torch nor vLLM.
"""
