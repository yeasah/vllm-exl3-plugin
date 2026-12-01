"""Record what this image was built from: every commit and version a bug report needs.

The build clones branch heads, so which commits an image holds is known only inside the build, and the clones
do not survive into the serve stage. The plugin's own package version is a constant (0.0.1) that says nothing.
So write it down here, at the end of the build stage: `manifest.json` in full, and `manifest.txt`, one line for
the entrypoint to print at startup, which is where a pasted log picks it up.

Run with the venv's python, so the installed versions are the ones read. Every field degrades to null rather
than failing the build: a missing record is worse than a partial one, but not worse than no image.

    python manifest.py OUT_DIR PLUGIN_REPO [EXTRA_REPO ...]
"""

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path


def git(repo, *args):
    try:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def repo_record(repo):
    return {"url": git(repo, "remote", "get-url", "origin"), "branch": git(repo, "rev-parse", "--abbrev-ref", "HEAD"),
            "commit": git(repo, "rev-parse", "HEAD"), "committed": git(repo, "log", "-1", "--format=%cI")}


def submodules(repo):
    # `git submodule status` lines read " <sha> <path> (<describe>)", the first column a status flag (space, + - U).
    # Stripped rather than sliced off: git() strips its output, which takes the first line's flag with it
    out = {}
    for line in (git(repo, "submodule", "status", "--recursive") or "").splitlines():
        parts = line.lstrip(" +-U").split()
        if len(parts) >= 2:
            out[parts[1]] = {"commit": parts[0], "url": git(Path(repo) / parts[1], "remote", "get-url", "origin")}
    return out


def dist_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def main(out_dir, plugin_repo, *extra_repos):
    try:
        import torch
        cuda_runtime = torch.version.cuda
    except ImportError:
        cuda_runtime = None
    manifest = {
        "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "plugin": repo_record(plugin_repo),
        "submodules": submodules(plugin_repo),
        "extra": {Path(r).name: repo_record(r) for r in extra_repos},
        "base": {k.lower(): os.environ.get(k) for k in ("CUDAVERS", "BASEOS", "VLLM_BASE_TAG", "VLLM_WHEEL")},
        "versions": {name: dist_version(name) for name in ("vllm", "exllamav3", "torch", "vllm-exl3-plugin")},
        "cuda_runtime": cuda_runtime,
    }

    def short(sha):
        return sha[:12] if sha else "?"

    vllm_sub = manifest["submodules"].get("deps/vllm", {})
    exl3_sub = manifest["submodules"].get("deps/exllamav3", {})
    plugin = manifest["plugin"]
    line = (f"vllm-exl3-serve built {manifest['built']}: plugin {plugin['branch']}@{short(plugin['commit'])}, "
            f"vllm {manifest['versions']['vllm']} ({short(vllm_sub.get('commit'))}), "
            f"exllamav3 {short(exl3_sub.get('commit'))}, torch {manifest['versions']['torch']} "
            f"cuda {cuda_runtime}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "manifest.txt").write_text(line + "\n")
    print(line)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
