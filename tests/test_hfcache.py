"""tools/hfcache against huggingface_hub's shared blob store, on a cache the library itself builds.

Two repos share one payload (`shared.bin`, same Xet hash, linked from both through the store), and repo A also has
a file of its own. Pruning A must leave B's copy readable and count the shared payload as freed only once no repo
links it; pruning both must collect it through the library's sweep.
"""

import importlib.util
import os
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path

import pytest

sb = pytest.importorskip("huggingface_hub.utils._shared_blobs")

TOOL = Path(__file__).resolve().parent.parent / "tools" / "hfcache"
XET = "ab" * 32
SHARED, OWN = b"x" * 4096, b"y" * 1024


def load_tool(path=TOOL):
    loader = SourceFileLoader("hfcache_under_test", str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def snapshot(cache: Path, repo: str, commit: str, files: dict[str, str]) -> None:
    """A snapshot whose files link `blobs/<etag>` the way huggingface_hub writes them."""
    d = cache / repo / "snapshots" / commit
    d.mkdir(parents=True)
    for name, etag in files.items():
        os.symlink(f"../../blobs/{etag}", d / name)
    (cache / repo / "refs").mkdir(exist_ok=True)


def build(cache: Path) -> None:
    for repo, etag in (("models--org--a", "ea"), ("models--org--b", "eb")):
        blobs = cache / repo / "blobs"
        blobs.mkdir(parents=True)
        if repo.endswith("a"):
            (blobs / etag).write_bytes(SHARED)
            assert sb.publish_blob_to_shared_store(blob_path=str(blobs / etag), xet_hash=XET,
                                                   cache_dir=cache, expected_size=len(SHARED))
            (blobs / "own").write_bytes(OWN)
        else:
            assert sb.try_link_from_shared_store(blob_path=str(blobs / etag), xet_hash=XET,
                                                 cache_dir=cache, expected_size=len(SHARED))
    snapshot(cache, "models--org--a", "1" * 40, {"shared.bin": "ea", "own.bin": "own"})
    snapshot(cache, "models--org--a", "2" * 40, {"README.md": "own"})
    snapshot(cache, "models--org--b", "3" * 40, {"shared.bin": "eb"})


@pytest.fixture
def cache(tmp_path, monkeypatch):
    root = tmp_path / "hub"
    root.mkdir()
    build(root)
    from huggingface_hub import constants
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(root))
    return root


def plan_for(tool, select):
    repos = [tool.PruneRepo(r, {}) for r in tool.load_repos([])]
    for pr in repos:
        for n in [pr.node, *pr.node.descendants()]:
            n.selected = select(pr.repo.qualified, n)
    return tool.Plan(repos)


def payload(cache):
    return cache / "blobs" / XET[:2] / XET


def test_pruning_one_repo_keeps_a_payload_another_links(cache):
    tool = load_tool()
    plan = plan_for(tool, lambda q, n: q == "org/a" and n.kind == "rev" and "11111111" in n.label)
    assert plan.freed == 0                  # own.bin is still linked by revision 2; shared.bin by repo b
    assert any("shared payload(s) stay" in w for w in plan.warnings)
    plan.execute(log=lambda *_: None)
    assert (cache / "models--org--b" / "snapshots" / ("3" * 40) / "shared.bin").read_bytes() == SHARED
    assert payload(cache).is_file()


def test_pruning_every_link_collects_the_payload(cache):
    tool = load_tool()
    plan = plan_for(tool, lambda q, n: n.kind == "repo")
    assert plan.freed == len(SHARED) + len(OWN)
    plan.execute(log=lambda *_: None)
    assert not payload(cache).exists()
    assert not payload(cache).with_name(XET + ".refs").exists()


def test_doctor_finds_what_an_unaware_delete_leaves(cache, capsys):
    tool = load_tool()
    payload(cache).chmod(0o600)
    payload(cache).unlink()                 # what a realpath-resolving prune of repo a did
    out = tool.shared_report(tool.load_repos([]))
    assert [r.qualified for r, _, _ in out["lost"]] == ["org/a", "org/b"]
    assert "Lost files" in capsys.readouterr().out


def test_unaware_prune_destroyed_the_other_repos_copy(cache):
    """The failure the fix is for, kept as a check that the tests above can see it: the tool before the shared
    store resolved blobs by realpath, so pruning repo a's revision unlinked the payload repo b reads."""
    old = Path(os.environ.get("HFCACHE_PRE_SHARED", ""))
    if not old.is_file():
        pytest.skip("set HFCACHE_PRE_SHARED to a pre-fix tools/hfcache to run")
    tool = load_tool(old)
    plan = plan_for(tool, lambda q, n: q == "org/a" and n.kind == "rev" and "11111111" in n.label)
    plan.execute(log=lambda *_: None)
    assert not (cache / "models--org--b" / "snapshots" / ("3" * 40) / "shared.bin").exists()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
