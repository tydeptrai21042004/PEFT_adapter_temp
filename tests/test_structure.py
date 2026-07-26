from __future__ import annotations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONCERN_LOCATIONS = {
    "configs": ROOT / "source_roots/core/src/dt1d_unified/configs",
    "data": ROOT / "source_roots/data/src/dt1d_unified/data",
    "models": ROOT / "source_roots/models/src/dt1d_unified/models",
    "engine": ROOT / "source_roots/runtime/src/dt1d_unified/engine",
    "solver": ROOT / "source_roots/runtime/src/dt1d_unified/solver",
    "utils": ROOT / "source_roots/runtime/src/dt1d_unified/utils",
    "runners": ROOT / "source_roots/runtime/src/dt1d_unified/runners",
    "tools": ROOT / "source_roots/runtime/src/dt1d_unified/tools",
}


def test_concern_first_schema_is_preserved_across_source_roots():
    assert set(CONCERN_LOCATIONS) == {"configs", "data", "engine", "models", "solver", "utils", "runners", "tools"}
    assert all(path.is_dir() for path in CONCERN_LOCATIONS.values())
    assert not (ROOT / "families").exists()


def test_cnn_and_vit_live_under_each_shared_concern():
    for concern, base in sorted(CONCERN_LOCATIONS.items()):
        namespaces = {p.name for p in base.iterdir() if p.is_dir() and not p.name.startswith("__")}
        assert namespaces == {"cnn", "vit"}, (concern, namespaces)


def test_no_nested_legacy_repositories():
    forbidden = {"experiments", "repo_a", "repo_b", "1D-DT-ADAPTER-main", "hcc-vit-main"}
    assert forbidden.isdisjoint({p.name for p in ROOT.iterdir()})


def test_no_oversized_top_level_src_directory():
    assert not (ROOT / "src").exists()


def test_exactly_four_concern_based_source_roots():
    roots = ROOT / "source_roots"
    assert {p.name for p in roots.iterdir() if p.is_dir()} == {"core", "data", "models", "runtime"}
    for name in ("core", "data", "models", "runtime"):
        assert (roots / name / "src").is_dir()
