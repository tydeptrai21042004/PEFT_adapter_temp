from __future__ import annotations

import compileall
import tomllib
from pathlib import Path

import dt1d_unified

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOTS = (
    ROOT / "source_roots/core/src",
    ROOT / "source_roots/data/src",
    ROOT / "source_roots/models/src",
    ROOT / "source_roots/runtime/src",
)


def test_python_sources_compile_cleanly(tmp_path):
    assert all(compileall.compile_dir(path, quiet=1, force=True) for path in SOURCE_ROOTS)
    assert compileall.compile_dir(ROOT / "tests", quiet=1, force=True)


def test_pyproject_declares_cli_and_multi_root_setup_map():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["scripts"]["dt1d-unified"] == "dt1d_unified.cli:main"
    setup_text = (ROOT / "setup.py").read_text(encoding="utf-8")
    for path in ("source_roots/core/src", "source_roots/data/src", "source_roots/models/src", "source_roots/runtime/src"):
        assert path in setup_text.replace('" / "', '/') or path.split('/')[1] in setup_text
    assert 'package_data={"dt1d_unified": ["registry.json"]}' in setup_text


def test_package_surface_exports_canonical_proposal():
    assert dt1d_unified.__version__ == "2.0.0"
    assert dt1d_unified.DT1DAdapter.__module__ == "dt1d_unified.proposal.dt1d"
    assert dt1d_unified.HCCTokenAdapter.__module__ == "dt1d_unified.proposal.dt1d"


def test_required_runtime_files_are_present():
    required = [
        ROOT / "run.py",
        ROOT / "pyproject.toml",
        ROOT / "setup.py",
        ROOT / "source_roots/core/src/dt1d_unified/registry.json",
        ROOT / "source_roots/core/src/dt1d_unified/proposal/dt1d.py",
        ROOT / "scripts/run_quality_gate.py",
    ]
    assert all(path.is_file() for path in required)
