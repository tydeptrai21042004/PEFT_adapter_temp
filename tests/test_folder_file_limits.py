from __future__ import annotations

from pathlib import Path

import pytest

from dt1d_unified.common.file_limits import (
    DEFAULT_MAX_FILES,
    directory_file_counts,
    find_file_limit_violations,
    find_source_root_limit_violations,
    source_root_file_counts,
)

ROOT = Path(__file__).resolve().parents[1]


def test_release_has_no_directory_over_100_direct_files():
    assert find_file_limit_violations(ROOT, max_files=DEFAULT_MAX_FILES) == []


def test_release_has_no_src_root_over_100_recursive_files():
    assert find_source_root_limit_violations(ROOT, max_files=DEFAULT_MAX_FILES) == []


def test_exact_source_root_counts_are_all_below_limit():
    counts = source_root_file_counts(ROOT)
    assert len(counts) == 4
    assert {item.path.as_posix() for item in counts} == {
        "source_roots/core/src",
        "source_roots/data/src",
        "source_roots/models/src",
        "source_roots/runtime/src",
    }
    assert max(item.recursive_files for item in counts) <= DEFAULT_MAX_FILES


def test_current_busiest_direct_directory_is_below_limit():
    counts = directory_file_counts(ROOT)
    assert counts
    assert counts[0].direct_files <= DEFAULT_MAX_FILES


def test_direct_file_limit_boundary_allows_exactly_100(tmp_path: Path):
    directory = tmp_path / "exactly_100"
    directory.mkdir()
    for index in range(100):
        (directory / f"file_{index:03d}.txt").write_text("ok", encoding="utf-8")
    assert find_file_limit_violations(tmp_path, max_files=100) == []


def test_direct_file_limit_rejects_101(tmp_path: Path):
    directory = tmp_path / "too_many"
    directory.mkdir()
    for index in range(101):
        (directory / f"file_{index:03d}.txt").write_text("bad", encoding="utf-8")
    violations = find_file_limit_violations(tmp_path, max_files=100)
    assert [(item.path.as_posix(), item.direct_files) for item in violations] == [("too_many", 101)]


def test_recursive_src_limit_allows_exactly_100(tmp_path: Path):
    source_root = tmp_path / "component" / "src"
    nested = source_root / "package" / "nested"
    nested.mkdir(parents=True)
    for index in range(100):
        (nested / f"file_{index:03d}.py").write_text("pass\n", encoding="utf-8")
    assert find_source_root_limit_violations(tmp_path, max_files=100) == []


def test_recursive_src_limit_rejects_101(tmp_path: Path):
    source_root = tmp_path / "component" / "src"
    nested = source_root / "package" / "nested"
    nested.mkdir(parents=True)
    for index in range(101):
        (nested / f"file_{index:03d}.py").write_text("pass\n", encoding="utf-8")
    violations = find_source_root_limit_violations(tmp_path, max_files=100)
    assert [(item.path.as_posix(), item.recursive_files) for item in violations] == [
        ("component/src", 101)
    ]


def test_negative_limits_are_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="non-negative"):
        find_file_limit_violations(tmp_path, max_files=-1)
    with pytest.raises(ValueError, match="non-negative"):
        find_source_root_limit_violations(tmp_path, max_files=-1)
