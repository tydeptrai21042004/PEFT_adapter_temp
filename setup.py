"""Setuptools package map for the split source-root layout."""
from __future__ import annotations

from pathlib import Path
from setuptools import find_namespace_packages, setup

ROOT = Path(__file__).resolve().parent
SOURCE_ROOTS = (
    ROOT / "source_roots/core/src",
    ROOT / "source_roots/data/src",
    ROOT / "source_roots/models/src",
    ROOT / "source_roots/runtime/src",
)

packages: list[str] = []
package_dir: dict[str, str] = {}
for source_root in SOURCE_ROOTS:
    for package in find_namespace_packages(where=str(source_root)):
        if package == "dt1d_unified" and source_root != SOURCE_ROOTS[0]:
            continue
        path = source_root.joinpath(*package.split("."))
        packages.append(package)
        package_dir[package] = path.relative_to(ROOT).as_posix()

setup(
    packages=sorted(set(packages)),
    package_dir=package_dir,
    package_data={"dt1d_unified": ["registry.json"]},
    include_package_data=True,
)
