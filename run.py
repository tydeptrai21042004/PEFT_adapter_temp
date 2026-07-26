#!/usr/bin/env python3
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SOURCE_ROOTS = (
    ROOT / "source_roots" / "core" / "src",
    ROOT / "source_roots" / "data" / "src",
    ROOT / "source_roots" / "models" / "src",
    ROOT / "source_roots" / "runtime" / "src",
)
for source_root in reversed(SOURCE_ROOTS):
    value = str(source_root)
    if value not in sys.path:
        sys.path.insert(0, value)

from dt1d_unified.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
