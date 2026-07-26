from __future__ import annotations
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOTS = [
    ROOT / "source_roots/core/src",
    ROOT / "source_roots/data/src",
    ROOT / "source_roots/models/src",
    ROOT / "source_roots/runtime/src",
]
ENV = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, SOURCE_ROOTS))}


def test_cli_lists_both_families():
    result = subprocess.run([sys.executable, "-m", "dt1d_unified.cli", "list"], cwd=ROOT, env=ENV, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert "CNN baselines" in result.stdout
    assert "VIT baselines" in result.stdout
    assert "lora_conv" in result.stdout
    assert "adapter-pfeiffer" in result.stdout


def test_doctor_is_callable():
    result = subprocess.run([sys.executable, "-m", "dt1d_unified.cli", "doctor"], cwd=ROOT, env=ENV, text=True, capture_output=True)
    assert "torch" in result.stdout
    assert result.returncode in (0, 1)
