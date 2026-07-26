from pathlib import Path
from dt1d_unified.common.verify import verify_repository


def test_repository_verifier_passes():
    root = Path(__file__).resolve().parents[1]
    assert verify_repository(root) == []
