from __future__ import annotations
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _StripImports(ast.NodeTransformer):
    def visit_Import(self, node):
        return None

    def visit_ImportFrom(self, node):
        return None


def semantic_digest_without_imports(path: Path) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree = _StripImports().visit(tree)
    ast.fix_missing_locations(tree)
    payload = ast.dump(tree, include_attributes=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def test_canonical_proposal_is_exact_preserved_copy():
    manifest = json.loads((ROOT / "INTEGRITY_MANIFEST.json").read_text())
    item = manifest["canonical_proposal"]
    assert item["exact_copy"] is True
    assert digest(ROOT / item["new"]) == item["sha256"]


def test_baseline_implementations_are_exact_or_import_only_migrations():
    manifest = json.loads((ROOT / "INTEGRITY_MANIFEST.json").read_text())
    assert len(manifest["baseline_exact_copies"]) == 30
    for item in manifest["baseline_exact_copies"]:
        runtime = ROOT / item["new"]
        assert digest(runtime) == item["runtime_sha256"], item
        assert semantic_digest_without_imports(runtime) == item["semantic_sha256_without_imports"], item
        assert item["preservation"] in {"exact_copy", "namespace_imports_only"}
        if item["preservation"] == "exact_copy":
            assert item["exact_copy"] is True
            assert item["runtime_sha256"] == item["original_sha256"]
        else:
            assert item["exact_copy"] is False


def test_original_entrypoint_references_are_exact_copies():
    manifest = json.loads((ROOT / "INTEGRITY_MANIFEST.json").read_text())
    for item in manifest["preserved_original_entrypoints"]:
        assert item["exact_copy"] is True, item
        assert digest(ROOT / item["new"]) == item["sha256"], item


def test_cnn_proposal_reference_is_exact_copy():
    manifest = json.loads((ROOT / "INTEGRITY_MANIFEST.json").read_text())
    item = manifest["cnn_proposal_reference"]
    assert item["exact_copy"] is True
    assert digest(ROOT / item["new"]) == item["sha256"]
