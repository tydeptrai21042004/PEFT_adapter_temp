# Source-root and folder file-count audit

## Enforced policies

1. No repository directory contains more than **100 direct regular files**.
2. No directory named `src` contains more than **100 files recursively**.

The second policy is the strict interpretation requested for the source tree.

## Final source-root result

| Source root | Recursive files | Limit | Status |
|---|---:|---:|---|
| `source_roots/models/src` | 56 | 100 | PASS |
| `source_roots/runtime/src` | 44 | 100 | PASS |
| `source_roots/data/src` | 32 | 100 | PASS |
| `source_roots/core/src` | 17 | 100 | PASS |

- Source roots checked: **4**
- Source-root violations: **0**
- Largest recursive source root: **56 / 100**
- Legacy top-level `src/`: **removed**

## Direct-directory result

- Directories checked: **68**
- Direct-file violations: **0**
- Largest direct-file directory: **19 files**
- Busiest directory: `source_roots/data/src/dt1d_unified/data/vit/vtab_datasets`

## Commands

```bash
python scripts/check_folder_file_limits.py
python run.py verify
python run.py test
python scripts/run_quality_gate.py
```

Boundary tests verify that a recursive `src` tree with exactly 100 files passes and one with 101 files fails.
