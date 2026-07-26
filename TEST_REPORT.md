# DT1D-Unified verification report

## Final status

- Automated pytest suite: **221 passed**
- Skipped tests: **0**
- Failed tests: **0**
- Proposal source integrity: **passed**
- Preserved baseline/backbone semantic integrity: **30/30 passed**
- CNN training routes: **11/11 constructed and forwarded**
- ViT transfer routes: **15/15 constructed and forwarded**
- Python source compilation: **passed**
- Wheel build from four source roots: **passed**
- Isolated wheel installation: **passed**
- Isolated proposal/registry import smoke test: **passed**
- Recursive `src` roots checked: **4**
- Largest recursive source root: **56 files**
- Recursive source-root limit: **passed**
- Directories checked for direct-file limit: **68**
- Largest direct-file count: **19**
- Overall quality gate: **passed**

## Source-root counts

| Source root | Recursive files |
|---|---:|
| `source_roots/models/src` | 56 |
| `source_roots/runtime/src` | 44 |
| `source_roots/data/src` | 32 |
| `source_roots/core/src` | 17 |

## Commands used

```bash
python scripts/check_folder_file_limits.py
python run.py verify
python run.py test
python scripts/run_quality_gate.py
```

## Covered test areas

1. Proposal input validation and invalid configurations.
2. Axis, dilation, padding, grouping, routing and effective support `2M + 3`.
3. CNN and token forward/backward paths, gradients, optimizer steps and checkpoint round trips.
4. All CNN and ViT baseline routes on synthetic local models.
5. Configuration, dataset, metric and CLI behavior.
6. Integrity hashes and import-only semantic preservation checks.
7. Four-root namespace import behavior and package installation.
8. Direct-directory file limits.
9. Recursive `src` limits, including exact-100 and 101-file boundary cases.
10. Wheel creation and isolated installed-package imports.

## Preservation statement

The physical source roots changed, but the canonical proposal source and manifest-tracked baseline implementations were moved without changing their tensor mathematics. The root package only gained namespace-path extension required to expose one installed `dt1d_unified` namespace from the four physical source roots.

## Limits

The verification environment does not contain target datasets or pretrained checkpoints. The report verifies software runnability, packaging and source preservation, not final benchmark accuracy.
