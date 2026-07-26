# DT1D-Unified

A single research repository for the DT1D / finite weighted h-Hartley–cosine proposal and the complete CNN and ViT baseline sets from the two supplied projects.

This version uses a **concern-first structure**. There is one configuration package, one data package, one engine package, one model package, one solver package, one utility package, one runner package, and one tools package. CNN and ViT appear only as sub-namespaces where their implementations genuinely differ.

## Repository structure

The Python namespace remains unified as `dt1d_unified`, but the physical source is divided into four installable roots so no `src/` tree exceeds 100 files recursively:

```text
DT1D-Unified/
├── source_roots/
│   ├── core/src/dt1d_unified/
│   │   ├── configs/{cnn,vit}/
│   │   ├── proposal/
│   │   ├── common/
│   │   ├── cli.py
│   │   └── registry.py
│   ├── data/src/dt1d_unified/
│   │   └── data/{cnn,vit}/
│   ├── models/src/dt1d_unified/
│   │   └── models/{cnn,vit}/
│   └── runtime/src/dt1d_unified/
│       ├── engine/{cnn,vit}/
│       ├── solver/{cnn,vit}/
│       ├── utils/{cnn,vit}/
│       ├── runners/{cnn,vit}/
│       └── tools/{cnn,vit}/
├── configs/
├── tests/
├── scripts/
├── docs/
├── setup.py
├── run.py
└── pyproject.toml
```

Recursive source-root counts in this release are:

| Source root | Files recursively |
|---|---:|
| `source_roots/models/src` | 56 |
| `source_roots/runtime/src` | 44 |
| `source_roots/data/src` | 32 |
| `source_roots/core/src` | 17 |

All four roots install into the same `dt1d_unified` package. CNN and ViT remain sub-namespaces under each shared concern; there are no independent nested repositories.

## Proposal preservation

The single canonical implementation is:

```text
source_roots/core/src/dt1d_unified/proposal/dt1d.py
```

It is byte-identical to the supplied proposal source. It contains:

- `DT1DAdapter` for CNN feature maps with shape `(B, C, H, W)`;
- `HCCTokenAdapter` for ViT token sequences with shape `(B, N, D)`.

The merge does not change:

- the finite weighted h-Hartley–cosine kernel;
- effective support `2M + 3`;
- group-shared coefficient rule;
- height and width axial branches;
- dilation branches;
- static axis–scale softmax routing;
- L1 kernel normalization;
- grouped pointwise bottleneck;
- scalar residual gate;
- patch-token reshaping;
- class-token preservation.

CNN and ViT compatibility modules both import this same implementation, so there is no second trainable proposal definition.

## Baselines preserved

### CNN routes

```text
full
linear
prompt
conv
adapter
bam
residual
ssf
lora_conv
bitfit
sidetune
```

### ViT routes

```text
finetune
linear
partial-1
partial-2
partial-4
tinytl-bias
prompt
prompt+bias
prompt-noupdate
cls
cls-reinit
cls+prompt
cls-reinit+prompt
adapter-pfeiffer
side
```

Fourteen baseline/backbone files remain byte-identical. Sixteen ViT files require namespace-only import rewrites after the move; an AST verifier removes import statements and confirms that every remaining class, function, constant, and tensor operation is unchanged. No compatibility subtrees are kept in the runtime package.

Source integrity is recorded in:

```text
INTEGRITY_MANIFEST.json
```

## Installation

### Linux

```bash
bash scripts/setup_linux.sh
```

### Windows PowerShell

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup_windows.ps1
```

### Manual setup

```bash
python -m venv .venv
```

Linux:

```bash
source .venv/bin/activate
```

Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the core package, tests, and ViT dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[test,vit]"
```

Optional VTAB dependencies:

```bash
python -m pip install -r requirements-vtab.txt
```

## Repository checks

Check dependencies:

```bash
python run.py doctor
```

Verify the shared structure and source hashes:

```bash
python run.py verify
```

Run all automated tests:

```bash
python run.py test
```

The 221-test suite uses synthetic tensors and tiny local models. It does not download datasets or pretrained checkpoints.

## Unified command interface

List all proposal aliases and baselines:

```bash
python run.py list
```

### CNN training

Show the complete CNN arguments:

```bash
python run.py train --family cnn -- --help
```

DT1D example:

```bash
python run.py train --family cnn -- \
  --backbone resnet18 \
  --weights DEFAULT \
  --tuning_method hcc \
  --dataset flowers102 \
  --data_path /path/to/data \
  --output_dir outputs/cnn/flowers102/resnet18/dt1d
```

CNN baseline example:

```bash
python run.py train --family cnn -- \
  --backbone resnet18 \
  --weights DEFAULT \
  --tuning_method lora_conv \
  --dataset flowers102 \
  --data_path /path/to/data \
  --output_dir outputs/cnn/flowers102/resnet18/lora_conv
```

### ViT training

Show the ViT arguments:

```bash
python run.py train --family vit -- --help
```

DT1D example:

```bash
python run.py train --family vit -- \
  --config-file configs/vit/finetune/flowers_hcc_adapter_hcc.yaml
```

VPT example:

```bash
python run.py train --family vit -- \
  --config-file configs/vit/prompt/flowers_vpt.yaml
```

Linear-probe example:

```bash
python run.py train --family vit -- \
  --config-file configs/vit/linear/flowers.yaml
```

## Output layout

Both model families use one result root:

```text
outputs/
├── cnn/<dataset>/<backbone>/<method>/<seed>/
└── vit/<dataset>/<backbone>/<method>/<seed>/
```

## Test coverage

The repository verifies:

- one shared concern-first package structure;
- no `families/` hierarchy or nested legacy repositories;
- CNN and ViT namespaces under every shared root;
- exact proposal source hash;
- exact preserved baseline and backbone hashes;
- proposal forward and backward behavior;
- kernel support and normalization;
- CNN and ViT adapter parity;
- ViT class-token preservation;
- standalone CNN baseline forward/backward behavior;
- all 11 CNN training routes;
- all 15 ViT transfer routes;
- CLI listing, diagnostics, and repository verification.

Datasets and pretrained checkpoints are intentionally not included.

## Expanded verification release

This release includes **211 automated tests** and a separate clean-process package quality gate.

```bash
python run.py verify
python run.py test
python scripts/run_quality_gate.py
```

The test suite covers the proposal operator, every registered CNN and ViT route, configuration files, local dataset utilities, gradient and optimizer behavior, checkpoint restoration, metrics, command handling, package metadata, and source integrity.

The quality gate builds and installs a wheel in an isolated temporary directory. See:

- `docs/TESTING.md`
- `docs/RUNNABILITY_AND_COMPATIBILITY.md`
- `docs/DT1D_Unified_Run_and_Test_Guide.docx`

Full training still requires the appropriate real dataset and pretrained model weights. The automated checks do not download either.

## Directory file-count policy

The release enforces a maximum of **100 direct regular files per directory**.
The count is not recursive: descendant files belong to their own directories,
while a recursive count would make the repository root contain every project
file and would not measure whether individual folders are overcrowded.

Run the dedicated audit with:

```bash
python scripts/check_folder_file_limits.py
```

The same policy is also enforced by:

```bash
python run.py verify
python run.py test
python scripts/run_quality_gate.py
```
