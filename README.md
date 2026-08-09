# MedLeakGuard

MedLeakGuard detects medical-imaging dataset leakage before it inflates an evaluation or
invalidates a comparison. It combines file, decoded-pixel, perceptual, identity, temporal,
label, metadata, and provenance evidence in an auditable graph, then generates or repairs
splits without breaking high-confidence components.

[![CI](https://github.com/GITHUB_USERNAME/medleakguard/actions/workflows/ci.yml/badge.svg)](https://github.com/GITHUB_USERNAME/medleakguard/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GITHUB_USERNAME/medleakguard/blob/main/notebooks/MedLeakGuard_Colab.ipynb)

> MedLeakGuard is research software. It is not a clinical device and an audit is not a
> regulatory-compliance certificate.

## Major capabilities

- Exact raw-file and canonical decoded-pixel hashes.
- pHash/dHash candidate search through a BK-tree; optional wHash and embeddings.
- SSIM/NCC verification plus optional orientation, ORB, FAISS, and ResNet-18 evidence.
- Patient, lesion, exam, study, series, temporal, label, path, shortcut, cross-dataset, and
  provenance audits.
- Typed hard/soft evidence graph with deterministic component-safe split generation/repair.
- HMAC pseudonyms by default and no report thumbnails.
- Deterministic multicore fingerprinting and verification with incremental resumable caches.
- Self-contained HTML, Parquet/CSV/JSON outputs, controlled benchmarks, and provenance.

## Create a virtual environment and install

Python 3.10 or newer is required. Run the commands from the repository root so the
environment is created at `.venv` and remains isolated from other Python projects.

### Windows PowerShell

```powershell
Set-Location D:\SoftwareX\MedLeakGuard
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

If PowerShell blocks activation, allow the script for the current terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

If Windows reports `Unable to create process`, the environment still points
to a Python installation that was removed or is no longer accessible. Install
Python 3.10 or newer, preserve the old environment, and recreate it:

```powershell
Rename-Item .venv .venv-broken
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Only remove `.venv-broken` after the new environment passes the tests.

### Linux or macOS

```bash
cd /path/to/MedLeakGuard
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

The prompt normally displays `(.venv)` while the environment is active. Use `deactivate`
to leave it. In a later terminal, activate the existing environment again rather than
recreating it:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux or macOS
source .venv/bin/activate
```

For a runtime-only installation, replace the development install with
`python -m pip install -e .`. Optional extras can be installed as needed:

```bash
python -m pip install -e ".[dicom]"       # DICOM headers and available pixel decoders
python -m pip install -e ".[opencv]"      # ORB verification
python -m pip install -e ".[embeddings]"  # optional ResNet-18 candidate evidence
```

Optional stacks are imported only when enabled. An unavailable optional feature returns an
actionable error rather than silently changing the audit.

## Five-minute local demo

With the virtual environment active:

```bash
medleakguard --version
medleakguard --help
medleakguard demo --output outputs/demo
```

The expected version for this release is `0.1.0`. Open `outputs/demo/audit_report.html`
after completion. The demo needs no account, download, medical dataset, GPU, or external
service.

## Audit the Kaggle ISIC 2016 dataset

The repository now has a dedicated adapter for the
[ISIC 2016 Original Dataset](https://www.kaggle.com/datasets/mahmudulhasantasin/isic-2016-original-dataset).
The Kaggle archive contains 900 official training images, 379 official test images, matching
segmentation masks, and benign/malignant ground truth. MedLeakGuard validates all four parts
but audits only the 1,279 dermoscopic JPEGs; segmentation masks are paired annotations, not
independent samples.

Install and authenticate the Kaggle CLI, then download the archive:

```powershell
python -m pip install kaggle
kaggle auth login
kaggle datasets download -d mahmudulhasantasin/isic-2016-original-dataset `
  -p data/isic2016 --unzip
```

After the download, prepare and run the complete audit:

```powershell
medleakguard prepare-isic2016 --data-root data/isic2016 `
  --manifest data/isic2016/medleakguard_manifest.csv
medleakguard validate --config configs/isic2016.yaml
medleakguard run --config configs/isic2016.yaml
```

Or prepare and run it in one command:

```powershell
medleakguard isic2016 --data-root data/isic2016 --output outputs/isic2016
```

Open `outputs/isic2016/audit_report.html` when the run finishes. The adapter preserves and
locks the official test split, records the Kaggle source/version/license, checks that every
label has a JPEG and segmentation mask, and rejects incomplete archives by default.

The Kaggle copy does not contain patient or lesion identifiers. MedLeakGuard therefore
reports those independence checks as unavailable. Image duplicate auditing can reveal
content overlap, but it cannot certify that the official split is patient-independent.

## Verify that the project is working

Run the complete quality and test suite from the activated virtual environment:

```bash
ruff check .
ruff format --check .
mypy src/medleakguard
pytest
python -m build
```

Pytest assigns every run a unique project-local `.pytest-run-*` temporary
directory and disables its nonessential disk cache. This avoids Windows
permission errors caused by an inaccessible system temporary directory,
stale cache, or a previous process owning the prior test directory. The
directories are disposable and excluded from Git. You do not need to run the
tests as Administrator.

For v0.1.0, the current suite contains 43 passing tests and enforces at least 85% core
coverage. A successful run reports no Ruff or mypy errors, all tests passing, and a wheel
plus source archive under `dist/`.

For a shorter end-to-end check:

```bash
medleakguard --version
medleakguard --help
medleakguard demo --output outputs/demo
```

The demo is working when `outputs/demo/audit_report.html` and the documented CSV, JSON, and
Parquet outputs are present and nonempty.

## Run the current quick benchmark

Regenerate the benchmark after changing code so its outputs correspond to the current
implementation:

```bash
medleakguard benchmark --config configs/benchmark_quick.yaml
```

The updated quick profile runs controlled contamination at 1% and 5% and writes:

- `outputs/benchmark_quick/benchmark_metrics.csv`;
- `outputs/benchmark_quick/scalability_metrics.csv`;
- `outputs/benchmark_quick/benchmark_summary.json`.

The paper profile retains the requested 1k, 5k, 10k, and 25k scalability sizes:

```bash
medleakguard benchmark --config configs/benchmark_paper.yaml
```

The paper profile is intentionally compute-intensive.

## Run HAM10000 efficiently

Prepare a canonical manifest at `data/ham10000/medleakguard_manifest.csv`, then run the
optimized profile without changing the detector policy:

```powershell
medleakguard validate --config configs/ham10000_optimized.yaml
medleakguard run --config configs/ham10000_optimized.yaml
```

`workers: 0` uses the available logical CPUs. Progress, throughput, and ETA are written to
`outputs/ham10000/run.log`. Repeating the command reuses unchanged fingerprints, candidates,
and verified pairs. Compatible chunks from an interrupted run are also resumed.

For a fresh timing run, set `runtime.cache_mode: refresh`. For the deterministic serial
reference, also set `runtime.workers: 1`. Do not disable verification or reduce the Hamming
radius merely to obtain a faster paper result, because those settings alter the method. CUDA
is not used for core SSIM/NCC in this release because the accelerated path is required to
produce finding-equivalent output.

## CLI and Python

```bash
medleakguard validate --config configs/demo.yaml
medleakguard run --config configs/demo.yaml
medleakguard isic2016 --data-root data/isic2016 --output outputs/isic2016
medleakguard benchmark --config configs/benchmark_quick.yaml
```

Stage commands are `validate`, `ingest`, `fingerprint`, `audit`, `split`, `report`, `run`,
`demo`, `prepare-isic2016`, `isic2016`, and `benchmark`.

```python
from medleakguard import AuditConfig, Auditor

config = AuditConfig.from_yaml("configs/demo.yaml")
result = Auditor(config).run()
print(result.report_path)
```

## Canonical input schema

Required columns are `sample_id`, `path`, and `dataset_id`. Optional columns are `split`,
`label`, `patient_id`, `lesion_id`, `exam_id`, `study_id`, `series_id`, `instance_id`,
`institution_id`, `device_id`, `modality`, `acquisition_datetime`, `source_uri`,
`source_version`, `license`, `parent_sample_id`, and `derived_from`.

CSV, JSON, JSONL, and Parquet manifests are supported, as are generic folders containing
JPEG, PNG, BMP, TIFF, or DICOM files. Relative image paths resolve against `data_root` when
set, otherwise against the manifest. Missing patient identifiers are reported as unavailable
evidence; they never imply patient independence.

See [configuration documentation](docs/configuration.md) for strict validation, ISIC
normalization, timestamp, DICOM, and threshold details.

## Outputs

Every complete run writes:

- `resolved_config.yaml`, `canonical_manifest.parquet`, `fingerprints.parquet`,
  `candidates.parquet`, and `verified_pairs.parquet`;
- `findings.csv`, `duplicate_clusters.csv`, `entity_fragmentation.csv`, and
  `cross_dataset_overlap.csv`;
- `split_metrics.json`, `audit_summary.json`, `safe_splits.csv`, and
  `provenance_manifest.json`;
- `audit_report.html`, `figures/`, validation/conflict records, and `run.log`.

Empty-but-applicable tables retain their schema. The report separates leakage from domain
shift and exposes SCR, fragmentation, edge, conflict, completeness, size, balance, movement,
quarantine, and runtime metrics rather than an opaque score.

## Privacy

`privacy.mode: hash` is the default. Identifiers are pseudonymized with HMAC-SHA-256 using
`MEDLEAKGUARD_ID_KEY`. If unset, a restricted `.private/id_key` is created inside the run
directory; preserve it for stable pseudonyms. The key is excluded from ZIPs and Git.

`drop` removes configured entity values. `plain` must be explicitly configured and emits a
warning. Reports omit raw paths and thumbnails by default. DICOM header access uses an
allowlist; DICOM PHI is not exported. Audits make no external API calls.

## Dataset and license policy

MedLeakGuard does not download, redistribute, or bypass access controls for ISIC, HAM10000,
NIH ChestX-ray14, or other datasets. Users must obtain data lawfully and retain upstream
licenses. The ISIC 2016 adapter prepares a local Kaggle download without copying images into
the repository or public outputs. Synthetic fixtures are Apache-2.0.

## Benchmarks and experiments

```bash
scripts/reproduce_quick.sh
# Paper-scale runs require local data/compute:
scripts/reproduce_paper.sh
```

Controlled benchmarks inject known byte, pixel, transform, entity, label, path, and
cross-dataset contamination. Calibration/development pairs are separate from untouched test
pairs. Result tables are generated from actual output files.

The optional ISIC model-impact experiment compares identical ResNet-18 training under naive
image-level and lesion-safe splits; it is an impact study, not a state-of-the-art claim. No
result is supplied unless the permitted local data and computation are actually available.

## Limitations

- Threshold defaults are conservative starting points and require modality-specific calibration.
- v0.1.0 supports single-frame DICOM pixels only when a local decoder handles the transfer syntax.
- Arbitrary 3D or multi-frame volumetric near-duplicate detection is future work.
- Embeddings are candidate evidence, never automatic proof.
- Soft-edge chains remain reviewable and do not silently merge hard split components.
- Metadata audits cannot establish independence for missing identifiers.

## Citation and license

Citation metadata are in [CITATION.cff](CITATION.cff). Release archiving guidance is in
[docs/releasing.md](docs/releasing.md). Licensed under Apache-2.0; see [LICENSE](LICENSE).
