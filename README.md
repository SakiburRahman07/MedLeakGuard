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
- Self-contained HTML, Parquet/CSV/JSON outputs, controlled benchmarks, and provenance.

## Five-minute local demo

Python 3.10 or newer is required.

```bash
python -m pip install -e .
medleakguard demo --output outputs/demo
```

Open `outputs/demo/audit_report.html`. The demo needs no account, download, dataset, GPU, or
external service.

## Installation

```bash
python -m pip install .
python -m pip install ".[dicom]"       # DICOM headers and available pixel decoders
python -m pip install ".[opencv]"      # ORB verification
python -m pip install ".[embeddings]"  # optional ResNet-18 candidate evidence
python -m pip install ".[dev]"         # contributors
```

Optional stacks are imported only when enabled. An unavailable optional feature returns an
actionable error rather than silently changing the audit.

## CLI and Python

```bash
medleakguard validate --config configs/demo.yaml
medleakguard run --config configs/demo.yaml
medleakguard benchmark --config configs/benchmark_quick.yaml
```

Stage commands are `validate`, `ingest`, `fingerprint`, `audit`, `split`, `report`, `run`,
`demo`, and `benchmark`.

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

- `resolved_config.yaml`, `canonical_manifest.parquet`, and `fingerprints.parquet`;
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
NIH ChestX-ray14, or other datasets. Users must obtain data lawfully, retain upstream
licenses, and prepare canonical manifests. Synthetic fixtures are Apache-2.0.

## Benchmarks and experiments

```bash
scripts/reproduce_quick.sh
# Paper-scale runs require local data/compute:
scripts/reproduce_paper.sh
```

Controlled benchmarks inject known byte, pixel, transform, entity, label, path, and
cross-dataset contamination. Calibration/development pairs are separate from untouched test
pairs. Result tables are generated from actual output files.

The optional ISIC model-impact experiment compares identical ResNet-18 training under naïve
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

