# Configuration

Configuration is strict: unknown keys fail validation. Paths resolve relative to the YAML
file. `input` accepts one `manifest` or one `folder`; `data_root` controls relative image
paths.

## Manifest normalization

`input.column_mapping` maps source columns to canonical names. `path_from_sample_id: true`
constructs image paths from `sample_id` and `path_extension`. `one_hot_label_columns`
converts an exactly-one-active ISIC-style label row to a class name; zero/multiple active
classes remain missing and are reported.

Dates are parsed as UTC. Accepted split names are `train`, `val`, `test`, and `quarantine`;
common aliases are normalized and custom aliases may be configured.

`configs/isic2016.yaml` consumes the manifest produced by `prepare-isic2016`. It locks the
official test samples and uses only train/test destinations in the original 900/379
proportion. No patient or lesion hard-identity column is configured because the Kaggle
archive does not provide those fields.

## Privacy

`privacy.mode` is `hash` by default. Set `MEDLEAKGUARD_ID_KEY` for stable cross-run
pseudonyms. `drop` suppresses entity identifiers. `plain` is an explicit sensitive-data
choice. `export_paths` and `thumbnails` default to false.

DICOM tags are read only through `privacy.dicom_allowlist`. Default identifiers are used
for graph auditing but HMAC-pseudonymized before export. Multi-frame pixel comparison is
reported unavailable.

## Detection thresholds

Defaults use perceptual Hamming distance 6 plus SSIM 0.98 or NCC 0.99 for a hard near-image
edge. Distance 10 plus SSIM/NCC 0.90 remains soft. These are starting values, not universal
medical-imaging thresholds. Calibrate them on untouched, modality-specific pairs.

Exact hashes use efficient grouping. pHash/dHash use a BK-tree. Embeddings use FAISS when
installed or scikit-learn nearest neighbors. All-pairs comparison is not a default path.

## Performance and resumability

`runtime.workers: 0` automatically uses the available logical CPUs; set it to `1` for the
serial reference path. `runtime.cache_mode` is `reuse` by default. `refresh` recomputes every
detector stage, while `off` also disables resumable verification-part writes.
`progress_interval_seconds` controls verification progress and ETA messages in `run.log`.

`verification.image_cache_mb` is a total budget divided between workers for exact decoded
arrays. `verification.chunk_size` controls ordered work and checkpoint chunks. Neither option
changes detector evidence. Fingerprint, candidate, and verification caches use independent
configuration hashes, so reporting or splitting changes do not force image decoding or
SSIM/NCC to run again. A changed source invalidates its fingerprint and affected pairs.

## Splitting

Ratios default to 70/15/15. Generate mode ignores existing assignment preference; repair
mode minimizes moves before balance. Configured identities and hard image/derivation edges
are indivisible. A label-conflict component quarantines by default. Locked-test and
forward-time rules are opt-in.
