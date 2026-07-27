# Dataset preparation and licenses

MedLeakGuard never downloads restricted datasets. Obtain each dataset through its official
channel, comply with its terms, and record its version, source URL/DOI, and license in the
manifest.

- **Kaggle ISIC 2016:** download and extract
  `mahmudulhasantasin/isic-2016-original-dataset`, then run
  `medleakguard prepare-isic2016 --data-root data/isic2016 --manifest
  data/isic2016/medleakguard_manifest.csv`. Use `configs/isic2016.yaml`, or run the combined
  `medleakguard isic2016 --data-root data/isic2016 --output outputs/isic2016` command.
- **ISIC 2019:** join the permitted image ground truth with lesion metadata, retain `image`
  and `lesion_id`, then use `configs/isic2019.yaml`.
- **HAM10000 versus ISIC:** create one canonical manifest and distinguish sources with
  `dataset_id`; use `configs/ham_isic_overlap.yaml`.
- **NIH ChestX-ray14:** retain the official patient index in `patient_id`; use
  `configs/nih_metadata.yaml`.

Do not commit images, manifests containing identifiers, access credentials, or raw audit
outputs. The synthetic demo is the only bundled/reproducible data source.

## Kaggle ISIC 2016 adapter

The adapter recognizes the archive's nested `isic 2016` directory automatically. It requires:

- `ISBI2016_ISIC_Part1_Training_Data` with 900 JPEG images;
- `ISBI2016_ISIC_Part1_Test_Data` with 379 JPEG images;
- the matching Part 1 training and test segmentation-mask directories;
- the Part 3B training and test classification ground-truth CSV files.

The two ground-truth CSVs are headerless and contain an ISIC image identifier followed by
`benign` or `malignant`. Preparation verifies identifiers, labels, counts, JPEG/mask pairing,
train/test uniqueness, and archive completeness. The canonical source manifest records the
official split, diagnosis label, dermoscopy modality, Kaggle dataset version, source URL, and
CC0 license declaration.

Segmentation masks are annotations derived from their corresponding images, so they are
validated but are not added as independent audit samples. The Kaggle archive does not provide
patient or lesion identifiers. Patient-level and lesion-level independence therefore remain
unavailable checks even when no duplicate image crosses the official train/test split.

For small development fixtures only, `--allow-partial` disables the expected 900/379 count
check. Do not use that option when reporting results for the full dataset.
