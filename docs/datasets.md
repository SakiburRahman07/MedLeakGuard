# Dataset preparation and licenses

MedLeakGuard never downloads restricted datasets. Obtain each dataset through its official
channel, comply with its terms, and record its version, source URL/DOI, and license in the
manifest.

- **ISIC 2019:** join the permitted image ground truth with lesion metadata, retain `image`
  and `lesion_id`, then use `configs/isic2019.yaml`.
- **HAM10000 versus ISIC:** create one canonical manifest and distinguish sources with
  `dataset_id`; use `configs/ham_isic_overlap.yaml`.
- **NIH ChestX-ray14:** retain the official patient index in `patient_id`; use
  `configs/nih_metadata.yaml`.

Do not commit images, manifests containing identifiers, access credentials, or raw audit
outputs. The synthetic demo is the only bundled/reproducible data source.

