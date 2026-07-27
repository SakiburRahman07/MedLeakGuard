# SPDX-License-Identifier: Apache-2.0
"""Dataset-specific preparation helpers for locally obtained public data."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

import pandas as pd

from medleakguard.config import AuditConfig

ISIC2016_KAGGLE_REF = "mahmudulhasantasin/isic-2016-original-dataset"
ISIC2016_SOURCE_URI = (
    "https://www.kaggle.com/datasets/mahmudulhasantasin/isic-2016-original-dataset"
)
ISIC2016_DATASET_ID = "isic2016_kaggle_v1"
ISIC2016_SOURCE_VERSION = "Kaggle version 1 (updated 2024-04-14)"
ISIC2016_LICENSE = "CC0-1.0"

_ISIC_ID = re.compile(r"^ISIC_\d{7}$")


class _SplitLayout(TypedDict):
    images: str
    masks: str
    labels: str
    expected: int


_SPLIT_LAYOUT: dict[str, _SplitLayout] = {
    "train": {
        "images": "ISBI2016_ISIC_Part1_Training_Data",
        "masks": "ISBI2016_ISIC_Part1_Training_GroundTruth",
        "labels": "ISBI2016_ISIC_Part3B_Training_GroundTruth.csv",
        "expected": 900,
    },
    "test": {
        "images": "ISBI2016_ISIC_Part1_Test_Data",
        "masks": "ISBI2016_ISIC_Part1_Test_GroundTruth",
        "labels": "ISBI2016_ISIC_Part3B_Test_GroundTruth.csv",
        "expected": 379,
    },
}


@dataclass(frozen=True, slots=True)
class Isic2016Preparation:
    """Summary of a prepared ISIC 2016 manifest."""

    manifest_path: Path
    archive_root: Path
    samples: int
    masks: int
    split_counts: dict[str, int]
    label_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable preparation summary."""

        return {
            "manifest": str(self.manifest_path),
            "archive_root": str(self.archive_root),
            "samples": self.samples,
            "masks": self.masks,
            "split_counts": self.split_counts,
            "label_counts": self.label_counts,
        }


def _locate_isic2016_root(data_root: Path) -> Path:
    data_root = data_root.expanduser().resolve()
    if not data_root.is_dir():
        raise ValueError(f"ISIC 2016 data root does not exist or is not a directory: {data_root}")

    training_label = str(_SPLIT_LAYOUT["train"]["labels"])
    candidates = sorted(
        {
            path.parent.resolve()
            for path in data_root.rglob(training_label)
            if path.is_file() and (path.parent / str(_SPLIT_LAYOUT["test"]["labels"])).is_file()
        }
    )
    if not candidates:
        raise ValueError(
            "could not find the extracted Kaggle ISIC 2016 layout under "
            f"{data_root}; expected {training_label} and "
            f"{_SPLIT_LAYOUT['test']['labels']} in the same directory"
        )
    if len(candidates) > 1:
        locations = ", ".join(str(path) for path in candidates)
        raise ValueError(
            "multiple ISIC 2016 archive roots were found; pass the intended extracted "
            f"directory explicitly: {locations}"
        )
    return candidates[0]


def _read_isic2016_labels(path: Path) -> pd.DataFrame:
    try:
        frame = pd.read_csv(path, header=None, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"ISIC 2016 ground-truth file is empty: {path}") from exc
    if frame.shape[1] != 2:
        raise ValueError(
            f"ISIC 2016 ground truth must contain exactly two columns, found "
            f"{frame.shape[1]} in {path}"
        )
    frame.columns = ["sample_id", "label"]
    frame["sample_id"] = frame["sample_id"].str.strip()
    frame["label"] = frame["label"].str.strip().str.lower()
    if not frame.empty and (
        frame.iloc[0]["sample_id"].lower() in {"image", "sample_id", "id"}
        and frame.iloc[0]["label"].lower() in {"label", "diagnosis", "class"}
    ):
        frame = frame.iloc[1:].reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"ISIC 2016 ground-truth file has no data rows: {path}")

    invalid_ids = sorted(
        value for value in frame["sample_id"].unique() if not _ISIC_ID.fullmatch(value)
    )
    if invalid_ids:
        raise ValueError(
            f"ISIC 2016 ground truth contains invalid image identifiers in {path}; "
            f"expected ISIC_ followed by seven digits"
        )
    invalid_labels = sorted(set(frame["label"]) - {"benign", "malignant"})
    if invalid_labels:
        raise ValueError(
            f"ISIC 2016 ground truth contains unsupported labels in {path}: "
            f"{', '.join(invalid_labels)}"
        )
    duplicated = frame["sample_id"].duplicated(keep=False)
    if duplicated.any():
        raise ValueError(
            f"ISIC 2016 ground truth contains {int(duplicated.sum())} duplicate identifiers "
            f"in {path}"
        )
    return frame.sort_values("sample_id").reset_index(drop=True)


def _index_images(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        raise ValueError(f"ISIC 2016 image directory is missing: {directory}")
    paths = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}
    )
    indexed: dict[str, Path] = {}
    for path in paths:
        sample_id = path.stem
        if sample_id in indexed:
            raise ValueError(f"duplicate ISIC 2016 image identifier: {sample_id}")
        indexed[sample_id] = path.resolve()
    return indexed


def _index_masks(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        raise ValueError(f"ISIC 2016 segmentation-mask directory is missing: {directory}")
    indexed: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() != ".png":
            continue
        if not path.stem.endswith("_Segmentation"):
            raise ValueError(f"unexpected ISIC 2016 segmentation-mask filename: {path.name}")
        sample_id = path.stem.removesuffix("_Segmentation")
        if sample_id in indexed:
            raise ValueError(f"duplicate ISIC 2016 segmentation mask: {sample_id}")
        indexed[sample_id] = path.resolve()
    return indexed


def _require_matching_ids(
    expected: set[str],
    observed: set[str],
    *,
    description: str,
    split: str,
) -> None:
    missing = sorted(expected - observed)
    extra = sorted(observed - expected)
    if not missing and not extra:
        return
    details = []
    if missing:
        details.append(f"{len(missing)} missing ({', '.join(missing[:3])})")
    if extra:
        details.append(f"{len(extra)} unlabelled ({', '.join(extra[:3])})")
    raise ValueError(
        f"ISIC 2016 {split} {description} do not match the ground truth: " + "; ".join(details)
    )


def prepare_isic2016_manifest(
    data_root: str | Path,
    output_path: str | Path,
    *,
    strict_counts: bool = True,
) -> Isic2016Preparation:
    """Create a canonical manifest from the extracted Kaggle ISIC 2016 archive.

    The audit manifest contains the 1,279 dermoscopic JPEGs. Segmentation masks are
    validated as paired annotations but are not treated as independent samples.
    """

    archive_root = _locate_isic2016_root(Path(data_root))
    records: list[dict[str, Any]] = []
    mask_count = 0

    for split, layout in _SPLIT_LAYOUT.items():
        labels = _read_isic2016_labels(archive_root / layout["labels"])
        expected_count = layout["expected"]
        if strict_counts and len(labels) != expected_count:
            raise ValueError(
                f"ISIC 2016 {split} ground truth has {len(labels)} rows; "
                f"the Kaggle version 1 archive is expected to have {expected_count}"
            )

        images = _index_images(archive_root / layout["images"])
        masks = _index_masks(archive_root / layout["masks"])
        expected_ids = set(labels["sample_id"])
        _require_matching_ids(expected_ids, set(images), description="images", split=split)
        _require_matching_ids(
            expected_ids, set(masks), description="segmentation masks", split=split
        )
        mask_count += len(masks)

        for row in labels.itertuples(index=False):
            sample_id = str(row.sample_id)
            records.append(
                {
                    "sample_id": sample_id,
                    "path": str(images[sample_id]),
                    "dataset_id": ISIC2016_DATASET_ID,
                    "split": split,
                    "label": str(row.label),
                    "modality": "dermoscopy",
                    "source_uri": ISIC2016_SOURCE_URI,
                    "source_version": ISIC2016_SOURCE_VERSION,
                    "license": ISIC2016_LICENSE,
                    "segmentation_mask_available": True,
                }
            )

    manifest = pd.DataFrame.from_records(records)
    duplicated = manifest["sample_id"].duplicated(keep=False)
    if duplicated.any():
        raise ValueError(
            f"ISIC 2016 train/test data contain {int(duplicated.sum())} non-unique image IDs"
        )

    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output, index=False)
    split_counts = {
        str(key): int(value) for key, value in manifest["split"].value_counts().sort_index().items()
    }
    label_counts = {
        str(key): int(value) for key, value in manifest["label"].value_counts().sort_index().items()
    }
    return Isic2016Preparation(
        manifest_path=output,
        archive_root=archive_root,
        samples=len(manifest),
        masks=mask_count,
        split_counts=split_counts,
        label_counts=label_counts,
    )


def build_isic2016_config(
    manifest_path: str | Path,
    output_dir: str | Path,
    *,
    seed: int = 42,
) -> AuditConfig:
    """Build the conservative audit configuration used by the ISIC 2016 CLI."""

    return AuditConfig.model_validate(
        {
            "input": {
                "manifest": Path(manifest_path).expanduser().resolve(),
                "dataset_id": ISIC2016_DATASET_ID,
            },
            "privacy": {"mode": "hash", "thumbnails": False},
            "verification": {"multi_orientation": False},
            "audit": {
                "entity_columns": [],
                "metadata_fields": ["dataset_id", "modality"],
                "shortcut_test": False,
                "permutation_count": 0,
            },
            "splitting": {
                "mode": "repair",
                "ratios": {
                    "train": 900 / 1279,
                    "test": 379 / 1279,
                },
                "hard_identity_columns": [],
                "locked_test": True,
                "conflict_policy": "quarantine",
            },
            "reporting": {"title": "MedLeakGuard ISIC 2016 Leakage Audit"},
            "runtime": {
                "output_dir": Path(output_dir).expanduser().resolve(),
                "seed": seed,
            },
        }
    )
