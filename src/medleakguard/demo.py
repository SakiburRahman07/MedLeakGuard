# SPDX-License-Identifier: Apache-2.0
"""Deterministic, download-free demonstration dataset."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageEnhance, ImageFilter


def _medical_style_image(seed: int, label: str, size: int = 96) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:size, :size]
    center_x = size * (0.45 + rng.uniform(-0.08, 0.08))
    center_y = size * (0.48 + rng.uniform(-0.08, 0.08))
    radius_x = size * (0.14 + rng.uniform(0.02, 0.08))
    radius_y = size * (0.12 + rng.uniform(0.02, 0.08))
    distance = ((x - center_x) / radius_x) ** 2 + ((y - center_y) / radius_y) ** 2
    base = 45 + 30 * np.sin(x / 13) + 25 * np.cos(y / 17)
    lesion = np.exp(-distance * (1.4 if label == "benign" else 0.8))
    irregular = 1 + 0.18 * np.sin(
        np.arctan2(y - center_y, x - center_x) * (5 if label == "malignant" else 3)
    )
    image = base + lesion * irregular * (100 if label == "benign" else 150)
    image += rng.normal(0, 4, (size, size))
    return cast(np.ndarray, np.clip(image, 0, 255).astype(np.uint8))


def create_demo_dataset(root: Path, seed: int = 42) -> tuple[Path, Path]:
    """Create a synthetic dataset, manifest, and independent ground truth."""

    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    ground_truth: dict[str, Any] = {"seed": seed, "pairs": [], "entity_crossings": []}
    splits = ["train", "val", "test"]
    for index in range(30):
        label = "malignant" if (index // 2) % 3 == 0 else "benign"
        image = _medical_style_image(seed + index, label)
        path = data_dir / f"image_{index:03d}.png"
        Image.fromarray(image, mode="L").save(path, optimize=False)
        patient = f"PATIENT_SECRET_{index // 2:03d}"
        lesion = f"LESION_SECRET_{index // 2:03d}"
        split = splits[index % len(splits)]
        records.append(
            {
                "sample_id": f"SAMPLE_SECRET_{index:03d}",
                "path": str(path),
                "dataset_id": "synthetic_a" if index < 20 else "synthetic_b",
                "split": split,
                "label": label,
                "patient_id": patient,
                "lesion_id": lesion,
                "exam_id": f"EXAM_SECRET_{index:03d}",
                "study_id": f"STUDY_SECRET_{index:03d}",
                "series_id": f"SERIES_SECRET_{index:03d}",
                "institution_id": "site_north" if index % 2 else "site_south",
                "device_id": f"scanner_{index % 3}",
                "modality": "synthetic_dermoscopy",
                "acquisition_datetime": f"2024-01-{index + 1:02d}T10:00:00Z",
                "source_uri": "https://example.invalid/medleakguard-synthetic",
                "source_version": "1",
                "license": "Apache-2.0",
                "parent_sample_id": "",
                "derived_from": "",
            }
        )
        if index % 2 == 1:
            ground_truth["entity_crossings"].append(
                {
                    "entity_type": "patient_id",
                    "sample_a": f"SAMPLE_SECRET_{index - 1:03d}",
                    "sample_b": f"SAMPLE_SECRET_{index:03d}",
                }
            )

    def derived_record(
        source_index: int,
        suffix: str,
        path: Path,
        dataset_id: str,
        split: str,
        label: str | None = None,
    ) -> dict[str, Any]:
        source = records[source_index]
        return {
            **source,
            "sample_id": f"SAMPLE_SECRET_{suffix}",
            "path": str(path),
            "dataset_id": dataset_id,
            "split": split,
            "label": label or source["label"],
            "parent_sample_id": source["sample_id"],
            "derived_from": source["sample_id"],
        }

    raw_path = data_dir / "renamed_cross_dataset_copy.png"
    shutil.copyfile(Path(records[0]["path"]), raw_path)
    records.append(derived_record(0, "RAW_COPY", raw_path, "synthetic_b", "test"))
    ground_truth["pairs"].append(
        {
            "sample_a": records[0]["sample_id"],
            "sample_b": "SAMPLE_SECRET_RAW_COPY",
            "type": "byte_copy",
        }
    )

    pixel_path = data_dir / "pixel_resave.bmp"
    with Image.open(records[1]["path"]) as source:
        source.save(pixel_path, format="BMP")
    records.append(derived_record(1, "PIXEL_COPY", pixel_path, "synthetic_a", "test"))
    ground_truth["pairs"].append(
        {
            "sample_a": records[1]["sample_id"],
            "sample_b": "SAMPLE_SECRET_PIXEL_COPY",
            "type": "lossless_resave",
        }
    )

    recompressed_path = data_dir / "jpeg_recompressed.jpg"
    with Image.open(records[2]["path"]) as source:
        source.save(recompressed_path, format="JPEG", quality=82)
    records.append(derived_record(2, "JPEG_COPY", recompressed_path, "synthetic_a", "val"))
    ground_truth["pairs"].append(
        {
            "sample_a": records[2]["sample_id"],
            "sample_b": "SAMPLE_SECRET_JPEG_COPY",
            "type": "jpeg_recompression",
        }
    )

    resized_path = data_dir / "resized_copy.png"
    with Image.open(records[3]["path"]) as source:
        source.resize((112, 112), Image.Resampling.LANCZOS).save(resized_path)
    conflicting_label = "malignant" if records[3]["label"] == "benign" else "benign"
    records.append(
        derived_record(
            3,
            "RESIZED_COPY",
            resized_path,
            "synthetic_b",
            "val",
            label=conflicting_label,
        )
    )
    ground_truth["pairs"].append(
        {
            "sample_a": records[3]["sample_id"],
            "sample_b": "SAMPLE_SECRET_RESIZED_COPY",
            "type": "resize",
            "label_conflict": True,
        }
    )

    transformed_path = data_dir / "bright_blurred_copy.png"
    with Image.open(records[4]["path"]) as source:
        transformed = (
            ImageEnhance.Contrast(source).enhance(1.08).filter(ImageFilter.GaussianBlur(0.5))
        )
        transformed.save(transformed_path)
    records.append(derived_record(4, "TRANSFORMED_COPY", transformed_path, "synthetic_b", "test"))
    ground_truth["pairs"].append(
        {
            "sample_a": records[4]["sample_id"],
            "sample_b": "SAMPLE_SECRET_TRANSFORMED_COPY",
            "type": "contrast_blur",
        }
    )

    leaked_dir = data_dir / "diagnosis_malignant"
    leaked_dir.mkdir(exist_ok=True)
    leaked_path = leaked_dir / "target_malignant_case.png"
    shutil.copyfile(Path(records[6]["path"]), leaked_path)
    leaked = derived_record(6, "PATH_LEAK", leaked_path, "synthetic_a", "val")
    leaked["non_feature_note"] = "confirmed_malignant_target"
    records.append(leaked)
    ground_truth["path_leak_sample"] = leaked["sample_id"]

    manifest = pd.DataFrame(records)
    manifest_path = root / "demo_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    ground_truth_path = root / "ground_truth.json"
    ground_truth_path.write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")
    return manifest_path, ground_truth_path


def write_demo_config(root: Path, manifest_path: Path, output_dir: Path, seed: int = 42) -> Path:
    """Write the resolved-input demo profile used by CLI and tests."""

    config = {
        "input": {"manifest": str(manifest_path)},
        "privacy": {"mode": "hash", "thumbnails": False, "export_paths": False},
        "verification": {
            "multi_orientation": True,
            "hard_ssim": 0.97,
            "soft_ssim": 0.88,
        },
        "audit": {
            "forward_time": False,
            "shortcut_test": True,
            "permutation_count": 20,
            "target_tokens": ["malignant", "benign"],
            "non_feature_fields": ["non_feature_note"],
        },
        "splitting": {"mode": "repair", "conflict_policy": "quarantine", "local_iterations": 50},
        "runtime": {"output_dir": str(output_dir), "seed": seed},
    }
    path = root / "demo_resolved_input.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path
