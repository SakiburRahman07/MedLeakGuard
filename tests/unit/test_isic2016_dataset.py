# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from PIL import Image
from typer.testing import CliRunner

from medleakguard.cli import app
from medleakguard.datasets import (
    ISIC2016_DATASET_ID,
    build_isic2016_config,
    prepare_isic2016_manifest,
)


def _write_isic2016_fixture(root: Path) -> Path:
    archive = root / "download" / "isic 2016"
    splits = {
        "Training": [
            ("ISIC_0000000", "benign"),
            ("ISIC_0000001", "malignant"),
        ],
        "Test": [("ISIC_0000003", "benign")],
    }
    for split, rows in splits.items():
        image_dir = archive / f"ISBI2016_ISIC_Part1_{split}_Data"
        mask_dir = archive / f"ISBI2016_ISIC_Part1_{split}_GroundTruth"
        image_dir.mkdir(parents=True)
        mask_dir.mkdir(parents=True)
        for index, (sample_id, _) in enumerate(rows):
            Image.new("RGB", (24, 18), color=(30 + index * 60, 50, 80)).save(
                image_dir / f"{sample_id}.jpg"
            )
            Image.new("L", (24, 18), color=255).save(mask_dir / f"{sample_id}_Segmentation.png")
        label_path = archive / f"ISBI2016_ISIC_Part3B_{split}_GroundTruth.csv"
        pd.DataFrame(rows).to_csv(label_path, index=False, header=False)
    return root / "download"


def test_prepare_isic2016_manifest_from_nested_kaggle_layout(tmp_path: Path) -> None:
    data_root = _write_isic2016_fixture(tmp_path)
    output = tmp_path / "prepared" / "manifest.csv"
    prepared = prepare_isic2016_manifest(data_root, output, strict_counts=False)

    frame = pd.read_csv(output)
    assert prepared.samples == 3
    assert prepared.masks == 3
    assert prepared.split_counts == {"test": 1, "train": 2}
    assert prepared.label_counts == {"benign": 2, "malignant": 1}
    assert set(frame["dataset_id"]) == {ISIC2016_DATASET_ID}
    assert set(frame["split"]) == {"train", "test"}
    assert set(frame["label"]) == {"benign", "malignant"}
    assert frame["path"].map(lambda value: Path(value).is_absolute()).all()
    assert frame["segmentation_mask_available"].all()
    assert prepared.to_dict()["manifest"] == str(output.resolve())


def test_isic2016_strict_counts_and_pair_validation(tmp_path: Path) -> None:
    data_root = _write_isic2016_fixture(tmp_path)
    with pytest.raises(ValueError, match="expected to have 900"):
        prepare_isic2016_manifest(data_root, tmp_path / "strict.csv")

    missing_mask = next(data_root.rglob("ISIC_0000003_Segmentation.png"))
    missing_mask.unlink()
    with pytest.raises(ValueError, match="segmentation masks do not match"):
        prepare_isic2016_manifest(
            data_root,
            tmp_path / "missing-mask.csv",
            strict_counts=False,
        )


def test_isic2016_rejects_invalid_labels_and_layout(tmp_path: Path) -> None:
    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    with pytest.raises(ValueError, match="could not find"):
        prepare_isic2016_manifest(empty_root, tmp_path / "missing.csv", strict_counts=False)

    data_root = _write_isic2016_fixture(tmp_path / "invalid")
    labels = next(data_root.rglob("ISBI2016_ISIC_Part3B_Test_GroundTruth.csv"))
    labels.write_text("ISIC_0000003,unknown\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported labels"):
        prepare_isic2016_manifest(data_root, tmp_path / "invalid.csv", strict_counts=False)


def test_build_isic2016_config_preserves_official_test(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("sample_id,path,dataset_id\n", encoding="utf-8")
    config = build_isic2016_config(manifest, tmp_path / "output", seed=17)
    assert config.input.manifest == manifest.resolve()
    assert config.runtime.output_dir == (tmp_path / "output").resolve()
    assert config.runtime.seed == 17
    assert config.splitting.locked_test
    assert config.splitting.hard_identity_columns == []
    assert config.audit.entity_columns == []
    assert sum(config.splitting.ratios.values()) == pytest.approx(1.0)


def test_isic2016_cli_runs_partial_fixture(tmp_path: Path) -> None:
    data_root = _write_isic2016_fixture(tmp_path)
    output = tmp_path / "audit"
    result = CliRunner().invoke(
        app,
        [
            "isic2016",
            "--data-root",
            str(data_root),
            "--output",
            str(output),
            "--allow-partial",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "3 images" in result.output
    assert (output / "audit_report.html").is_file()
    assert (output / ".private" / "isic2016_source_manifest.csv").is_file()
