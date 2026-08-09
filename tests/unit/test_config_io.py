# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from medleakguard.config import AuditConfig
from medleakguard.io import ingest_manifest


def test_config_yaml_resolution_and_hash(tmp_path: Path, manifest_factory) -> None:
    _, manifest, _ = manifest_factory()
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "input": {"manifest": manifest.name},
                "runtime": {"output_dir": "run", "seed": 11},
            }
        ),
        encoding="utf-8",
    )
    config = AuditConfig.from_yaml(config_path)
    assert config.input.manifest == manifest.resolve()
    assert config.runtime.output_dir == (tmp_path / "run").resolve()
    assert config.config_hash() == config.config_hash()
    assert config.runtime.resolved_workers >= 1


def test_stage_hashes_ignore_unrelated_and_performance_settings(manifest_factory) -> None:
    _, _, config = manifest_factory()
    fingerprint_hash = config.stage_hash("fingerprint")
    verification_hash = config.stage_hash("verification")
    config.reporting.title = "A different report"
    config.splitting.local_iterations += 1
    config.verification.image_cache_mb += 64
    config.verification.chunk_size += 1
    assert config.stage_hash("fingerprint") == fingerprint_hash
    assert config.stage_hash("verification") == verification_hash
    config.verification.hard_ssim -= 0.01
    assert config.stage_hash("verification") != verification_hash


def test_config_rejects_unknown_and_invalid_ratio(manifest_factory) -> None:
    _, manifest, _ = manifest_factory()
    with pytest.raises(ValidationError, match="extra_forbidden"):
        AuditConfig.model_validate({"input": {"manifest": manifest}, "unknown": True})
    with pytest.raises(ValidationError, match="sum to 1"):
        AuditConfig.model_validate(
            {"input": {"manifest": manifest}, "splitting": {"ratios": {"train": 0.8}}}
        )


@pytest.mark.parametrize("suffix", [".json", ".jsonl", ".parquet"])
def test_manifest_formats_and_schema(tmp_path: Path, manifest_factory, suffix: str) -> None:
    frame, _, config = manifest_factory(count=4)
    path = tmp_path / f"manifest{suffix}"
    if suffix == ".json":
        path.write_text(json.dumps({"samples": frame.to_dict(orient="records")}), encoding="utf-8")
    elif suffix == ".jsonl":
        frame.to_json(path, orient="records", lines=True)
    else:
        frame.to_parquet(path, index=False)
    config.input.manifest = path
    result = ingest_manifest(config)
    assert len(result.manifest) == 4
    assert not result.errors
    assert result.available_checks["entity:patient_id"]


def test_isic_mapping_and_one_hot(tmp_path: Path, manifest_factory) -> None:
    frame, _, config = manifest_factory(count=2)
    source = pd.DataFrame(
        {
            "image": frame["sample_id"],
            "MEL": [1, 0],
            "NV": [0, 1],
        }
    )
    manifest = tmp_path / "isic.csv"
    source.to_csv(manifest, index=False)
    config.input.manifest = manifest
    config.input.data_root = Path(frame.iloc[0]["path"]).parent
    config.input.column_mapping = {"image": "sample_id"}
    config.input.one_hot_label_columns = ["MEL", "NV"]
    config.input.path_from_sample_id = True
    config.input.path_extension = ".png"
    # Rename fixture files to the mapped sample IDs.
    for _, row in frame.iterrows():
        Path(row["path"]).rename(config.input.data_root / f"{row['sample_id']}.png")
    result = ingest_manifest(config)
    assert result.manifest["label"].tolist() == ["MEL", "NV"]
    assert not result.errors


def test_validation_reports_duplicate_missing_and_corrupt(tmp_path: Path, manifest_factory) -> None:
    frame, manifest, config = manifest_factory(count=3, corrupt=True)
    frame.loc[1, "sample_id"] = frame.loc[0, "sample_id"]
    frame.loc[0, "path"] = str(tmp_path / "missing.png")
    frame.to_csv(manifest, index=False)
    result = ingest_manifest(config)
    codes = {issue.code for issue in result.issues}
    assert {"duplicate_sample_id", "missing_file", "decode_failed"} <= codes
    assert result.errors


def test_folder_discovery(tmp_path: Path, manifest_factory) -> None:
    frame, _, config = manifest_factory(count=3)
    config.input = config.input.model_copy(
        update={"manifest": None, "folder": Path(frame.iloc[0]["path"]).parent}
    )
    result = ingest_manifest(config)
    assert len(result.manifest) == 3
    assert set(result.manifest["dataset_id"]) == {"dataset"}
