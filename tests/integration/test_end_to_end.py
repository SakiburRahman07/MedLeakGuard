# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from medleakguard import AuditConfig, Auditor
from medleakguard.demo import create_demo_dataset, write_demo_config
from medleakguard.fingerprints import file_sha256


def test_demo_generator_is_deterministic(tmp_path: Path) -> None:
    first_manifest, first_truth = create_demo_dataset(tmp_path / "first", seed=123)
    second_manifest, second_truth = create_demo_dataset(tmp_path / "second", seed=123)
    first = pd.read_csv(first_manifest)
    second = pd.read_csv(second_manifest)
    first["path"] = first["path"].map(lambda value: Path(value).name)
    second["path"] = second["path"].map(lambda value: Path(value).name)
    pd.testing.assert_frame_equal(first, second)
    first_images = sorted((tmp_path / "first" / "data").rglob("*.*"))
    second_images = sorted((tmp_path / "second" / "data").rglob("*.*"))
    assert [path.relative_to(tmp_path / "first") for path in first_images] == [
        path.relative_to(tmp_path / "second") for path in second_images
    ]
    assert [file_sha256(path) for path in first_images] == [
        file_sha256(path) for path in second_images
    ]
    assert first_truth.read_text(encoding="utf-8") == second_truth.read_text(encoding="utf-8")


@pytest.mark.integration
def test_complete_demo_outputs_and_privacy(tmp_path: Path) -> None:
    source = tmp_path / "source"
    manifest, truth = create_demo_dataset(source, seed=42)
    config_path = write_demo_config(source, manifest, tmp_path / "output", seed=42)
    result = Auditor(AuditConfig.from_yaml(config_path)).run()
    required = {
        "resolved_config",
        "canonical_manifest",
        "fingerprints",
        "candidates",
        "verified_pairs",
        "findings",
        "duplicate_clusters",
        "entity_fragmentation",
        "cross_dataset_overlap",
        "split_metrics",
        "audit_summary",
        "safe_splits",
        "provenance",
        "report",
        "run_log",
    }
    assert required <= result.outputs.keys()
    assert all(
        result.outputs[name].is_file() and result.outputs[name].stat().st_size for name in required
    )
    summary = json.loads(result.outputs["audit_summary"].read_text(encoding="utf-8"))
    assert summary["samples"] > 30
    assert {"L0", "L1", "L2", "L3", "L5", "L6", "L7"} <= set(summary["metrics"]["finding_counts"])
    safe = pd.read_csv(result.outputs["safe_splits"])
    assert safe.groupby("component_id")["safe_split"].nunique().max() == 1
    public_text = "\n".join(
        [
            result.report_path.read_text(encoding="utf-8"),
            result.outputs["run_log"].read_text(encoding="utf-8"),
            result.outputs["findings"].read_text(encoding="utf-8"),
            result.outputs["safe_splits"].read_text(encoding="utf-8"),
        ]
    )
    assert "PATIENT_SECRET" not in public_text
    assert "LESION_SECRET" not in public_text
    assert "SAMPLE_SECRET" not in public_text
    assert json.loads(truth.read_text(encoding="utf-8"))["pairs"]
    assert "RAW_SAMPLE" not in result.outputs["verified_pairs"].read_bytes().decode(
        "latin-1", errors="ignore"
    )


def test_stage_methods(tmp_path: Path, manifest_factory) -> None:
    _, _, config = manifest_factory(count=4)
    config.runtime.output_dir = tmp_path / "stage_output"
    auditor = Auditor(config)
    assert not auditor.validate().errors
    assert auditor.ingest().stat().st_size > 0
    assert auditor.fingerprint().stat().st_size > 0
    assert auditor.fingerprint().stat().st_size > 0
    assert "cache_hit=True" in (config.runtime.output_dir / "run.log").read_text(encoding="utf-8")


def test_complete_run_reuses_detector_stages_after_reporting_change(
    tmp_path: Path, manifest_factory
) -> None:
    _, _, config = manifest_factory(count=6, duplicate=True)
    config.runtime.output_dir = tmp_path / "resumable"
    config.runtime.workers = 1
    first = Auditor(config).run()
    first_findings = pd.read_csv(first.outputs["findings"])
    config.reporting.title = "Changed title only"
    second = Auditor(config).run()
    second_findings = pd.read_csv(second.outputs["findings"])
    pd.testing.assert_frame_equal(first_findings, second_findings)
    assert second.metrics["fingerprint_records_reused"] == 6
    assert second.metrics["candidate_cache_hit"]
    assert second.metrics["verification_cache_hits"] == second.metrics["verified_pairs"]
    assert second.metrics["verification_computed_pairs"] == 0


def test_corrupt_verification_cache_is_recomputed(tmp_path: Path, manifest_factory) -> None:
    _, _, config = manifest_factory(count=5, duplicate=True)
    config.runtime.output_dir = tmp_path / "corrupt_cache"
    config.runtime.workers = 1
    first = Auditor(config).run()
    first.outputs["verified_pairs"].write_text("not parquet", encoding="utf-8")
    for part in (config.runtime.output_dir / ".cache" / "verification").glob("*.parquet"):
        part.write_text("not parquet", encoding="utf-8")
    second = Auditor(config).run()
    assert second.metrics["verification_cache_hits"] == 0
    assert second.metrics["verification_computed_pairs"] == second.metrics["verified_pairs"]
