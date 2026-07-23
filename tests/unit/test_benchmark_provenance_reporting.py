# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from medleakguard.benchmark import (
    IMAGE_TRANSFORMS,
    _best_threshold,
    _ece,
    create_contaminated_dataset,
    run_benchmark,
)
from medleakguard.fingerprints import file_sha256
from medleakguard.pipeline import Auditor


def test_contamination_injector_ground_truth(tmp_path: Path) -> None:
    manifest, truth = create_contaminated_dataset(
        tmp_path,
        size=20,
        contamination_rate=0.01,
        seed=3,
        calibration_fraction=0.2,
        development_fraction=0.3,
    )
    frame = pd.read_csv(manifest)
    pairs = pd.read_csv(truth)
    assert set(IMAGE_TRANSFORMS) <= set(pairs["contamination_type"])
    assert {"calibration", "development", "test"} >= set(pairs["partition"])
    assert len(frame) == 20 + len(IMAGE_TRANSFORMS)
    assert (
        0
        <= _best_threshold(
            pairs["is_positive"].to_numpy(), pairs["is_positive"].astype(float).to_numpy()
        )
        <= 1
    )
    assert (
        _ece(
            pairs["is_positive"].astype(float).to_numpy(),
            pairs["is_positive"].astype(float).to_numpy(),
        )
        == 0
    )


def test_provenance_has_output_hashes(tmp_path: Path, manifest_factory) -> None:
    _, _, config = manifest_factory(count=4, duplicate=True)
    config.runtime.output_dir = tmp_path / "run"
    result = Auditor(config).run()
    provenance = json.loads(result.outputs["provenance"].read_text(encoding="utf-8"))
    assert provenance["package_version"] == "0.1.0"
    assert provenance["configuration_sha256"] == config.config_hash()
    assert provenance["output_hashes"]
    assert provenance["manifest_content_sha256"]
    assert "provenance" not in provenance["output_hashes"]
    for name, digest in provenance["output_hashes"].items():
        assert file_sha256(result.outputs[name]) == digest


def test_plain_mode_warning(tmp_path: Path, manifest_factory) -> None:
    _, _, config = manifest_factory(count=2, privacy_mode="plain")
    config.runtime.output_dir = tmp_path / "plain"
    Auditor(config).ingest()
    assert "Privacy mode is plain" in (config.runtime.output_dir / "run.log").read_text(
        encoding="utf-8"
    )


def test_run_controlled_benchmark(tmp_path: Path, manifest_factory) -> None:
    _, _, config = manifest_factory(count=2)
    config.benchmark.enabled = True
    config.benchmark.sizes = [12]
    config.benchmark.contamination_rates = [0.01]
    config.benchmark.output_dir = tmp_path / "benchmark"
    config.audit.shortcut_test = False
    config.splitting.local_iterations = 0
    result = run_benchmark(config)
    metrics = pd.read_csv(result)
    scalability = pd.read_csv(config.benchmark.output_dir / "scalability_metrics.csv")
    assert set(IMAGE_TRANSFORMS) == set(metrics["contamination_type"])
    assert {"precision", "recall", "f1", "average_precision", "ece"} <= set(metrics.columns)
    assert scalability.loc[0, "generated_candidates"] >= scalability.loc[0, "verified_pairs"]
    assert bool(scalability.loc[0, "fingerprint_cache_hit"])
    assert scalability.loc[0, "cached_fingerprint_seconds"] > 0
    summary = json.loads(
        (config.benchmark.output_dir / "benchmark_summary.json").read_text(encoding="utf-8")
    )
    assert summary["runs"] == 1
