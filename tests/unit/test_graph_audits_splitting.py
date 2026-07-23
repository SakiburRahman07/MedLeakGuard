# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pandas as pd
import pytest

from medleakguard.audits import run_audits
from medleakguard.graph import build_evidence_graph
from medleakguard.io import ingest_manifest
from medleakguard.splitting import SplitConflictError, generate_safe_splits
from medleakguard.verification import VerificationResult


def test_graph_audits_and_safe_split(manifest_factory) -> None:
    frame, manifest_path, config = manifest_factory(count=6)
    frame.loc[1, "label"] = frame.loc[0, "label"]
    frame.loc[4, "dataset_id"] = "a"
    frame.loc[5, "dataset_id"] = "b"
    frame.to_csv(manifest_path, index=False)
    ingest = ingest_manifest(config)
    verified = [
        VerificationResult(
            "RAW_SAMPLE_0",
            "RAW_SAMPLE_5",
            "hard",
            1.0,
            {"raw_equal": True},
            "same_raw_file",
        )
    ]
    graph = build_evidence_graph(ingest.manifest, verified, config)
    assert graph.component_map["RAW_SAMPLE_0"] == graph.component_map["RAW_SAMPLE_1"]
    assert graph.component_map["RAW_SAMPLE_0"] == graph.component_map["RAW_SAMPLE_5"]
    tables = run_audits(ingest.manifest, verified, graph, config, ingest.available_checks)
    kinds = {finding.finding_type for finding in tables.findings}
    assert {"L0", "L3", "L5"} <= kinds
    result = generate_safe_splits(ingest.manifest, graph, config)
    assert result.assignments.groupby("component_id")["safe_split"].nunique().max() == 1
    assert result.assignments["moved"].any()


def test_label_conflict_quarantines_component(manifest_factory) -> None:
    frame, manifest_path, config = manifest_factory(count=4)
    frame["label"] = ["x", "y", "x", "x"]
    frame.to_csv(manifest_path, index=False)
    ingest = ingest_manifest(config)
    graph = build_evidence_graph(ingest.manifest, [], config)
    tables = run_audits(ingest.manifest, [], graph, config, ingest.available_checks)
    conflicts = {
        finding.component_id for finding in tables.findings if finding.finding_type == "L6"
    }
    assert len(conflicts) == 1
    result = generate_safe_splits(ingest.manifest, graph, config, conflicts)
    component = next(iter(conflicts))
    assert set(
        result.assignments.loc[result.assignments["component_id"].eq(component), "safe_split"]
    ) == {"quarantine"}


def test_locked_test_conflict_is_reported_and_quarantined(manifest_factory) -> None:
    frame, manifest_path, config = manifest_factory(count=4)
    frame["label"] = ["x", "y", "x", "x"]
    frame.loc[0, "split"] = "test"
    frame.to_csv(manifest_path, index=False)
    config.splitting.locked_test = True
    ingest = ingest_manifest(config)
    graph = build_evidence_graph(ingest.manifest, [], config)
    tables = run_audits(ingest.manifest, [], graph, config, ingest.available_checks)
    conflicts = {
        finding.component_id for finding in tables.findings if finding.finding_type == "L6"
    }
    result = generate_safe_splits(ingest.manifest, graph, config, conflicts)
    assert result.conflicts[0]["reason"].startswith("locked test")
    assert (
        result.assignments.loc[result.assignments["component_id"].isin(conflicts), "safe_split"]
        .eq("quarantine")
        .all()
    )


def test_temporal_rule_and_provenance_gap(manifest_factory) -> None:
    frame, manifest_path, config = manifest_factory(count=6)
    frame.loc[frame["split"].eq("train"), "acquisition_datetime"] = "2025-01-01T00:00:00Z"
    frame.loc[frame["split"].eq("test"), "acquisition_datetime"] = "2020-01-01T00:00:00Z"
    frame.loc[0, "license"] = ""
    frame.to_csv(manifest_path, index=False)
    config.audit.forward_time = True
    ingest = ingest_manifest(config)
    graph = build_evidence_graph(ingest.manifest, [], config)
    tables = run_audits(ingest.manifest, [], graph, config, ingest.available_checks)
    assert {"L4", "L9"} <= {finding.finding_type for finding in tables.findings}


def test_forward_split_missing_time_conflict(manifest_factory) -> None:
    frame, manifest_path, config = manifest_factory(count=4)
    frame["acquisition_datetime"] = ""
    frame.to_csv(manifest_path, index=False)
    config.splitting.forward_time = True
    config.splitting.conflict_policy = "error"
    ingest = ingest_manifest(config)
    graph = build_evidence_graph(ingest.manifest, [], config)
    with pytest.raises(SplitConflictError, match="missing"):
        generate_safe_splits(ingest.manifest, graph, config)


def test_split_reproducibility_and_graph_ablation(manifest_factory) -> None:
    _, _, config = manifest_factory(count=8)
    ingest = ingest_manifest(config)
    graph = build_evidence_graph(ingest.manifest, [], config)
    first = generate_safe_splits(ingest.manifest, graph, config).assignments
    second = generate_safe_splits(ingest.manifest, graph, config).assignments
    pd.testing.assert_frame_equal(first, second)
    config.splitting.use_graph_components = False
    ablated = generate_safe_splits(ingest.manifest, graph, config).assignments
    assert ablated["component_id"].nunique() == len(ablated)
