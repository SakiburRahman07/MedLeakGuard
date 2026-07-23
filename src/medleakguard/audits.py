# SPDX-License-Identifier: Apache-2.0
"""Leakage audits and transparent metrics."""

from __future__ import annotations

import hashlib
import itertools
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from medleakguard.config import AuditConfig
from medleakguard.graph import EvidenceGraph
from medleakguard.models import Finding
from medleakguard.verification import VerificationResult


@dataclass(slots=True)
class AuditTables:
    findings: list[Finding]
    entity_fragmentation: pd.DataFrame
    cross_dataset_overlap: pd.DataFrame
    duplicate_clusters: pd.DataFrame
    split_metrics: dict[str, Any]
    audit_summary: dict[str, Any]


def _finding_id(kind: str, *parts: str) -> str:
    payload = "|".join((kind, *sorted(parts)))
    return f"{kind.lower()}_{hashlib.sha256(payload.encode()).hexdigest()[:12]}"


def _sample_lookup(manifest: pd.DataFrame) -> dict[str, dict[str, Any]]:
    return {
        str(row["sample_id"]): cast(dict[str, Any], row.to_dict()) for _, row in manifest.iterrows()
    }


def _ordered_pair(left: str, right: str) -> tuple[str, str]:
    first, second = sorted((left, right))
    return first, second


def _split_pair(left: dict[str, Any], right: dict[str, Any]) -> tuple[str, str]:
    return (
        "" if pd.isna(left.get("split")) else str(left.get("split")),
        "" if pd.isna(right.get("split")) else str(right.get("split")),
    )


def _duplicate_findings(
    verified: Iterable[VerificationResult], manifest: pd.DataFrame, config: AuditConfig
) -> list[Finding]:
    lookup = _sample_lookup(manifest)
    results: list[Finding] = []
    thresholds = {
        "hard_hamming": config.verification.hard_hamming,
        "soft_hamming": config.verification.soft_hamming,
        "hard_ssim": config.verification.hard_ssim,
        "soft_ssim": config.verification.soft_ssim,
        "hard_ncc": config.verification.hard_ncc,
    }
    for pair in verified:
        left, right = lookup[pair.sample_a], lookup[pair.sample_b]
        kind = {"same_raw_file": "L0", "same_pixels": "L1"}.get(pair.relation, "L2")
        split_a, split_b = _split_pair(left, right)
        results.append(
            Finding(
                finding_id=_finding_id(kind, pair.sample_a, pair.sample_b),
                finding_type=kind,
                relation=pair.relation,
                status=pair.status,  # type: ignore[arg-type]
                confidence=pair.confidence,
                sample_a=pair.sample_a,
                sample_b=pair.sample_b,
                split_a=split_a,
                split_b=split_b,
                dataset_a=str(left.get("dataset_id", "")),
                dataset_b=str(right.get("dataset_id", "")),
                evidence=pair.evidence,
                thresholds=thresholds,
                recommended_action=(
                    "Keep the pair in one split and inspect the acquisition/derivation record."
                    if pair.status == "hard"
                    else "Review the image pair before deciding whether to merge its component."
                ),
            )
        )
        if (
            str(left.get("dataset_id", "")) != str(right.get("dataset_id", ""))
            and pair.status != "ambiguous"
        ):
            results.append(
                Finding(
                    finding_id=_finding_id("L5", pair.sample_a, pair.sample_b),
                    finding_type="L5",
                    relation="cross_dataset_contamination",
                    status=pair.status,  # type: ignore[arg-type]
                    confidence=pair.confidence,
                    sample_a=pair.sample_a,
                    sample_b=pair.sample_b,
                    split_a=split_a,
                    split_b=split_b,
                    dataset_a=str(left.get("dataset_id", "")),
                    dataset_b=str(right.get("dataset_id", "")),
                    evidence={"source_relation": pair.relation},
                    recommended_action="Reconcile dataset provenance and keep overlapping samples together.",
                )
            )
    return results


def _entity_audit(
    manifest: pd.DataFrame, config: AuditConfig
) -> tuple[list[Finding], pd.DataFrame]:
    findings: list[Finding] = []
    rows: list[dict[str, Any]] = []
    for column in config.audit.entity_columns:
        if column not in manifest or not manifest[column].notna().any():
            continue
        valid = manifest[manifest[column].notna()]
        for value, group in valid.groupby(column, sort=True):
            splits = sorted(str(item) for item in group["split"].dropna().unique())
            rows.append(
                {
                    "entity_type": column,
                    "entity_id": str(value),
                    "sample_count": len(group),
                    "split_count": len(splits),
                    "splits": "|".join(splits),
                    "fragmented": len(splits) > 1,
                }
            )
            if len(splits) <= 1:
                continue
            ordered = group.sort_values("sample_id")
            representatives = [
                str(ordered.loc[ordered["split"].astype(str).eq(split), "sample_id"].iloc[0])
                for split in splits
            ]
            for left, right in itertools.pairwise(representatives):
                left_row = ordered[ordered["sample_id"].astype(str).eq(left)].iloc[0].to_dict()
                right_row = ordered[ordered["sample_id"].astype(str).eq(right)].iloc[0].to_dict()
                findings.append(
                    Finding(
                        finding_id=_finding_id("L3", column, left, right),
                        finding_type="L3",
                        relation=f"same_{column.removesuffix('_id')}",
                        status="hard",
                        confidence=1.0,
                        sample_a=left,
                        sample_b=right,
                        split_a=str(left_row.get("split", "")),
                        split_b=str(right_row.get("split", "")),
                        dataset_a=str(left_row.get("dataset_id", "")),
                        dataset_b=str(right_row.get("dataset_id", "")),
                        evidence={"entity_type": column, "split_count": len(splits)},
                        recommended_action=f"Keep all samples sharing {column} in one split.",
                    )
                )
    columns = ["entity_type", "entity_id", "sample_count", "split_count", "splits", "fragmented"]
    return findings, pd.DataFrame(rows, columns=columns)


def _temporal_audit(manifest: pd.DataFrame, config: AuditConfig) -> list[Finding]:
    if not config.audit.forward_time or not manifest["acquisition_datetime"].notna().any():
        return []
    findings: list[Finding] = []
    order = config.audit.temporal_order
    for earlier, later in itertools.combinations(order, 2):
        left = manifest[manifest["split"].eq(earlier) & manifest["acquisition_datetime"].notna()]
        right = manifest[manifest["split"].eq(later) & manifest["acquisition_datetime"].notna()]
        if left.empty or right.empty:
            continue
        latest_left = left.loc[left["acquisition_datetime"].idxmax()]
        earliest_right = right.loc[right["acquisition_datetime"].idxmin()]
        if latest_left["acquisition_datetime"] <= earliest_right["acquisition_datetime"]:
            continue
        delta = latest_left["acquisition_datetime"] - earliest_right["acquisition_datetime"]
        sample_a, sample_b = str(latest_left["sample_id"]), str(earliest_right["sample_id"])
        findings.append(
            Finding(
                finding_id=_finding_id("L4", sample_a, sample_b),
                finding_type="L4",
                relation="temporal_order_violation",
                status="hard",
                confidence=1.0,
                sample_a=sample_a,
                sample_b=sample_b,
                split_a=earlier,
                split_b=later,
                dataset_a=str(latest_left["dataset_id"]),
                dataset_b=str(earliest_right["dataset_id"]),
                evidence={"order_delta_days": float(delta.total_seconds() / 86400)},
                recommended_action="Regenerate splits with the configured forward-time rule.",
            )
        )
    return findings


def _label_conflicts(
    manifest: pd.DataFrame, graph: EvidenceGraph
) -> tuple[list[Finding], set[str]]:
    if not manifest["label"].notna().any():
        return [], set()
    lookup = manifest.set_index("sample_id")
    findings: list[Finding] = []
    conflict_components: set[str] = set()
    for component in graph.hard_components:
        labels = {
            str(lookup.loc[sample_id, "label"])
            for sample_id in component
            if sample_id in lookup.index and not pd.isna(lookup.loc[sample_id, "label"])
        }
        if len(labels) <= 1:
            continue
        component_id = graph.component_map[next(iter(component))]
        conflict_components.add(component_id)
        identifiers = sorted(component)
        findings.append(
            Finding(
                finding_id=_finding_id("L6", *identifiers),
                finding_type="L6",
                relation="duplicate_entity_label_conflict",
                status="hard",
                confidence=1.0,
                sample_a=identifiers[0],
                sample_b=identifiers[1] if len(identifiers) > 1 else "",
                component_id=component_id,
                evidence={"label_count": len(labels), "component_size": len(component)},
                recommended_action="Resolve labels manually or quarantine the complete hard component.",
            )
        )
    return findings, conflict_components


def _metadata_path_audit(manifest: pd.DataFrame, config: AuditConfig) -> list[Finding]:
    tokens = {token.casefold() for token in config.audit.target_tokens if token}
    tokens.update(str(value).casefold() for value in manifest["label"].dropna().unique())
    tokens = {token for token in tokens if len(token) >= 2}
    if not tokens:
        return []
    columns = ["path", *config.audit.non_feature_fields]
    findings: list[Finding] = []
    for _, row in manifest.iterrows():
        hit_columns = []
        for column in columns:
            value = row.get(column)
            if pd.isna(value):
                continue
            folded = str(value).casefold()
            if any(token in folded for token in tokens):
                hit_columns.append(column)
        if hit_columns:
            sample_id = str(row["sample_id"])
            findings.append(
                Finding(
                    finding_id=_finding_id("L7", sample_id, *hit_columns),
                    finding_type="L7",
                    relation="direct_metadata_path_leakage",
                    status="hard",
                    confidence=1.0,
                    sample_a=sample_id,
                    split_a="" if pd.isna(row["split"]) else str(row["split"]),
                    dataset_a=str(row["dataset_id"]),
                    evidence={"field_count": len(hit_columns), "fields": hit_columns},
                    recommended_action="Remove target-bearing path/metadata fields from model inputs.",
                )
            )
    return findings


def _shortcut_test(
    manifest: pd.DataFrame, config: AuditConfig
) -> tuple[list[Finding], dict[str, Any]]:
    fields = [
        column
        for column in config.audit.metadata_fields
        if column in manifest and manifest[column].notna().any()
    ]
    valid = manifest["label"].notna()
    if not config.audit.shortcut_test or len(fields) == 0 or valid.sum() < 12:
        return [], {
            "available": False,
            "reason": "insufficient labels, samples, or metadata fields",
        }
    data = manifest.loc[valid, fields].astype("string")
    target = manifest.loc[valid, "label"].astype(str)
    class_counts = target.value_counts()
    if len(class_counts) < 2 or int(class_counts.min()) < 2:
        return [], {
            "available": False,
            "reason": "at least two labels with two samples are required",
        }
    groups: pd.Series | None = None
    for column in config.audit.entity_columns:
        if column in manifest and manifest.loc[valid, column].notna().all():
            groups = manifest.loc[valid, column].astype(str)
            break
    folds = min(5, int(class_counts.min()))
    if groups is not None and groups.nunique() >= folds:
        splitter: Any = GroupKFold(n_splits=folds)
        split_args = {"groups": groups}
        grouped = True
    else:
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=config.runtime.seed)
        split_args = {}
        grouped = False
    transformer = ColumnTransformer(
        [
            (
                "metadata",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                fields,
            )
        ]
    )
    model = Pipeline(
        [
            ("preprocess", transformer),
            (
                "classifier",
                LogisticRegression(
                    max_iter=500, class_weight="balanced", random_state=config.runtime.seed
                ),
            ),
        ]
    )
    predictions = cross_val_predict(model, data, target, cv=splitter, **split_args)
    observed = float(balanced_accuracy_score(target, predictions))
    rng = np.random.default_rng(config.runtime.seed)
    permutation_scores = []
    for _ in range(config.audit.permutation_count):
        permuted = pd.Series(rng.permutation(target.to_numpy()), index=target.index)
        predicted = cross_val_predict(model, data, permuted, cv=splitter, **split_args)
        permutation_scores.append(float(balanced_accuracy_score(permuted, predicted)))
    p_value = (
        (1 + sum(score >= observed for score in permutation_scores)) / (1 + len(permutation_scores))
        if permutation_scores
        else 1.0
    )
    metrics = {
        "available": True,
        "balanced_accuracy": observed,
        "permutation_p_value": p_value,
        "permutations": len(permutation_scores),
        "grouped_cv": grouped,
        "fields": fields,
    }
    if p_value >= config.audit.shortcut_alpha:
        return [], metrics
    finding = Finding(
        finding_id=_finding_id("L8", "metadata_shortcut"),
        finding_type="L8",
        relation="metadata_shortcut_risk",
        status="soft",
        confidence=float(1.0 - p_value),
        evidence=metrics,
        thresholds={"alpha": config.audit.shortcut_alpha},
        recommended_action="Review metadata features and validate performance across sites/devices.",
    )
    return [finding], metrics


def _provenance_audit(manifest: pd.DataFrame) -> tuple[list[Finding], dict[str, Any]]:
    fields = ["source_uri", "source_version", "license"]
    complete = manifest[fields].notna().all(axis=1)
    findings: list[Finding] = []
    for _, row in manifest.loc[~complete].iterrows():
        sample_id = str(row["sample_id"])
        missing = [field for field in fields if pd.isna(row[field])]
        findings.append(
            Finding(
                finding_id=_finding_id("L9", sample_id),
                finding_type="L9",
                relation="provenance_gap",
                status="informational",
                confidence=1.0,
                sample_a=sample_id,
                dataset_a=str(row["dataset_id"]),
                evidence={"missing_fields": missing},
                recommended_action="Record source URL/DOI, version, and license before release.",
            )
        )
    per_dataset = {
        str(dataset): float(group[fields].notna().all(axis=1).mean())
        for dataset, group in manifest.groupby("dataset_id", sort=True)
    }
    return findings, {
        "global": float(complete.mean()) if len(complete) else 0.0,
        "per_dataset": per_dataset,
    }


def _cross_dataset_table(findings: list[Finding], manifest: pd.DataFrame) -> pd.DataFrame:
    datasets = sorted(manifest["dataset_id"].dropna().astype(str).unique())
    counts: dict[tuple[str, str], int] = {}
    for finding in findings:
        if finding.finding_type != "L5":
            continue
        key = _ordered_pair(finding.dataset_a, finding.dataset_b)
        counts[key] = counts.get(key, 0) + 1
    rows = []
    for left in datasets:
        for right in datasets:
            key = _ordered_pair(left, right)
            rows.append(
                {"dataset_a": left, "dataset_b": right, "overlap_count": counts.get(key, 0)}
            )
    return cast(
        pd.DataFrame,
        pd.DataFrame(rows, columns=["dataset_a", "dataset_b", "overlap_count"]),
    )


def _cluster_table(graph: EvidenceGraph) -> pd.DataFrame:
    rows = []
    for component in graph.hard_components:
        if len(component) < 2:
            continue
        component_id = graph.component_map[next(iter(component))]
        for sample_id in sorted(component):
            rows.append(
                {
                    "component_id": component_id,
                    "sample_id": sample_id,
                    "component_size": len(component),
                }
            )
    return cast(
        pd.DataFrame,
        pd.DataFrame(rows, columns=["component_id", "sample_id", "component_size"]),
    )


def _metrics(
    findings: list[Finding],
    manifest: pd.DataFrame,
    entity_table: pd.DataFrame,
    shortcut: dict[str, Any],
    provenance: dict[str, Any],
    duplicate_clusters: pd.DataFrame,
) -> dict[str, Any]:
    split_sizes = {
        str(split): int(count)
        for split, count in manifest["split"]
        .fillna("unassigned")
        .value_counts()
        .sort_index()
        .items()
    }
    scr_samples: dict[str, set[str]] = {}
    edge_rates: dict[str, float] = {}
    relation_edges: dict[str, set[tuple[str, str]]] = {}
    for finding in findings:
        if finding.sample_a and finding.sample_b:
            relation_edges.setdefault(finding.relation, set()).add(
                (finding.sample_a, finding.sample_b)
            )
        if finding.split_a and finding.split_b and finding.split_a != finding.split_b:
            forward_key = f"{finding.relation}:{finding.split_a}->{finding.split_b}"
            reverse_key = f"{finding.relation}:{finding.split_b}->{finding.split_a}"
            scr_samples.setdefault(forward_key, set()).add(finding.sample_b)
            scr_samples.setdefault(reverse_key, set()).add(finding.sample_a)
    scr = {
        key: len(samples) / max(1, split_sizes.get(key.rsplit("->", 1)[1], 0))
        for key, samples in scr_samples.items()
    }
    for relation, pairs in relation_edges.items():
        cross = 0
        for left, right in pairs:
            left_rows = manifest[manifest["sample_id"].astype(str).eq(left)]
            right_rows = manifest[manifest["sample_id"].astype(str).eq(right)]
            if left_rows.empty or right_rows.empty:
                continue
            if str(left_rows.iloc[0]["split"]) != str(right_rows.iloc[0]["split"]):
                cross += 1
        edge_rates[relation] = cross / max(1, len(pairs))
    fragmentation: dict[str, float] = {}
    if not entity_table.empty:
        for entity, group in entity_table.groupby("entity_type", sort=True):
            fragmentation[str(entity)] = float(group["fragmented"].mean())
    conflict_count = sum(finding.finding_type == "L6" for finding in findings)
    duplicate_components = max(
        1,
        int(duplicate_clusters["component_id"].nunique()) if not duplicate_clusters.empty else 0,
    )
    distribution_shift: dict[str, Any] = {}
    if manifest["label"].notna().any() and manifest["split"].notna().any():
        global_distribution = manifest["label"].value_counts(normalize=True)
        distribution_shift["label_total_variation_by_split"] = {
            str(split): float(
                0.5
                * sum(
                    abs(
                        float(group["label"].value_counts(normalize=True).get(label, 0.0))
                        - float(target)
                    )
                    for label, target in global_distribution.items()
                )
            )
            for split, group in manifest.groupby("split", sort=True)
        }
    return {
        "split_sizes": split_sizes,
        "split_contamination_rate": scr,
        "cross_split_edge_rate": edge_rates,
        "entity_fragmentation_rate": fragmentation,
        "duplicate_label_conflict_rate": conflict_count / duplicate_components,
        "provenance_completeness": provenance,
        "metadata_shortcut_test": shortcut,
        "distribution_shift": distribution_shift,
        "finding_counts": pd.Series([finding.finding_type for finding in findings])
        .value_counts()
        .to_dict(),
    }


def run_audits(
    manifest: pd.DataFrame,
    verified: list[VerificationResult],
    graph: EvidenceGraph,
    config: AuditConfig,
    available_checks: dict[str, bool],
) -> AuditTables:
    """Run all available audits and return normalized result tables."""

    findings = _duplicate_findings(verified, manifest, config)
    entity_findings, entity_table = _entity_audit(manifest, config)
    findings.extend(entity_findings)
    findings.extend(_temporal_audit(manifest, config))
    conflict_findings, _ = _label_conflicts(manifest, graph)
    findings.extend(conflict_findings)
    findings.extend(_metadata_path_audit(manifest, config))
    shortcut_findings, shortcut_metrics = _shortcut_test(manifest, config)
    findings.extend(shortcut_findings)
    provenance_findings, provenance_metrics = _provenance_audit(manifest)
    findings.extend(provenance_findings)
    findings = sorted(findings, key=lambda finding: finding.finding_id)
    cross_dataset = _cross_dataset_table(findings, manifest)
    clusters = _cluster_table(graph)
    metrics = _metrics(
        findings,
        manifest,
        entity_table,
        shortcut_metrics,
        provenance_metrics,
        clusters,
    )
    unavailable = sorted(key for key, available in available_checks.items() if not available)
    summary = {
        "software": "MedLeakGuard",
        "version": "0.1.0",
        "samples": len(manifest),
        "findings": len(findings),
        "hard_findings": sum(finding.status == "hard" for finding in findings),
        "soft_findings": sum(finding.status == "soft" for finding in findings),
        "available_checks": sorted(key for key, available in available_checks.items() if available),
        "unavailable_checks": unavailable,
        "metrics": metrics,
        "disclaimer": "Research software; not a clinical device or regulatory-compliance certificate.",
    }
    return AuditTables(findings, entity_table, cross_dataset, clusters, metrics, summary)
