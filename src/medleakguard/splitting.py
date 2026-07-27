# SPDX-License-Identifier: Apache-2.0
"""Deterministic component-aware split generation and repair."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from medleakguard.config import AuditConfig
from medleakguard.graph import EvidenceGraph


class SplitConflictError(ValueError):
    """Raised when locked assignments and hard components are infeasible."""

    def __init__(self, conflicts: list[dict[str, Any]]) -> None:
        self.conflicts = conflicts
        reasons = sorted(
            {str(conflict.get("reason", "unknown conflict")) for conflict in conflicts}
        )
        super().__init__(
            f"{len(conflicts)} hard components have impossible locked assignments: "
            + "; ".join(reasons)
        )


@dataclass(slots=True)
class SplitResult:
    assignments: pd.DataFrame
    diagnostics: dict[str, Any]
    conflicts: list[dict[str, Any]]


def _stable_tiebreak(component_id: str, split: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}|{component_id}|{split}".encode()).hexdigest()


def _components(graph: EvidenceGraph, manifest: pd.DataFrame) -> dict[str, list[str]]:
    components: dict[str, list[str]] = {}
    for sample_id in manifest["sample_id"].astype(str):
        component_id = graph.component_map.get(sample_id)
        if component_id is None:
            component_id = f"component_single_{hashlib.sha256(sample_id.encode()).hexdigest()[:12]}"
        components.setdefault(component_id, []).append(sample_id)
    return components


def _objective(
    assigned: dict[str, str],
    components: dict[str, list[str]],
    manifest: pd.DataFrame,
    ratios: dict[str, float],
) -> float:
    total = max(1, len(manifest))
    sample_to_split = {
        sample: assigned[component_id]
        for component_id, samples in components.items()
        if component_id in assigned
        for sample in samples
    }
    counts = {split: 0 for split in ratios}
    for split in sample_to_split.values():
        if split in counts:
            counts[split] += 1
    score = sum(abs(counts[split] / total - ratio) for split, ratio in ratios.items())
    if manifest["label"].notna().any():
        global_distribution = manifest["label"].value_counts(normalize=True)
        indexed = manifest.set_index("sample_id")
        for split in ratios:
            identifiers = [sample for sample, value in sample_to_split.items() if value == split]
            if not identifiers:
                score += 1.0
                continue
            distribution = indexed.loc[identifiers, "label"].value_counts(normalize=True)
            score += 0.25 * float(
                sum(
                    abs(float(distribution.get(label, 0)) - float(target))
                    for label, target in global_distribution.items()
                )
            )
    return score


def _forward_assign(
    components: dict[str, list[str]], manifest: pd.DataFrame, ratios: dict[str, float]
) -> dict[str, str]:
    indexed = manifest.set_index("sample_id")
    dated: list[tuple[pd.Timestamp, str]] = []
    missing: list[str] = []
    for component_id, samples in components.items():
        timestamps = indexed.loc[samples, "acquisition_datetime"].dropna()
        if timestamps.empty:
            missing.append(component_id)
        else:
            dated.append((timestamps.max(), component_id))
    if missing:
        raise SplitConflictError(
            [
                {
                    "component_id": component_id,
                    "reason": "missing acquisition time under forward-time splitting",
                }
                for component_id in missing
            ]
        )
    dated.sort(key=lambda item: (item[0], item[1]))
    total = sum(len(components[component_id]) for _, component_id in dated)
    cumulative_targets = np.cumsum([ratios[split] for split in ratios]) * total
    splits = list(ratios)
    assigned: dict[str, str] = {}
    count = 0
    split_index = 0
    for _, component_id in dated:
        while split_index < len(splits) - 1 and count >= cumulative_targets[split_index]:
            split_index += 1
        assigned[component_id] = splits[split_index]
        count += len(components[component_id])
    return assigned


def generate_safe_splits(
    manifest: pd.DataFrame,
    graph: EvidenceGraph,
    config: AuditConfig,
    conflict_components: set[str] | None = None,
) -> SplitResult:
    """Assign hard components to splits without ever fragmenting one."""

    conflict_components = conflict_components or set()
    if config.splitting.use_graph_components:
        components = _components(graph, manifest)
    else:
        components = {
            f"component_ablation_{index:08d}": [sample_id]
            for index, sample_id in enumerate(manifest["sample_id"].astype(str))
        }
    indexed = manifest.set_index("sample_id")
    conflicts: list[dict[str, Any]] = []
    assigned: dict[str, str] = {}
    quarantine: dict[str, str] = {}

    for component_id in sorted(conflict_components):
        if component_id not in components:
            continue
        if config.splitting.conflict_policy == "error":
            conflicts.append({"component_id": component_id, "reason": "label conflict"})
        else:
            assigned[component_id] = "quarantine"
            quarantine[component_id] = "label_conflict"

    if config.splitting.locked_test:
        for component_id, samples in components.items():
            locked = [sample for sample in samples if str(indexed.loc[sample, "split"]) == "test"]
            if not locked:
                continue
            if component_id in quarantine:
                conflicts.append(
                    {
                        "component_id": component_id,
                        "reason": "locked test sample belongs to quarantined label-conflict component",
                    }
                )
            else:
                assigned[component_id] = "test"
    if conflicts and config.splitting.conflict_policy == "error":
        raise SplitConflictError(conflicts)

    remaining = {key: value for key, value in components.items() if key not in assigned}
    if config.splitting.forward_time:
        try:
            forward = _forward_assign(remaining, manifest, config.splitting.ratios)
            assigned.update(forward)
        except SplitConflictError as exc:
            if config.splitting.conflict_policy == "error":
                raise
            conflicts.extend(exc.conflicts)
            for conflict in exc.conflicts:
                component_id = str(conflict["component_id"])
                assigned[component_id] = "quarantine"
                quarantine[component_id] = "missing_time"
            remaining = {key: value for key, value in remaining.items() if key not in assigned}

    target_counts = {
        split: config.splitting.ratios[split] * len(manifest) for split in config.splitting.ratios
    }
    current_counts = {split: 0 for split in config.splitting.ratios}
    for component_id, split in assigned.items():
        if split in current_counts:
            current_counts[split] += len(components[component_id])

    if not config.splitting.forward_time:
        ordered_components = sorted(
            remaining,
            key=lambda component_id: (
                -len(remaining[component_id]),
                _stable_tiebreak(component_id, "", config.runtime.seed),
            ),
        )
        for component_id in ordered_components:
            samples = remaining[component_id]
            if config.splitting.mode == "repair":
                original = indexed.loc[samples, "split"].dropna().astype(str)
                preferred = original.value_counts().index[0] if not original.empty else None
            else:
                preferred = None
            options = []
            for split in config.splitting.ratios:
                deficit = target_counts[split] - current_counts[split]
                moved = (
                    sum(str(indexed.loc[sample, "split"]) != split for sample in samples)
                    if config.splitting.mode == "repair"
                    else 0
                )
                preference_penalty = 0 if preferred == split else 1
                options.append(
                    (
                        moved,
                        preference_penalty,
                        -deficit,
                        _stable_tiebreak(component_id, split, config.runtime.seed),
                        split,
                    )
                )
            chosen = min(options)[-1]
            assigned[component_id] = chosen
            current_counts[chosen] += len(samples)

    movable = [
        component_id
        for component_id in sorted(components)
        if assigned.get(component_id) in config.splitting.ratios
        and not (
            config.splitting.locked_test
            and any(
                str(indexed.loc[sample, "split"]) == "test" for sample in components[component_id]
            )
        )
    ]
    best_score = _objective(assigned, components, manifest, config.splitting.ratios)
    for _ in range(config.splitting.local_iterations):
        improved = False
        for component_id in movable:
            original_split = assigned[component_id]
            for alternative in config.splitting.ratios:
                if alternative == original_split:
                    continue
                assigned[component_id] = alternative
                candidate_score = _objective(
                    assigned, components, manifest, config.splitting.ratios
                )
                move_penalty = 0.0
                if config.splitting.mode == "repair":
                    originals = indexed.loc[components[component_id], "split"].astype(str)
                    old_moves = sum(originals != original_split)
                    new_moves = sum(originals != alternative)
                    move_penalty = max(0, new_moves - old_moves) / max(1, len(manifest))
                if candidate_score + move_penalty + 1e-12 < best_score:
                    best_score = candidate_score + move_penalty
                    improved = True
                    original_split = alternative
                    break
                assigned[component_id] = original_split
            if improved:
                break
        if not improved:
            break

    rows: list[dict[str, Any]] = []
    for component_id, samples in sorted(components.items()):
        safe_split = assigned[component_id]
        for sample_id in sorted(samples):
            original_value: Any = indexed.at[sample_id, "split"]
            original_text: str = "" if pd.isna(original_value) else str(original_value)
            rows.append(
                {
                    "sample_id": sample_id,
                    "original_split": original_text,
                    "safe_split": safe_split,
                    "component_id": component_id,
                    "moved": original_text != safe_split,
                    "quarantine_reason": quarantine.get(component_id, ""),
                }
            )
    assignments = pd.DataFrame(rows)
    split_counts = assignments["safe_split"].value_counts().sort_index().to_dict()
    diagnostics = {
        "split_counts": {str(key): int(value) for key, value in split_counts.items()},
        "moved_samples": int(assignments["moved"].sum()),
        "quarantined_samples": int(assignments["safe_split"].eq("quarantine").sum()),
        "objective": best_score,
        "hard_component_count": len(components),
    }
    assert assignments.groupby("component_id")["safe_split"].nunique().max() <= 1, (
        "hard component split invariant violated"
    )
    return SplitResult(assignments, diagnostics, conflicts)
