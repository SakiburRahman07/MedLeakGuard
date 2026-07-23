# SPDX-License-Identifier: Apache-2.0
"""Shared data models."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

FindingStatus = Literal["hard", "soft", "ambiguous", "informational"]


@dataclass(slots=True)
class Finding:
    """One auditable leakage or provenance finding."""

    finding_id: str
    finding_type: str
    relation: str
    status: FindingStatus
    confidence: float
    sample_a: str = ""
    sample_b: str = ""
    component_id: str = ""
    split_a: str = ""
    split_b: str = ""
    dataset_a: str = ""
    dataset_b: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)
    thresholds: dict[str, Any] = field(default_factory=dict)
    detector_version: str = "0.1.0"
    recommended_action: str = ""

    def to_record(self) -> dict[str, Any]:
        """Convert the finding to a tabular record."""

        return asdict(self)


@dataclass(slots=True)
class ValidationIssue:
    severity: Literal["error", "warning", "info"]
    code: str
    message: str
    sample_id: str = ""


@dataclass(slots=True)
class IngestResult:
    manifest: Any
    issues: list[ValidationIssue]
    available_checks: dict[str, bool]

    @property
    def errors(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]


@dataclass(slots=True)
class AuditResult:
    """Public result returned by :class:`medleakguard.Auditor`."""

    run_dir: Path
    outputs: dict[str, Path]
    metrics: dict[str, Any]
    findings_count: int
    report_path: Path
