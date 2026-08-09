# SPDX-License-Identifier: Apache-2.0
"""Validated configuration models."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Literal, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    """Base model that rejects misspelled options."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class InputConfig(StrictModel):
    manifest: Path | None = None
    folder: Path | None = None
    data_root: Path | None = None
    dataset_id: str = "dataset"
    column_mapping: dict[str, str] = Field(default_factory=dict)
    one_hot_label_columns: list[str] = Field(default_factory=list)
    path_from_sample_id: bool = False
    path_extension: str = ".jpg"
    extensions: list[str] = Field(
        default_factory=lambda: [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".dcm"]
    )
    split_aliases: dict[str, str] = Field(
        default_factory=lambda: {
            "training": "train",
            "validation": "val",
            "valid": "val",
            "dev": "val",
            "testing": "test",
        }
    )
    timezone: str | None = None

    @model_validator(mode="after")
    def require_source(self) -> InputConfig:
        if (self.manifest is None) == (self.folder is None):
            raise ValueError("exactly one of input.manifest or input.folder is required")
        return self


class PrivacyConfig(StrictModel):
    mode: Literal["hash", "drop", "plain"] = "hash"
    identifier_columns: list[str] = Field(
        default_factory=lambda: [
            "sample_id",
            "patient_id",
            "lesion_id",
            "exam_id",
            "study_id",
            "series_id",
            "instance_id",
        ]
    )
    export_paths: bool = False
    thumbnails: bool = False
    dicom_allowlist: list[str] = Field(
        default_factory=lambda: [
            "Modality",
            "PatientID",
            "StudyInstanceUID",
            "SeriesInstanceUID",
            "SOPInstanceUID",
            "StudyDate",
            "SeriesDate",
            "AcquisitionDateTime",
            "Rows",
            "Columns",
            "BitsAllocated",
            "PhotometricInterpretation",
            "Manufacturer",
            "ManufacturerModelName",
        ]
    )


class FingerprintConfig(StrictModel):
    raw_sha256: bool = True
    pixel_sha256: bool = True
    phash: bool = True
    dhash: bool = True
    whash: bool = False
    embedding_provider: Literal["none", "resnet18"] = "none"
    embedding_batch_size: int = Field(default=16, ge=1)


class CandidateConfig(StrictModel):
    perceptual_max_distance: int = Field(default=10, ge=0, le=64)
    max_candidates_per_sample: int = Field(default=20, ge=1)
    embedding_neighbors: int = Field(default=10, ge=1)
    embedding_min_cosine: float = Field(default=0.92, ge=-1.0, le=1.0)


class VerificationConfig(StrictModel):
    enabled: bool = True
    max_side: int = Field(default=512, ge=32)
    aspect_ratio_tolerance: float = Field(default=0.08, ge=0.0)
    hard_hamming: int = Field(default=6, ge=0, le=64)
    soft_hamming: int = Field(default=10, ge=0, le=64)
    hard_ssim: float = Field(default=0.98, ge=0.0, le=1.0)
    soft_ssim: float = Field(default=0.90, ge=0.0, le=1.0)
    hard_ncc: float = Field(default=0.99, ge=-1.0, le=1.0)
    multi_orientation: bool = False
    use_orb: bool = False
    embedding_min_cosine: float = Field(default=0.95, ge=-1.0, le=1.0)
    image_cache_mb: int = Field(default=512, ge=0)
    chunk_size: int = Field(default=256, ge=1)


class AuditChecksConfig(StrictModel):
    entity_columns: list[str] = Field(
        default_factory=lambda: ["patient_id", "lesion_id", "exam_id", "study_id", "series_id"]
    )
    metadata_fields: list[str] = Field(
        default_factory=lambda: ["institution_id", "device_id", "modality", "dataset_id"]
    )
    non_feature_fields: list[str] = Field(default_factory=list)
    target_tokens: list[str] = Field(default_factory=list)
    temporal_order: list[str] = Field(default_factory=lambda: ["train", "val", "test"])
    forward_time: bool = False
    shortcut_test: bool = True
    permutation_count: int = Field(default=100, ge=0)
    shortcut_alpha: float = Field(default=0.05, gt=0.0, lt=1.0)


class SplittingConfig(StrictModel):
    mode: Literal["generate", "repair"] = "repair"
    ratios: dict[str, float] = Field(
        default_factory=lambda: {"train": 0.70, "val": 0.15, "test": 0.15}
    )
    hard_identity_columns: list[str] = Field(
        default_factory=lambda: ["patient_id", "lesion_id", "exam_id", "study_id", "series_id"]
    )
    locked_test: bool = False
    forward_time: bool = False
    conflict_policy: Literal["error", "quarantine"] = "quarantine"
    minimum_per_class: int = Field(default=1, ge=0)
    local_iterations: int = Field(default=250, ge=0)
    use_graph_components: bool = True

    @model_validator(mode="after")
    def valid_ratios(self) -> SplittingConfig:
        if not self.ratios or any(value < 0 for value in self.ratios.values()):
            raise ValueError("splitting.ratios must contain non-negative values")
        total = sum(self.ratios.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"splitting.ratios must sum to 1.0, got {total}")
        return self


class ReportingConfig(StrictModel):
    title: str = "MedLeakGuard Audit Report"
    include_plotly: bool = True


class BenchmarkConfig(StrictModel):
    enabled: bool = False
    sizes: list[int] = Field(default_factory=lambda: [200])
    contamination_rates: list[float] = Field(default_factory=lambda: [0.005, 0.01, 0.05, 0.10])
    output_dir: Path = Path("outputs/benchmark")
    calibration_fraction: float = Field(default=0.2, gt=0.0, lt=1.0)
    development_fraction: float = Field(default=0.3, gt=0.0, lt=1.0)


class RuntimeConfig(StrictModel):
    output_dir: Path = Path("outputs/run")
    seed: int = 42
    workers: int = Field(default=0, ge=0)
    cache_mode: Literal["reuse", "refresh", "off"] = "reuse"
    progress_interval_seconds: float = Field(default=10.0, gt=0.0)
    verbose: bool = False
    fail_on_corrupt: bool = False

    @property
    def resolved_workers(self) -> int:
        """Return the requested worker count, resolving zero to available CPUs."""

        available = max(1, os.cpu_count() or 1)
        return available if self.workers == 0 else min(self.workers, available)


class AuditConfig(StrictModel):
    """Top-level MedLeakGuard configuration."""

    input: InputConfig
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    fingerprints: FingerprintConfig = Field(default_factory=FingerprintConfig)
    candidates: CandidateConfig = Field(default_factory=CandidateConfig)
    verification: VerificationConfig = Field(default_factory=VerificationConfig)
    audit: AuditChecksConfig = Field(default_factory=AuditChecksConfig)
    splitting: SplittingConfig = Field(default_factory=SplittingConfig)
    reporting: ReportingConfig = Field(default_factory=ReportingConfig)
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    config_path: Path | None = Field(default=None, exclude=True)

    @classmethod
    def from_yaml(cls, path: str | Path) -> AuditConfig:
        """Load, validate, and resolve a YAML configuration."""

        config_path = Path(path).expanduser().resolve()
        try:
            raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ValueError(f"configuration file does not exist: {config_path}") from exc
        if not isinstance(raw, dict):
            raise ValueError("configuration root must be a mapping")
        config = cls.model_validate(raw)
        config.config_path = config_path
        config._resolve_paths(config_path.parent)
        return config

    def _resolve_paths(self, base: Path) -> None:
        for field_name in ("manifest", "folder", "data_root"):
            value = getattr(self.input, field_name)
            if value is not None and not value.is_absolute():
                setattr(self.input, field_name, (base / value).resolve())
        if not self.runtime.output_dir.is_absolute():
            self.runtime.output_dir = (base / self.runtime.output_dir).resolve()
        if not self.benchmark.output_dir.is_absolute():
            self.benchmark.output_dir = (base / self.benchmark.output_dir).resolve()

    def resolved_dict(self) -> dict[str, Any]:
        """Return a JSON/YAML-compatible resolved configuration."""

        return cast(dict[str, Any], json.loads(self.model_dump_json(exclude_none=False)))

    def config_hash(self) -> str:
        """Return a stable hash for cache and provenance validation."""

        payload = json.dumps(self.resolved_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def stage_hash(self, stage: Literal["fingerprint", "candidates", "verification"]) -> str:
        """Hash only configuration that can change a reusable detector stage."""

        if stage == "fingerprint":
            value: Any = {"fingerprints": self.fingerprints.model_dump(mode="json")}
        elif stage == "candidates":
            value = {"candidates": self.candidates.model_dump(mode="json")}
        else:
            value = {
                "verification": self.verification.model_dump(
                    mode="json", exclude={"image_cache_mb", "chunk_size"}
                )
            }
        payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
