# SPDX-License-Identifier: Apache-2.0
"""Manifest and image input handling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, cast

import pandas as pd
from PIL import Image, UnidentifiedImageError

from medleakguard.config import AuditConfig
from medleakguard.models import IngestResult, ValidationIssue

REQUIRED_COLUMNS = ["sample_id", "path", "dataset_id"]
OPTIONAL_COLUMNS = [
    "split",
    "label",
    "patient_id",
    "lesion_id",
    "exam_id",
    "study_id",
    "series_id",
    "instance_id",
    "institution_id",
    "device_id",
    "modality",
    "acquisition_datetime",
    "source_uri",
    "source_version",
    "license",
    "parent_sample_id",
    "derived_from",
]
ENTITY_COLUMNS = ["patient_id", "lesion_id", "exam_id", "study_id", "series_id"]
VALID_SPLITS = {"train", "val", "test", "quarantine"}
RASTER_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
DICOM_EXTENSIONS = {".dcm", ".dicom"}


def _read_manifest(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "samples" in data:
            data = data["samples"]
        return cast(pd.DataFrame, pd.DataFrame(data))
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True, dtype=False)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError(f"unsupported manifest format '{suffix}'; use CSV, JSON, JSONL, or Parquet")


def _discover_folder(config: AuditConfig) -> pd.DataFrame:
    assert config.input.folder is not None
    folder = config.input.folder
    if not folder.is_dir():
        raise ValueError(f"input folder does not exist: {folder}")
    extensions = {
        ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in config.input.extensions
    }
    paths = sorted(
        path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in extensions
    )
    records = []
    for index, path in enumerate(paths):
        record: dict[str, Any] = {
            "sample_id": f"sample_{index:08d}",
            "path": str(path.resolve()),
            "dataset_id": config.input.dataset_id,
        }
        if path.suffix.lower() in DICOM_EXTENSIONS:
            try:
                import pydicom

                dataset = pydicom.dcmread(path, stop_before_pixels=True, force=False)
                tag_mapping = {
                    "PatientID": "patient_id",
                    "StudyInstanceUID": "study_id",
                    "SeriesInstanceUID": "series_id",
                    "SOPInstanceUID": "instance_id",
                    "Modality": "modality",
                    "AcquisitionDateTime": "acquisition_datetime",
                }
                for keyword, column in tag_mapping.items():
                    if keyword in config.privacy.dicom_allowlist:
                        value = dataset.get(keyword)
                        if value is not None and str(value):
                            record[column] = str(value)
            except (ImportError, OSError):
                pass
        records.append(record)
    return cast(
        pd.DataFrame,
        pd.DataFrame(records) if records else pd.DataFrame(columns=REQUIRED_COLUMNS),
    )


def _resolve_file_path(value: str, config: AuditConfig) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    if config.input.data_root is not None:
        return (config.input.data_root / path).resolve()
    if config.input.manifest is not None:
        return (config.input.manifest.parent / path).resolve()
    assert config.input.folder is not None
    return (config.input.folder / path).resolve()


def _can_decode(path: Path, allowlist: list[str]) -> tuple[bool, str]:
    suffix = path.suffix.lower()
    if suffix in RASTER_EXTENSIONS:
        try:
            with Image.open(path) as image:
                image.verify()
            return True, ""
        except (OSError, UnidentifiedImageError) as exc:
            return False, str(exc)
    if suffix in DICOM_EXTENSIONS:
        try:
            import pydicom
        except ImportError:
            return False, "DICOM check unavailable; install medleakguard[dicom]"
        try:
            dataset = pydicom.dcmread(path, stop_before_pixels=True, force=False)
            for keyword in allowlist:
                if keyword in dataset:
                    _ = dataset.get(keyword)
            return True, ""
        except Exception as exc:  # pydicom uses several exception classes
            return False, f"DICOM header decode failed: {type(exc).__name__}"
    return False, f"unsupported file extension: {suffix}"


def ingest_manifest(config: AuditConfig, *, check_decode: bool = True) -> IngestResult:
    """Read and validate a manifest without logging raw identifiers."""

    if config.input.manifest is not None:
        if not config.input.manifest.is_file():
            raise ValueError(f"input manifest does not exist: {config.input.manifest}")
        frame = _read_manifest(config.input.manifest)
    else:
        frame = _discover_folder(config)

    if config.input.column_mapping:
        frame = frame.rename(columns=config.input.column_mapping)
    if config.input.one_hot_label_columns:
        available_labels = [
            column for column in config.input.one_hot_label_columns if column in frame.columns
        ]
        if available_labels:
            numeric = frame[available_labels].apply(pd.to_numeric, errors="coerce").fillna(0)
            active = numeric.gt(0)
            frame["label"] = active.idxmax(axis=1).where(active.sum(axis=1).eq(1), pd.NA)
    if "path" not in frame.columns and config.input.path_from_sample_id and "sample_id" in frame:
        frame["path"] = frame["sample_id"].astype(str) + config.input.path_extension
    if "dataset_id" not in frame.columns:
        frame["dataset_id"] = config.input.dataset_id

    issues: list[ValidationIssue] = []
    for column in REQUIRED_COLUMNS:
        if column not in frame.columns:
            issues.append(
                ValidationIssue("error", "missing_column", f"required column is missing: {column}")
            )
            frame[column] = ""
    for column in OPTIONAL_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA
    ordered = REQUIRED_COLUMNS + [
        column for column in OPTIONAL_COLUMNS if column not in REQUIRED_COLUMNS
    ]
    extras = sorted(column for column in frame.columns if column not in ordered)
    frame = frame[ordered + extras].copy()

    for column in frame.columns:
        if column != "acquisition_datetime":
            frame[column] = frame[column].map(
                lambda value: (
                    pd.NA if pd.isna(value) or str(value).strip() == "" else str(value).strip()
                )
            )
    for column in REQUIRED_COLUMNS:
        missing = frame[column].isna()
        for _ in frame.index[missing]:
            issues.append(
                ValidationIssue("error", "missing_value", f"required value is missing: {column}")
            )

    duplicate_ids = frame["sample_id"].dropna().duplicated(keep=False)
    if duplicate_ids.any():
        issues.append(
            ValidationIssue(
                "error",
                "duplicate_sample_id",
                f"{int(duplicate_ids.sum())} records use a non-unique sample_id",
            )
        )

    resolved_paths: list[str] = []
    for _, row in frame.iterrows():
        raw_path = row.get("path")
        if pd.isna(raw_path):
            resolved_paths.append("")
            continue
        path = _resolve_file_path(str(raw_path), config)
        resolved_paths.append(str(path))
        if not path.is_file():
            issues.append(
                ValidationIssue("error", "missing_file", "a referenced file does not exist")
            )
        elif check_decode:
            valid, reason = _can_decode(path, config.privacy.dicom_allowlist)
            if not valid:
                severity: Literal["error", "warning"] = (
                    "warning" if "unavailable" in reason else "error"
                )
                issues.append(ValidationIssue(severity, "decode_failed", reason))
    frame["path"] = resolved_paths

    if frame["split"].notna().any():
        normalized = frame["split"].map(
            lambda value: (
                config.input.split_aliases.get(str(value).lower(), str(value).lower())
                if not pd.isna(value)
                else pd.NA
            )
        )
        invalid = sorted({str(value) for value in normalized.dropna() if value not in VALID_SPLITS})
        if invalid:
            issues.append(
                ValidationIssue(
                    "error", "invalid_split", f"unsupported split names: {', '.join(invalid)}"
                )
            )
        frame["split"] = normalized

    if frame["acquisition_datetime"].notna().any():
        parsed = pd.to_datetime(frame["acquisition_datetime"], errors="coerce", utc=True)
        invalid_count = int((frame["acquisition_datetime"].notna() & parsed.isna()).sum())
        if invalid_count:
            issues.append(
                ValidationIssue(
                    "error",
                    "invalid_timestamp",
                    f"{invalid_count} acquisition timestamps could not be parsed",
                )
            )
        frame["acquisition_datetime"] = parsed

    duplicate_records = frame.duplicated(subset=["path", "dataset_id", "split"], keep=False)
    if duplicate_records.any():
        issues.append(
            ValidationIssue(
                "warning",
                "duplicate_record",
                f"{int(duplicate_records.sum())} records repeat the same path/dataset/split",
            )
        )

    missing_entities = [column for column in ENTITY_COLUMNS if not frame[column].notna().any()]
    for column in missing_entities:
        issues.append(
            ValidationIssue(
                "info",
                "check_unavailable",
                f"{column} is absent; independence for that entity cannot be established",
            )
        )

    available = {
        "raw_file": frame["path"].notna().any(),
        "decoded_pixels": frame["path"].notna().any(),
        "split": frame["split"].notna().any(),
        "label": frame["label"].notna().any(),
        "temporal": frame["acquisition_datetime"].notna().any(),
        "cross_dataset": frame["dataset_id"].nunique(dropna=True) > 1,
        **{f"entity:{column}": frame[column].notna().any() for column in ENTITY_COLUMNS},
    }
    return IngestResult(frame.reset_index(drop=True), issues, available)
