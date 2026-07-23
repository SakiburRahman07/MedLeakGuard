# SPDX-License-Identifier: Apache-2.0
"""Run and dataset provenance manifests."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from medleakguard import __version__
from medleakguard.config import AuditConfig
from medleakguard.fingerprints import file_sha256


def _git_commit(project_dir: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(project_dir), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        value = result.stdout.strip()
        return value if len(value) == 40 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _dependencies() -> dict[str, str]:
    names = [
        "jinja2",
        "networkx",
        "numpy",
        "pandas",
        "pillow",
        "plotly",
        "psutil",
        "pyarrow",
        "pydantic",
        "pyyaml",
        "scikit-image",
        "scikit-learn",
        "typer",
    ]
    values = {}
    for name in names:
        try:
            values[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            values[name] = "unavailable"
    return values


def write_provenance(
    path: Path,
    *,
    config: AuditConfig,
    manifest: pd.DataFrame,
    fingerprints: pd.DataFrame,
    exported_sample_ids: dict[str, str],
    output_paths: dict[str, Path],
    input_manifest_hash: str | None,
    started_at: datetime,
) -> Path:
    """Write reproducible provenance after all other outputs."""

    datasets = []
    for dataset_id, group in manifest.groupby("dataset_id", sort=True):
        datasets.append(
            {
                "name": str(dataset_id),
                "versions": sorted(group["source_version"].dropna().astype(str).unique()),
                "source_uris": sorted(group["source_uri"].dropna().astype(str).unique()),
                "licenses": sorted(group["license"].dropna().astype(str).unique()),
            }
        )
    fingerprint_lookup = fingerprints.set_index("sample_id")
    file_records = []
    for _, row in manifest.iterrows():
        sample_id = str(row["sample_id"])
        fingerprint = fingerprint_lookup.loc[sample_id]
        file_records.append(
            {
                "sample_id": exported_sample_ids[sample_id],
                "raw_sha256": str(fingerprint.get("raw_sha256", "")),
                "pixel_sha256": str(fingerprint.get("pixel_sha256", "")),
                "derived_from": (
                    exported_sample_ids.get(str(row["derived_from"]), "")
                    if not pd.isna(row["derived_from"])
                    else ""
                ),
            }
        )
    output_hashes = {
        name: file_sha256(output)
        for name, output in sorted(output_paths.items())
        if output.is_file()
        and output.resolve() != path.resolve()
        and ".private" not in output.parts
    }
    payload: dict[str, Any] = {
        "schema_version": "medleakguard-provenance-1",
        "datasets": datasets,
        "input_manifest_sha256": input_manifest_hash,
        "files": file_records,
        "package_version": __version__,
        "git_commit": _git_commit(Path.cwd()),
        "configuration": config.resolved_dict(),
        "configuration_sha256": config.config_hash(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "dependencies": _dependencies(),
        },
        "seed": config.runtime.seed,
        "started_at": started_at.astimezone(timezone.utc).isoformat(),
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "output_hashes": output_hashes,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    payload["manifest_content_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return path
