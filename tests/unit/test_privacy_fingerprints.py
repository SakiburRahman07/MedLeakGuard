# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import builtins
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from medleakguard.fingerprints import (
    canonical_pixels,
    decoded_pixel_sha256,
    dhash,
    file_sha256,
    fingerprint_manifest,
    phash,
    whash,
)
from medleakguard.io import ingest_manifest
from medleakguard.pipeline import Auditor
from medleakguard.privacy import PrivacyGuard


def test_privacy_hash_drop_plain(tmp_path: Path, monkeypatch, manifest_factory) -> None:
    monkeypatch.setenv("MEDLEAKGUARD_ID_KEY", "stable-test-key")
    frame, _, config = manifest_factory(count=2)
    guard = PrivacyGuard(config.privacy, tmp_path)
    assert guard.token("patient-1", "patient") == guard.token("patient-1", "patient")
    sanitized = guard.sanitize_manifest(frame)
    assert "RAW_PATIENT" not in sanitized.to_csv(index=False)
    assert "images_" not in "|".join(sanitized["path"])

    drop = config.privacy.model_copy(update={"mode": "drop"})
    dropped = PrivacyGuard(drop, tmp_path).sanitize_manifest(frame)
    assert dropped["patient_id"].isna().all()
    assert dropped["sample_id"].notna().all()

    plain = config.privacy.model_copy(update={"mode": "plain", "export_paths": True})
    exported = PrivacyGuard(plain, tmp_path).sanitize_manifest(frame)
    assert exported.loc[0, "patient_id"] == frame.loc[0, "patient_id"]
    assert exported.loc[0, "path"] == frame.loc[0, "path"]


def test_generated_key_is_reused_and_restricted(
    tmp_path: Path, monkeypatch, manifest_factory
) -> None:
    monkeypatch.delenv("MEDLEAKGUARD_ID_KEY", raising=False)
    _, _, config = manifest_factory()
    first = PrivacyGuard(config.privacy, tmp_path)
    second = PrivacyGuard(config.privacy, tmp_path)
    assert first.generated_key
    assert not second.generated_key
    assert first.token("x") == second.token("x")
    assert (tmp_path / ".private" / "id_key").stat().st_size == 32


def test_file_and_pixel_hashes_across_resave(tmp_path: Path) -> None:
    array = np.arange(64 * 64, dtype=np.uint8).reshape(64, 64)
    png, bmp = tmp_path / "a.png", tmp_path / "b.bmp"
    Image.fromarray(array).save(png)
    Image.fromarray(array).save(bmp)
    first, first_meta = canonical_pixels(png)
    second, second_meta = canonical_pixels(bmp)
    assert file_sha256(png) != file_sha256(bmp)
    assert decoded_pixel_sha256(first, first_meta) == decoded_pixel_sha256(second, second_meta)
    assert phash(first) == phash(second)
    assert dhash(first) == dhash(second)


def test_fingerprint_manifest_corrupt_and_optional_whash(
    tmp_path: Path, manifest_factory, monkeypatch
) -> None:
    _, _, config = manifest_factory(count=3, corrupt=True)
    ingest = ingest_manifest(config, check_decode=False)
    frame, errors = fingerprint_manifest(config, ingest.manifest)
    assert len(frame) == 3
    assert len(errors) == 1
    assert frame["error"].ne("").sum() == 1

    original_import = builtins.__import__

    def missing_pywt(name, *args, **kwargs):
        if name == "pywt":
            raise ImportError("missing")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_pywt)
    with pytest.raises(RuntimeError, match="wavelet"):
        whash(np.zeros((16, 16), dtype=np.uint8))


def test_incremental_fingerprint_cache_recomputes_only_changed_file(
    tmp_path: Path, manifest_factory
) -> None:
    frame, _, config = manifest_factory(count=4)
    config.runtime.output_dir = tmp_path / "incremental"
    config.runtime.workers = 1
    guard = PrivacyGuard(config.privacy, config.runtime.output_dir)
    ingest = ingest_manifest(config, check_decode=False)
    output = config.runtime.output_dir / "fingerprints.parquet"
    config.runtime.output_dir.mkdir(parents=True, exist_ok=True)
    _, _, first_hit, first_reused = Auditor(config)._fingerprint_with_cache(
        ingest.manifest, guard, output
    )
    assert not first_hit and first_reused == 0
    changed = Path(frame.loc[1, "path"])
    with Image.open(changed) as image:
        adjusted = np.asarray(image).copy()
    adjusted[0, 0] = (int(adjusted[0, 0]) + 1) % 255
    Image.fromarray(adjusted).save(changed)
    _, _, second_hit, second_reused = Auditor(config)._fingerprint_with_cache(
        ingest.manifest, guard, output
    )
    assert not second_hit
    assert second_reused == 3


def test_parallel_fingerprints_equal_serial(manifest_factory) -> None:
    frame, _, config = manifest_factory(count=256)
    config.runtime.workers = 1
    serial, serial_errors = fingerprint_manifest(config, frame)
    config.runtime.workers = 2
    parallel, parallel_errors = fingerprint_manifest(config, frame)
    assert not serial_errors and not parallel_errors
    pd.testing.assert_frame_equal(
        serial.drop(columns="config_hash"), parallel.drop(columns="config_hash")
    )
