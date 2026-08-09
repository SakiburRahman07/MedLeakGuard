# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance

from medleakguard.candidates import BKTree, CandidatePair, generate_candidates, hamming_distance
from medleakguard.fingerprints import fingerprint_manifest
from medleakguard.io import ingest_manifest
from medleakguard.verification import (
    normalized_cross_correlation,
    verify_candidates,
    verify_candidates_with_stats,
)


def test_hamming_and_bktree() -> None:
    assert hamming_distance("00", "03") == 2
    assert hamming_distance("", "03") > 64
    tree = BKTree()
    tree.add("0000", "a")
    tree.add("0003", "b")
    tree.add("ffff", "c")
    assert tree.query("0001", 1) == [(1, "a"), (1, "b")]


def test_bktree_groups_dense_identical_hashes_and_preserves_cap() -> None:
    tree = BKTree()
    for index in range(100):
        tree.add("0000", f"sample_{index:03d}")
    assert tree.root is not None
    assert len(tree.root.sample_ids) == 100
    assert not tree.root.children
    assert tree.query("0000", 0, 5) == [
        (0, "sample_000"),
        (0, "sample_001"),
        (0, "sample_002"),
        (0, "sample_003"),
        (0, "sample_004"),
    ]


def test_candidate_generation_exact_and_perceptual(manifest_factory) -> None:
    _, _, config = manifest_factory(count=5, duplicate=True)
    ingest = ingest_manifest(config)
    fingerprints, errors = fingerprint_manifest(config, ingest.manifest)
    assert not errors
    candidates, counts = generate_candidates(fingerprints, config)
    assert counts["raw_sha256"] >= 1
    assert counts["pixel_sha256"] >= 1
    assert len(candidates) == counts["unique"]


def test_embedding_candidate_fallback(manifest_factory) -> None:
    _, _, config = manifest_factory(count=2)
    frame = pd.DataFrame(
        {
            "sample_id": ["a", "b"],
            "raw_sha256": ["", ""],
            "pixel_sha256": ["", ""],
            "phash": ["", ""],
            "dhash": ["", ""],
            "embedding": [[1.0, 0.0], [0.99, 0.01]],
        }
    )
    candidates, counts = generate_candidates(frame, config)
    assert counts["embedding"] >= 1
    assert candidates[0].source == "embedding"


def test_near_duplicate_verification(tmp_path: Path, manifest_factory) -> None:
    frame, manifest_path, config = manifest_factory(count=2)
    source = Path(frame.loc[0, "path"])
    transformed = tmp_path / "transformed.jpg"
    with Image.open(source) as image:
        ImageEnhance.Contrast(image).enhance(1.02).save(transformed, quality=90)
    frame.loc[1, "path"] = str(transformed)
    frame.to_csv(manifest_path, index=False)
    ingest = ingest_manifest(config)
    fingerprints, _ = fingerprint_manifest(config, ingest.manifest)
    pair = CandidatePair.normalized("RAW_SAMPLE_0", "RAW_SAMPLE_1", "phash", 1)
    result = verify_candidates([pair], ingest.manifest, fingerprints, config)[0]
    assert result.relation == "near_duplicate"
    assert result.status in {"hard", "soft"}
    assert "ssim" in result.evidence


def test_exact_verification_and_disabled_pair_verification(manifest_factory) -> None:
    _, _, config = manifest_factory(count=3, duplicate=True)
    ingest = ingest_manifest(config)
    fingerprints, _ = fingerprint_manifest(config, ingest.manifest)
    exact = CandidatePair.normalized("RAW_SAMPLE_0", "RAW_SAMPLE_2", "raw_sha256", 0)
    result = verify_candidates([exact], ingest.manifest, fingerprints, config)[0]
    assert result.relation == "same_raw_file"
    config.verification.enabled = False
    nonexact = CandidatePair.normalized("RAW_SAMPLE_0", "RAW_SAMPLE_1", "phash", 2)
    disabled = verify_candidates([nonexact], ingest.manifest, fingerprints, config)[0]
    assert disabled.evidence["pair_verification"] == "disabled"


def test_normalized_cross_correlation_constant() -> None:
    zeros = np.zeros((8, 8))
    assert normalized_cross_correlation(zeros, zeros) == 1.0
    assert normalized_cross_correlation(zeros, np.ones((8, 8))) == 0.0


def test_parallel_verification_equals_serial_and_reuses_images(manifest_factory) -> None:
    _, _, config = manifest_factory(count=2)
    ingest = ingest_manifest(config)
    config.runtime.workers = 1
    fingerprints, _ = fingerprint_manifest(config, ingest.manifest)
    pair = CandidatePair.normalized("RAW_SAMPLE_0", "RAW_SAMPLE_1", "phash", 2)
    candidates = [pair] * 64
    serial, serial_stats = verify_candidates_with_stats(
        candidates, ingest.manifest, fingerprints, config
    )
    config.runtime.workers = 2
    config.verification.chunk_size = 8
    parallel, parallel_stats = verify_candidates_with_stats(
        candidates, ingest.manifest, fingerprints, config
    )
    assert parallel == serial
    assert serial_stats.image_cache_misses == 2
    assert serial_stats.image_cache_hits > 0
    assert parallel_stats.computed_pairs == len(candidates)
