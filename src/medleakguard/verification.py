# SPDX-License-Identifier: Apache-2.0
"""Deterministic, parallel candidate-pair image verification."""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from medleakguard.candidates import CandidatePair, hamming_distance
from medleakguard.config import AuditConfig, VerificationConfig
from medleakguard.fingerprints import canonical_pixels


@dataclass(slots=True)
class VerificationResult:
    sample_a: str
    sample_b: str
    status: str
    confidence: float
    evidence: dict[str, Any]
    relation: str


@dataclass(slots=True)
class VerificationStats:
    total_pairs: int = 0
    computed_pairs: int = 0
    image_cache_hits: int = 0
    image_cache_misses: int = 0
    image_cache_evictions: int = 0
    elapsed_seconds: float = 0.0

    def add(self, other: VerificationStats) -> None:
        self.computed_pairs += other.computed_pairs
        self.image_cache_hits += other.image_cache_hits
        self.image_cache_misses += other.image_cache_misses
        self.image_cache_evictions += other.image_cache_evictions


class ImageArrayCache:
    """Byte-bounded LRU cache that retains exact canonical arrays."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max(0, max_bytes)
        self.current_bytes = 0
        self.values: OrderedDict[str, np.ndarray] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, path: str) -> np.ndarray:
        cached = self.values.pop(path, None)
        if cached is not None:
            self.values[path] = cached
            self.hits += 1
            return cached
        self.misses += 1
        array, _ = canonical_pixels(Path(path))
        if self.max_bytes <= 0 or array.nbytes > self.max_bytes:
            return array
        while self.values and self.current_bytes + array.nbytes > self.max_bytes:
            _, removed = self.values.popitem(last=False)
            self.current_bytes -= removed.nbytes
            self.evictions += 1
        self.values[path] = array
        self.current_bytes += array.nbytes
        return array

    def stats(self, computed_pairs: int) -> VerificationStats:
        return VerificationStats(
            computed_pairs=computed_pairs,
            image_cache_hits=self.hits,
            image_cache_misses=self.misses,
            image_cache_evictions=self.evictions,
        )


def _gray(array: np.ndarray) -> np.ndarray:
    if array.ndim == 3 and array.shape[-1] >= 3:
        array = (
            0.299 * array[..., 0].astype(float)
            + 0.587 * array[..., 1].astype(float)
            + 0.114 * array[..., 2].astype(float)
        )
    values = array.astype(np.float64)
    low, high = float(values.min()), float(values.max())
    if high <= low:
        return np.zeros(values.shape[:2], dtype=np.float64)
    return (values - low) / (high - low)


def _resize(array: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    image = Image.fromarray(np.clip(array * 255, 0, 255).astype(np.uint8), mode="L")
    return (
        np.asarray(image.resize((shape[1], shape[0]), Image.Resampling.LANCZOS), dtype=float) / 255
    )


def _normalize_pair(
    left: np.ndarray, right: np.ndarray, max_side: int
) -> tuple[np.ndarray, np.ndarray]:
    height = min(max(left.shape[0], right.shape[0]), max_side)
    width = min(max(left.shape[1], right.shape[1]), max_side)
    shape = (max(height, 8), max(width, 8))
    return _resize(_gray(left), shape), _resize(_gray(right), shape)


def normalized_cross_correlation(left: np.ndarray, right: np.ndarray) -> float:
    """Calculate finite normalized cross-correlation."""

    left_centered = left - left.mean()
    right_centered = right - right.mean()
    denominator = float(np.linalg.norm(left_centered) * np.linalg.norm(right_centered))
    if denominator <= 1e-12:
        return 1.0 if np.allclose(left, right) else 0.0
    return float(np.sum(left_centered * right_centered) / denominator)


def _orientations(array: np.ndarray, enabled: bool) -> list[tuple[str, np.ndarray]]:
    if not enabled:
        return [("identity", array)]
    values = [(f"rotate_{turn * 90}", np.rot90(array, turn)) for turn in range(4)]
    values.extend(
        (f"flip_rotate_{turn * 90}", np.fliplr(np.rot90(array, turn))) for turn in range(4)
    )
    return values


def _orb_score(left: np.ndarray, right: np.ndarray) -> float | None:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("ORB verification requires 'medleakguard[opencv]'") from exc
    orb = cv2.ORB_create(nfeatures=500)
    key_left, desc_left = orb.detectAndCompute((left * 255).astype(np.uint8), None)
    key_right, desc_right = orb.detectAndCompute((right * 255).astype(np.uint8), None)
    if desc_left is None or desc_right is None or not key_left or not key_right:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(desc_left, desc_right)
    if not matches:
        return 0.0
    good = [match for match in matches if match.distance <= 48]
    return len(good) / max(1, min(len(key_left), len(key_right)))


def _verify_pair(
    pair: CandidatePair,
    paths: dict[str, str],
    fingerprint_rows: dict[str, dict[str, Any]],
    verification: VerificationConfig,
    image_cache: ImageArrayCache,
) -> VerificationResult:
    left_meta = fingerprint_rows[pair.sample_a]
    right_meta = fingerprint_rows[pair.sample_b]
    raw_equal = bool(left_meta.get("raw_sha256")) and left_meta.get("raw_sha256") == right_meta.get(
        "raw_sha256"
    )
    pixel_equal = bool(left_meta.get("pixel_sha256")) and left_meta.get(
        "pixel_sha256"
    ) == right_meta.get("pixel_sha256")
    evidence: dict[str, Any] = {
        "candidate_source": pair.source,
        "candidate_distance": pair.distance,
        "raw_equal": raw_equal,
        "pixel_equal": pixel_equal,
        "phash_distance": hamming_distance(
            str(left_meta.get("phash", "")), str(right_meta.get("phash", ""))
        ),
        "dhash_distance": hamming_distance(
            str(left_meta.get("dhash", "")), str(right_meta.get("dhash", ""))
        ),
    }
    if raw_equal:
        return VerificationResult(
            pair.sample_a, pair.sample_b, "hard", 1.0, evidence, "same_raw_file"
        )
    if pixel_equal:
        return VerificationResult(
            pair.sample_a, pair.sample_b, "hard", 1.0, evidence, "same_pixels"
        )
    hash_distance = min(evidence["phash_distance"], evidence["dhash_distance"])
    if not verification.enabled:
        if pair.source == "embedding":
            status, confidence = "soft", max(0.5, 1.0 - float(pair.distance))
        elif hash_distance <= verification.hard_hamming:
            status, confidence = "hard", max(0.5, 1.0 - hash_distance / 64)
        elif hash_distance <= verification.soft_hamming:
            status, confidence = "soft", max(0.5, 1.0 - hash_distance / 64)
        else:
            status, confidence = "ambiguous", 0.0
        evidence["pair_verification"] = "disabled"
        return VerificationResult(
            pair.sample_a, pair.sample_b, status, confidence, evidence, "near_duplicate"
        )
    try:
        left_array = image_cache.get(paths[pair.sample_a])
        right_array = image_cache.get(paths[pair.sample_b])
    except Exception as exc:
        evidence["verification_error"] = f"{type(exc).__name__}: {exc}"
        return VerificationResult(
            pair.sample_a, pair.sample_b, "ambiguous", 0.0, evidence, "near_duplicate"
        )
    left_ratio = left_array.shape[1] / max(1, left_array.shape[0])
    right_ratio = right_array.shape[1] / max(1, right_array.shape[0])
    ratio_delta = abs(left_ratio - right_ratio) / max(left_ratio, right_ratio, 1e-12)
    evidence["aspect_ratio_delta"] = ratio_delta
    best_ssim, best_ncc, best_orientation = -1.0, -1.0, "identity"
    for orientation, oriented in _orientations(right_array, verification.multi_orientation):
        left_norm, right_norm = _normalize_pair(left_array, oriented, verification.max_side)
        score_ssim = float(
            structural_similarity(left_norm, right_norm, data_range=1.0)  # type: ignore[no-untyped-call]
        )
        score_ncc = normalized_cross_correlation(left_norm, right_norm)
        if max(score_ssim, score_ncc) > max(best_ssim, best_ncc):
            best_ssim, best_ncc, best_orientation = score_ssim, score_ncc, orientation
    evidence.update({"ssim": best_ssim, "ncc": best_ncc, "orientation": best_orientation})
    if verification.use_orb:
        left_norm, right_norm = _normalize_pair(left_array, right_array, verification.max_side)
        evidence["orb_match_ratio"] = _orb_score(left_norm, right_norm)
    aspect_ok = ratio_delta <= verification.aspect_ratio_tolerance
    hard = (
        aspect_ok
        and hash_distance <= verification.hard_hamming
        and (best_ssim >= verification.hard_ssim or best_ncc >= verification.hard_ncc)
    )
    soft = hash_distance <= verification.soft_hamming and (
        best_ssim >= verification.soft_ssim or best_ncc >= verification.soft_ssim
    )
    if hard:
        confidence = min(0.999, max(best_ssim, (best_ncc + 1) / 2))
        status = "hard"
    elif soft or pair.source == "embedding":
        confidence = max(0.5, min(0.97, max(best_ssim, (best_ncc + 1) / 2)))
        status = "soft"
    else:
        confidence = max(0.0, min(0.49, max(best_ssim, (best_ncc + 1) / 2)))
        status = "ambiguous"
    return VerificationResult(
        pair.sample_a, pair.sample_b, status, confidence, evidence, "near_duplicate"
    )


_WORKER_PATHS: dict[str, str] = {}
_WORKER_FINGERPRINTS: dict[str, dict[str, Any]] = {}
_WORKER_VERIFICATION: VerificationConfig | None = None
_WORKER_CACHE: ImageArrayCache | None = None
_THREAD_LIMITER: Any = None


def _initialize_worker(
    paths: dict[str, str],
    fingerprints: dict[str, dict[str, Any]],
    verification: VerificationConfig,
    cache_bytes: int,
) -> None:
    global _WORKER_PATHS, _WORKER_FINGERPRINTS, _WORKER_VERIFICATION, _WORKER_CACHE
    global _THREAD_LIMITER
    _WORKER_PATHS = paths
    _WORKER_FINGERPRINTS = fingerprints
    _WORKER_VERIFICATION = verification
    _WORKER_CACHE = ImageArrayCache(cache_bytes)
    try:
        from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]
    except ImportError:
        return
    _THREAD_LIMITER = threadpool_limits(limits=1)
    _THREAD_LIMITER.__enter__()


def _verify_worker_chunk(
    task: tuple[int, list[CandidatePair]],
) -> tuple[int, list[VerificationResult], VerificationStats]:
    index, pairs = task
    assert _WORKER_VERIFICATION is not None and _WORKER_CACHE is not None
    before_hits = _WORKER_CACHE.hits
    before_misses = _WORKER_CACHE.misses
    before_evictions = _WORKER_CACHE.evictions
    results = [
        _verify_pair(
            pair,
            _WORKER_PATHS,
            _WORKER_FINGERPRINTS,
            _WORKER_VERIFICATION,
            _WORKER_CACHE,
        )
        for pair in pairs
    ]
    stats = VerificationStats(
        computed_pairs=len(pairs),
        image_cache_hits=_WORKER_CACHE.hits - before_hits,
        image_cache_misses=_WORKER_CACHE.misses - before_misses,
        image_cache_evictions=_WORKER_CACHE.evictions - before_evictions,
    )
    return index, results, stats


def verify_candidates_with_stats(
    candidates: list[CandidatePair],
    manifest: Any,
    fingerprints: Any,
    config: AuditConfig,
    *,
    on_chunk: Callable[[int, list[VerificationResult]], None] | None = None,
) -> tuple[list[VerificationResult], VerificationStats]:
    """Verify candidates in deterministic chunks and return resource counters."""

    started = time.perf_counter()
    paths = dict(zip(manifest["sample_id"].astype(str), manifest["path"].astype(str), strict=True))
    fingerprint_rows = fingerprints.set_index("sample_id").to_dict(orient="index")
    workers = config.runtime.resolved_workers
    size = config.verification.chunk_size
    tasks = [(start, candidates[start : start + size]) for start in range(0, len(candidates), size)]
    stats = VerificationStats(total_pairs=len(candidates))
    ordered: list[VerificationResult] = []
    total_cache_bytes = config.verification.image_cache_mb * 1024 * 1024
    if workers > 1 and len(candidates) >= 64:
        cache_bytes = total_cache_bytes // workers
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_initialize_worker,
            initargs=(paths, fingerprint_rows, config.verification, cache_bytes),
        ) as executor:
            completed = executor.map(_verify_worker_chunk, tasks, chunksize=1)
            for start, chunk_results, chunk_stats in completed:
                ordered.extend(chunk_results)
                stats.add(chunk_stats)
                if on_chunk is not None:
                    on_chunk(start, chunk_results)
    else:
        image_cache = ImageArrayCache(total_cache_bytes)
        for start, pairs in tasks:
            chunk_results = [
                _verify_pair(pair, paths, fingerprint_rows, config.verification, image_cache)
                for pair in pairs
            ]
            ordered.extend(chunk_results)
            if on_chunk is not None:
                on_chunk(start, chunk_results)
        stats.add(image_cache.stats(len(candidates)))
    stats.elapsed_seconds = time.perf_counter() - started
    return ordered, stats


def verify_candidates(
    candidates: list[CandidatePair],
    manifest: Any,
    fingerprints: Any,
    config: AuditConfig,
) -> list[VerificationResult]:
    """Verify candidate pairs while retaining the original public interface."""

    results, _ = verify_candidates_with_stats(candidates, manifest, fingerprints, config)
    return results
