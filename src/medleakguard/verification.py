# SPDX-License-Identifier: Apache-2.0
"""Candidate-pair image verification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from medleakguard.candidates import CandidatePair, hamming_distance
from medleakguard.config import AuditConfig
from medleakguard.fingerprints import canonical_pixels


@dataclass(slots=True)
class VerificationResult:
    sample_a: str
    sample_b: str
    status: str
    confidence: float
    evidence: dict[str, Any]
    relation: str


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


def verify_candidates(
    candidates: list[CandidatePair],
    manifest: Any,
    fingerprints: Any,
    config: AuditConfig,
) -> list[VerificationResult]:
    """Verify candidate pairs with exact and image-similarity evidence."""

    paths = dict(zip(manifest["sample_id"].astype(str), manifest["path"].astype(str), strict=True))
    fingerprint_rows = fingerprints.set_index("sample_id").to_dict(orient="index")
    results: list[VerificationResult] = []
    for pair in candidates:
        left_meta = fingerprint_rows[pair.sample_a]
        right_meta = fingerprint_rows[pair.sample_b]
        raw_equal = bool(left_meta.get("raw_sha256")) and left_meta.get(
            "raw_sha256"
        ) == right_meta.get("raw_sha256")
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
            results.append(
                VerificationResult(
                    pair.sample_a, pair.sample_b, "hard", 1.0, evidence, "same_raw_file"
                )
            )
            continue
        if pixel_equal:
            results.append(
                VerificationResult(
                    pair.sample_a, pair.sample_b, "hard", 1.0, evidence, "same_pixels"
                )
            )
            continue
        hash_distance = min(evidence["phash_distance"], evidence["dhash_distance"])
        if not config.verification.enabled:
            if pair.source == "embedding":
                status, confidence = "soft", max(0.5, 1.0 - float(pair.distance))
            elif hash_distance <= config.verification.hard_hamming:
                status, confidence = "hard", max(0.5, 1.0 - hash_distance / 64)
            elif hash_distance <= config.verification.soft_hamming:
                status, confidence = "soft", max(0.5, 1.0 - hash_distance / 64)
            else:
                status, confidence = "ambiguous", 0.0
            evidence["pair_verification"] = "disabled"
            results.append(
                VerificationResult(
                    pair.sample_a,
                    pair.sample_b,
                    status,
                    confidence,
                    evidence,
                    "near_duplicate",
                )
            )
            continue
        try:
            left_array, _ = canonical_pixels(Path(paths[pair.sample_a]))
            right_array, _ = canonical_pixels(Path(paths[pair.sample_b]))
        except Exception as exc:
            evidence["verification_error"] = f"{type(exc).__name__}: {exc}"
            results.append(
                VerificationResult(
                    pair.sample_a, pair.sample_b, "ambiguous", 0.0, evidence, "near_duplicate"
                )
            )
            continue
        left_ratio = left_array.shape[1] / max(1, left_array.shape[0])
        right_ratio = right_array.shape[1] / max(1, right_array.shape[0])
        ratio_delta = abs(left_ratio - right_ratio) / max(left_ratio, right_ratio, 1e-12)
        evidence["aspect_ratio_delta"] = ratio_delta
        best_ssim, best_ncc, best_orientation = -1.0, -1.0, "identity"
        for orientation, oriented in _orientations(
            right_array, config.verification.multi_orientation
        ):
            left_norm, right_norm = _normalize_pair(
                left_array, oriented, config.verification.max_side
            )
            score_ssim = float(
                structural_similarity(left_norm, right_norm, data_range=1.0)  # type: ignore[no-untyped-call]
            )
            score_ncc = normalized_cross_correlation(left_norm, right_norm)
            if max(score_ssim, score_ncc) > max(best_ssim, best_ncc):
                best_ssim, best_ncc, best_orientation = score_ssim, score_ncc, orientation
        evidence.update({"ssim": best_ssim, "ncc": best_ncc, "orientation": best_orientation})
        if config.verification.use_orb:
            left_norm, right_norm = _normalize_pair(
                left_array, right_array, config.verification.max_side
            )
            evidence["orb_match_ratio"] = _orb_score(left_norm, right_norm)
        aspect_ok = ratio_delta <= config.verification.aspect_ratio_tolerance
        hard = (
            aspect_ok
            and hash_distance <= config.verification.hard_hamming
            and (
                best_ssim >= config.verification.hard_ssim
                or best_ncc >= config.verification.hard_ncc
            )
        )
        soft = hash_distance <= config.verification.soft_hamming and (
            best_ssim >= config.verification.soft_ssim or best_ncc >= config.verification.soft_ssim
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
        results.append(
            VerificationResult(
                pair.sample_a, pair.sample_b, status, confidence, evidence, "near_duplicate"
            )
        )
    return results
