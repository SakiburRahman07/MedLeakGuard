# SPDX-License-Identifier: Apache-2.0
"""Controlled contamination injection and evaluation."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

from medleakguard.config import AuditConfig
from medleakguard.demo import _medical_style_image
from medleakguard.pipeline import Auditor
from medleakguard.privacy import PrivacyGuard

IMAGE_TRANSFORMS = [
    "byte_copy",
    "lossless_resave",
    "jpeg_recompression",
    "resize",
    "crop_pad",
    "rotation",
    "flip",
    "brightness_contrast_gamma",
    "blur_noise",
    "label_conflict",
    "path_metadata_token",
    "renamed_cross_dataset_copy",
]


def _partition(identifier: str, calibration: float, development: float) -> str:
    value = int(hashlib.sha256(identifier.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if value < calibration:
        return "calibration"
    if value < calibration + development:
        return "development"
    return "test"


def _save_transform(source: Path, target: Path, kind: str, seed: int) -> None:
    rng = np.random.default_rng(seed)
    if kind in {"byte_copy", "renamed_cross_dataset_copy", "label_conflict", "path_metadata_token"}:
        shutil.copyfile(source, target)
        return
    with Image.open(source) as opened:
        image = opened.convert("L")
        if kind == "lossless_resave":
            image.save(target, format="BMP")
        elif kind == "jpeg_recompression":
            image.save(target, format="JPEG", quality=78)
        elif kind == "resize":
            image.resize((112, 104), Image.Resampling.LANCZOS).save(target)
        elif kind == "crop_pad":
            cropped = image.crop((6, 6, image.width - 6, image.height - 6))
            ImageOps.expand(cropped, border=6, fill=int(np.median(np.asarray(image)))).save(target)
        elif kind == "rotation":
            image.rotate(90, expand=True).save(target)
        elif kind == "flip":
            ImageOps.mirror(image).save(target)
        elif kind == "brightness_contrast_gamma":
            transformed = ImageEnhance.Brightness(image).enhance(1.08)
            transformed = ImageEnhance.Contrast(transformed).enhance(1.12)
            array = np.asarray(transformed, dtype=float) / 255
            array = np.clip(array**0.92 * 255, 0, 255).astype(np.uint8)
            Image.fromarray(array).save(target)
        elif kind == "blur_noise":
            blurred = np.asarray(image.filter(ImageFilter.GaussianBlur(0.7)), dtype=float)
            noisy = np.clip(blurred + rng.normal(0, 1.5, blurred.shape), 0, 255).astype(np.uint8)
            Image.fromarray(noisy).save(target)
        else:
            raise ValueError(f"unsupported contamination transform: {kind}")


def create_contaminated_dataset(
    root: Path,
    *,
    size: int,
    contamination_rate: float,
    seed: int,
    calibration_fraction: float,
    development_fraction: float,
) -> tuple[Path, Path]:
    """Generate a benchmark dataset and pair-level ground truth."""

    data = root / "images"
    data.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for index in range(size):
        label = "positive" if index % 4 == 0 else "negative"
        path = data / f"base_{index:06d}.png"
        Image.fromarray(_medical_style_image(seed + index, label), mode="L").save(path)
        records.append(
            {
                "sample_id": f"base_{index:06d}",
                "path": str(path),
                "dataset_id": "benchmark_a",
                "split": ["train", "val", "test"][index % 3],
                "label": label,
                "patient_id": f"patient_{index:06d}",
                "lesion_id": f"lesion_{index:06d}",
                "acquisition_datetime": f"2023-01-{index % 28 + 1:02d}T00:00:00Z",
                "source_uri": "https://example.invalid/medleakguard-benchmark",
                "source_version": "1",
                "license": "Apache-2.0",
            }
        )
    pair_records: list[dict[str, Any]] = []
    count_per_type = max(1, math.ceil(size * contamination_rate))
    for kind_index, kind in enumerate(IMAGE_TRANSFORMS):
        for occurrence in range(count_per_type):
            source_index = (kind_index * count_per_type + occurrence) % size
            source = records[source_index]
            suffix = (
                ".jpg"
                if kind == "jpeg_recompression"
                else ".bmp"
                if kind == "lossless_resave"
                else ".png"
            )
            target_dir = data / (
                "diagnosis_positive" if kind == "path_metadata_token" else "injected"
            )
            target_dir.mkdir(exist_ok=True)
            target = target_dir / f"{kind}_{occurrence:06d}{suffix}"
            _save_transform(
                Path(source["path"]), target, kind, seed + kind_index * 1000 + occurrence
            )
            derived_id = f"{kind}_{occurrence:06d}"
            derived = {
                **source,
                "sample_id": derived_id,
                "path": str(target),
                "dataset_id": (
                    "benchmark_b"
                    if kind == "renamed_cross_dataset_copy" or occurrence % 2
                    else "benchmark_a"
                ),
                "split": ["test", "val", "train"][(source_index + 1) % 3],
                "derived_from": source["sample_id"],
                "parent_sample_id": source["sample_id"],
            }
            if kind == "label_conflict":
                derived["label"] = "negative" if source["label"] == "positive" else "positive"
            if kind == "path_metadata_token":
                derived["non_feature_note"] = f"target_{source['label']}"
            records.append(derived)
            pair_id = f"{source['sample_id']}|{derived_id}|{kind}"
            pair_records.append(
                {
                    "sample_a": source["sample_id"],
                    "sample_b": derived_id,
                    "contamination_type": kind,
                    "is_positive": True,
                    "partition": _partition(pair_id, calibration_fraction, development_fraction),
                }
            )
    rng = np.random.default_rng(seed)
    for _index in range(max(50, count_per_type * 4)):
        left, right = rng.choice(size, 2, replace=False)
        pair_id = f"base_{left:06d}|base_{right:06d}|clean"
        pair_records.append(
            {
                "sample_a": f"base_{left:06d}",
                "sample_b": f"base_{right:06d}",
                "contamination_type": "clean_negative",
                "is_positive": False,
                "partition": _partition(pair_id, calibration_fraction, development_fraction),
            }
        )
    manifest_path = root / "manifest.csv"
    pd.DataFrame(records).to_csv(manifest_path, index=False)
    truth_path = root / "ground_truth.csv"
    pd.DataFrame(pair_records).to_csv(truth_path, index=False)
    return manifest_path, truth_path


def _best_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    candidates = sorted({0.0, 0.5, *scores.tolist()})
    best = (float("-inf"), 0.5)
    for threshold in candidates:
        predictions = scores >= threshold
        _, _, f1, _ = precision_recall_fscore_support(
            labels, predictions, average="binary", zero_division=0
        )
        candidate = (float(f1), float(threshold))
        if candidate > best:
            best = candidate
    return best[1]


def _ece(labels: np.ndarray, scores: np.ndarray, bins: int = 10) -> float:
    total = max(1, len(labels))
    value = 0.0
    for lower in np.linspace(0, 1, bins, endpoint=False):
        upper = lower + 1 / bins
        selected = (scores >= lower) & (scores < upper if upper < 1 else scores <= upper)
        if not selected.any():
            continue
        value += (
            selected.sum()
            / total
            * abs(float(labels[selected].mean()) - float(scores[selected].mean()))
        )
    return float(value)


def _evaluate_run(
    truth: pd.DataFrame,
    findings: pd.DataFrame,
    token_map: dict[str, str],
    image_count: int,
    runtime: float,
    peak_memory_mb: float,
) -> list[dict[str, Any]]:
    pair_scores: dict[tuple[str, str], float] = {}
    for _, row in findings.iterrows():
        if row["finding_type"] not in {"L0", "L1", "L2"}:
            continue
        first, second = sorted((str(row["sample_a"]), str(row["sample_b"])))
        key = (first, second)
        pair_scores[key] = max(pair_scores.get(key, 0.0), float(row["confidence"]))
    evaluated = truth.copy()
    evaluated["sample_a"] = evaluated["sample_a"].map(token_map)
    evaluated["sample_b"] = evaluated["sample_b"].map(token_map)
    evaluated["score"] = evaluated.apply(
        lambda row: pair_scores.get(tuple(sorted((row["sample_a"], row["sample_b"]))), 0.0),
        axis=1,
    )
    development = evaluated[evaluated["partition"].eq("development")]
    if development.empty:
        development = evaluated[evaluated["partition"].ne("test")]
    threshold = _best_threshold(
        development["is_positive"].to_numpy(dtype=bool),
        development["score"].to_numpy(dtype=float),
    )
    test = evaluated[evaluated["partition"].eq("test")]
    if test.empty:
        test = evaluated
    negatives = test[~test["is_positive"]]
    rows = []
    for contamination_type in IMAGE_TRANSFORMS:
        positives = test[test["is_positive"] & test["contamination_type"].eq(contamination_type)]
        subset = pd.concat([positives, negatives], ignore_index=True)
        labels = subset["is_positive"].to_numpy(dtype=bool)
        scores = subset["score"].to_numpy(dtype=float)
        predictions = scores >= threshold
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, predictions, average="binary", zero_division=0
        )
        average_precision = float(average_precision_score(labels, scores)) if labels.any() else 0.0
        false_positives = int((predictions & ~labels).sum())
        rows.append(
            {
                "contamination_type": contamination_type,
                "threshold": threshold,
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "average_precision": average_precision,
                "false_positives_per_1000": false_positives / max(1, image_count) * 1000,
                "ece": _ece(labels.astype(float), scores),
                "runtime_seconds": runtime,
                "peak_memory_mb": peak_memory_mb,
                "test_positive_pairs": len(positives),
                "test_negative_pairs": len(negatives),
            }
        )
    return rows


def run_benchmark(config: AuditConfig) -> Path:
    """Run configured controlled benchmarks and write actual result tables."""

    output_root = config.benchmark.output_dir
    output_root.mkdir(parents=True, exist_ok=True)
    all_metrics: list[dict[str, Any]] = []
    scalability: list[dict[str, Any]] = []
    for size in config.benchmark.sizes:
        for rate in config.benchmark.contamination_rates:
            run_name = f"n{size}_r{rate:.4f}".replace(".", "p")
            run_root = output_root / run_name
            manifest_path, truth_path = create_contaminated_dataset(
                run_root / "source",
                size=size,
                contamination_rate=rate,
                seed=config.runtime.seed,
                calibration_fraction=config.benchmark.calibration_fraction,
                development_fraction=config.benchmark.development_fraction,
            )
            run_config = config.model_copy(deep=True)
            run_config.input.manifest = manifest_path.resolve()
            run_config.input.folder = None
            run_config.runtime.output_dir = (run_root / "audit").resolve()
            run_config.runtime.seed = config.runtime.seed
            run_config.audit.permutation_count = min(config.audit.permutation_count, 20)
            run_config.audit.shortcut_test = False
            run_config.verification.multi_orientation = True
            run_config.runtime.cache_mode = "refresh"
            tracemalloc.start()
            start = time.perf_counter()
            result = Auditor(run_config).run()
            runtime = time.perf_counter() - start
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            findings = pd.read_csv(result.outputs["findings"])
            truth = pd.read_csv(truth_path)
            privacy = PrivacyGuard(run_config.privacy, run_config.runtime.output_dir)
            run_config.runtime.cache_mode = "reuse"
            cache_start = time.perf_counter()
            warm_result = Auditor(run_config).run()
            warm_runtime_seconds = time.perf_counter() - cache_start
            cache_hit = bool(warm_result.metrics["fingerprint_cache_hit"])
            cached_fingerprint_seconds = float(warm_result.metrics["fingerprint_seconds"])
            cold_detector_seconds = sum(
                float(result.metrics["stage_seconds"][stage])
                for stage in ("fingerprint", "candidates", "verification")
            )
            warm_detector_seconds = sum(
                float(warm_result.metrics["stage_seconds"][stage])
                for stage in ("fingerprint", "candidates", "verification")
            )
            identifiers = set(truth["sample_a"].astype(str)) | set(truth["sample_b"].astype(str))
            token_map = {
                identifier: privacy.token(identifier, "sample") for identifier in identifiers
            }
            metrics = _evaluate_run(
                truth,
                findings,
                token_map,
                size,
                runtime,
                max(float(result.metrics["peak_memory_mb"]), peak / (1024 * 1024)),
            )
            for row in metrics:
                row.update({"size": size, "contamination_rate": rate})
            all_metrics.extend(metrics)
            scalability.append(
                {
                    "size": size,
                    "contamination_rate": rate,
                    "runtime_seconds": runtime,
                    "peak_memory_mb": max(
                        float(result.metrics["peak_memory_mb"]), peak / (1024 * 1024)
                    ),
                    "generated_candidates": result.metrics["candidate_counts"]["unique"],
                    "verified_pairs": result.metrics["verified_pairs"],
                    "fingerprint_cache_hit": cache_hit,
                    "cached_fingerprint_seconds": cached_fingerprint_seconds,
                    "cache_speedup": float(result.metrics["fingerprint_seconds"])
                    / max(cached_fingerprint_seconds, 1e-12),
                    "warm_runtime_seconds": warm_runtime_seconds,
                    "warm_run_speedup": runtime / max(warm_runtime_seconds, 1e-12),
                    "cold_detector_seconds": cold_detector_seconds,
                    "warm_detector_seconds": warm_detector_seconds,
                    "detector_cache_speedup": cold_detector_seconds
                    / max(warm_detector_seconds, 1e-12),
                    "verification_cache_hits": warm_result.metrics["verification_cache_hits"],
                    "verification_computed_pairs_warm": warm_result.metrics[
                        "verification_computed_pairs"
                    ],
                    "cold_stage_seconds": json.dumps(result.metrics["stage_seconds"]),
                    "warm_stage_seconds": json.dumps(warm_result.metrics["stage_seconds"]),
                }
            )
    metrics_path = output_root / "benchmark_metrics.csv"
    pd.DataFrame(all_metrics).to_csv(metrics_path, index=False)
    pd.DataFrame(scalability).to_csv(output_root / "scalability_metrics.csv", index=False)
    summary = {
        "runs": len(scalability),
        "sizes": config.benchmark.sizes,
        "contamination_rates": config.benchmark.contamination_rates,
        "metrics_file": str(metrics_path),
        "note": "Thresholds were selected on development pairs and evaluated on untouched test pairs.",
    }
    (output_root / "benchmark_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return metrics_path
