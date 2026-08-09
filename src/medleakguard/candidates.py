# SPDX-License-Identifier: Apache-2.0
"""Subquadratic candidate generation."""

from __future__ import annotations

import heapq
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from medleakguard.config import AuditConfig


@dataclass(slots=True)
class BKNode:
    value: str
    sample_ids: list[str]
    children: dict[int, BKNode]


def hamming_distance(left: str, right: str) -> int:
    """Return bit Hamming distance between equal-width hexadecimal hashes."""

    if not left or not right or len(left) != len(right):
        return 10**9
    return (int(left, 16) ^ int(right, 16)).bit_count()


@dataclass(frozen=True, order=True)
class CandidatePair:
    sample_a: str
    sample_b: str
    source: str
    distance: float

    @classmethod
    def normalized(cls, left: str, right: str, source: str, distance: float) -> CandidatePair:
        first, second = sorted((left, right))
        return cls(first, second, source, float(distance))


class BKTree:
    """Minimal BK-tree for fixed-width perceptual hashes."""

    def __init__(self) -> None:
        self.root: BKNode | None = None

    def add(self, value: str, sample_id: str) -> None:
        if self.root is None:
            self.root = BKNode(value, [sample_id], {})
            return
        node = self.root
        while True:
            distance = hamming_distance(value, node.value)
            if distance == 0:
                node.sample_ids.append(sample_id)
                return
            children = node.children
            child = children.get(distance)
            if child is None:
                children[distance] = BKNode(value, [sample_id], {})
                return
            node = child

    def query(
        self, value: str, max_distance: int, max_results: int | None = None
    ) -> list[tuple[int, str]]:
        if self.root is None:
            return []
        results: list[tuple[int, str]] = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            distance = hamming_distance(value, node.value)
            if distance <= max_distance:
                results.extend((distance, sample_id) for sample_id in node.sample_ids)
            lower, upper = distance - max_distance, distance + max_distance
            stack.extend(child for edge, child in node.children.items() if lower <= edge <= upper)
        if max_results is not None:
            return heapq.nsmallest(max_results, results)
        return sorted(results)


def _exact_pairs(frame: pd.DataFrame, column: str, source: str) -> Iterable[CandidatePair]:
    valid = frame[frame[column].fillna("").astype(str).ne("")]
    for _, group in valid.groupby(column, sort=True):
        identifiers = sorted(group["sample_id"].astype(str))
        anchor = identifiers[0]
        for other in identifiers[1:]:
            yield CandidatePair.normalized(anchor, other, source, 0)


def _perceptual_pairs(
    frame: pd.DataFrame,
    column: str,
    max_distance: int,
    max_candidates_per_sample: int,
) -> Iterable[CandidatePair]:
    tree = BKTree()
    for row in frame.sort_values("sample_id").itertuples(index=False):
        value = str(getattr(row, column, "") or "")
        sample_id = str(row.sample_id)
        if not value:
            continue
        for distance, other in tree.query(value, max_distance, max_candidates_per_sample):
            yield CandidatePair.normalized(sample_id, other, column, distance)
        tree.add(value, sample_id)


def _embedding_pairs(frame: pd.DataFrame, config: AuditConfig) -> Iterable[CandidatePair]:
    if "embedding" not in frame or frame["embedding"].isna().all():
        return []
    valid = frame[frame["embedding"].notna()].copy()
    vectors = np.asarray(valid["embedding"].tolist(), dtype=np.float32)
    if not len(vectors):
        return []
    try:
        import faiss
    except ImportError:
        from sklearn.neighbors import NearestNeighbors

        count = min(config.candidates.embedding_neighbors + 1, len(vectors))
        model = NearestNeighbors(n_neighbors=count, metric="cosine").fit(vectors)
        distances, indices = model.kneighbors(vectors)
        pairs = []
        sample_ids = valid["sample_id"].astype(str).tolist()
        for row_index, (row_distances, row_indices) in enumerate(
            zip(distances, indices, strict=True)
        ):
            for distance, neighbor in zip(row_distances[1:], row_indices[1:], strict=True):
                cosine = 1.0 - float(distance)
                if cosine >= config.candidates.embedding_min_cosine:
                    pairs.append(
                        CandidatePair.normalized(
                            sample_ids[row_index],
                            sample_ids[int(neighbor)],
                            "embedding",
                            1.0 - cosine,
                        )
                    )
        return pairs
    normalized = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    index = faiss.IndexFlatIP(normalized.shape[1])
    index.add(normalized)
    count = min(config.candidates.embedding_neighbors + 1, len(normalized))
    similarities, indices = index.search(normalized, count)
    pairs = []
    sample_ids = valid["sample_id"].astype(str).tolist()
    for row_index in range(len(normalized)):
        for cosine, neighbor in zip(
            similarities[row_index, 1:], indices[row_index, 1:], strict=True
        ):
            if float(cosine) >= config.candidates.embedding_min_cosine:
                pairs.append(
                    CandidatePair.normalized(
                        sample_ids[row_index],
                        sample_ids[int(neighbor)],
                        "embedding",
                        1.0 - float(cosine),
                    )
                )
    return pairs


def generate_candidates(
    fingerprints: pd.DataFrame, config: AuditConfig
) -> tuple[list[CandidatePair], dict[str, int]]:
    """Generate unique candidate pairs and counts by source."""

    candidates: dict[tuple[str, str], CandidatePair] = {}
    counts: dict[str, int] = {}
    streams: list[Iterable[CandidatePair]] = [
        _exact_pairs(fingerprints, "raw_sha256", "raw_sha256"),
        _exact_pairs(fingerprints, "pixel_sha256", "pixel_sha256"),
        _perceptual_pairs(
            fingerprints,
            "phash",
            config.candidates.perceptual_max_distance,
            config.candidates.max_candidates_per_sample,
        ),
        _perceptual_pairs(
            fingerprints,
            "dhash",
            config.candidates.perceptual_max_distance,
            config.candidates.max_candidates_per_sample,
        ),
        _embedding_pairs(fingerprints, config),
    ]
    for stream in streams:
        for pair in stream:
            counts[pair.source] = counts.get(pair.source, 0) + 1
            key = (pair.sample_a, pair.sample_b)
            previous = candidates.get(key)
            priority = {"raw_sha256": 0, "pixel_sha256": 1, "phash": 2, "dhash": 3, "embedding": 4}
            if previous is None or priority[pair.source] < priority[previous.source]:
                candidates[key] = pair
    result = sorted(candidates.values())
    counts["unique"] = len(result)
    return result, counts
