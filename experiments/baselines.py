# SPDX-License-Identifier: Apache-2.0
"""Version-gated baseline adapters for reproducible comparisons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from medleakguard.candidates import hamming_distance


def exact_hash_pairs(fingerprints: pd.DataFrame, column: str) -> set[tuple[str, str]]:
    """Return star-grouped exact pairs for raw or decoded-pixel hashes."""

    pairs: set[tuple[str, str]] = set()
    for _, group in fingerprints[fingerprints[column].fillna("").ne("")].groupby(column):
        samples = sorted(group["sample_id"].astype(str))
        if samples:
            pairs.update((samples[0], other) for other in samples[1:])
    return pairs


def phash_pairs(fingerprints: pd.DataFrame, max_distance: int = 10) -> set[tuple[str, str]]:
    """Reference all-pairs pHash baseline for controlled benchmark sizes only."""

    rows = fingerprints[fingerprints["phash"].fillna("").ne("")][["sample_id", "phash"]]
    values = list(rows.itertuples(index=False, name=None))
    return {
        tuple(sorted((str(left_id), str(right_id))))
        for index, (left_id, left_hash) in enumerate(values)
        for right_id, right_hash in values[index + 1 :]
        if hamming_distance(str(left_hash), str(right_hash)) <= max_distance
    }


def sklearn_group_split(samples: pd.DataFrame, group_column: str, seed: int = 42) -> pd.DataFrame:
    """Produce a deterministic 70/15/15 scikit-learn group baseline."""

    if samples[group_column].isna().any():
        raise ValueError(f"{group_column} must be complete for the group-aware baseline")
    first = GroupShuffleSplit(n_splits=1, train_size=0.70, random_state=seed)
    train_indices, rest_indices = next(
        first.split(samples, groups=samples[group_column].astype(str))
    )
    rest = samples.iloc[rest_indices]
    second = GroupShuffleSplit(n_splits=1, train_size=0.50, random_state=seed)
    val_local, test_local = next(second.split(rest, groups=rest[group_column].astype(str)))
    assignments = pd.Series(index=samples.index, dtype="string")
    assignments.iloc[train_indices] = "train"
    assignments.iloc[rest_indices[val_local]] = "val"
    assignments.iloc[rest_indices[test_local]] = "test"
    return pd.DataFrame({"sample_id": samples["sample_id"], "split": assignments})


def cleanlab_near_duplicates(features: np.ndarray, labels: list[str]) -> pd.DataFrame:
    """Run Cleanlab Datalab's supported near-duplicate issue interface."""

    try:
        from cleanlab import Datalab
    except ImportError as exc:
        raise RuntimeError("Cleanlab baseline requires 'medleakguard[baselines]'") from exc
    lab = Datalab(data={"label": labels}, label_name="label")
    lab.find_issues(features=features, issue_types={"near_duplicate": {}})
    return lab.get_issues("near_duplicate")


def deepchecks_similar_image_leakage(train_data: Any, test_data: Any) -> Any:
    """Run Deepchecks on caller-prepared VisionData objects."""

    try:
        from deepchecks.vision.checks import SimilarImageLeakage
    except ImportError as exc:
        raise RuntimeError("Deepchecks baseline requires 'medleakguard[baselines]'") from exc
    check = SimilarImageLeakage()
    return check.run(train_dataset=train_data, test_dataset=test_data)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fingerprints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frame = pd.read_parquet(args.fingerprints)
    output = {
        "raw_sha256_pairs": len(exact_hash_pairs(frame, "raw_sha256")),
        "pixel_sha256_pairs": len(exact_hash_pairs(frame, "pixel_sha256")),
        "phash_pairs": len(phash_pairs(frame)),
        "datasail": "not run: v0.1.0 has no semantically valid image-near-duplicate interface",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
