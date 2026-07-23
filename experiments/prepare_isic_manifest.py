# SPDX-License-Identifier: Apache-2.0
"""Join locally obtained ISIC ground truth and lesion metadata."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    truth = pd.read_csv(args.ground_truth)
    metadata = pd.read_csv(args.metadata)
    if "image" not in truth or "image" not in metadata:
        raise ValueError("both ISIC files must contain the official 'image' column")
    merged = truth.merge(metadata, on="image", how="left", validate="one_to_one")
    label_columns = [column for column in truth.columns if column != "image"]
    active = merged[label_columns].apply(pd.to_numeric, errors="coerce").fillna(0).gt(0)
    merged["sample_id"] = merged["image"].astype(str)
    merged["path"] = merged["sample_id"].map(
        lambda value: str((args.image_root / f"{value}.jpg").resolve())
    )
    merged["dataset_id"] = "isic2019"
    merged["label"] = active.idxmax(axis=1).where(active.sum(axis=1).eq(1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
