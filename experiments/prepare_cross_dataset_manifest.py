# SPDX-License-Identifier: Apache-2.0
"""Combine two locally permitted canonical manifests for overlap auditing."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--left-id", required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--right-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    left, right = pd.read_csv(args.left), pd.read_csv(args.right)
    for frame, dataset_id in ((left, args.left_id), (right, args.right_id)):
        if "sample_id" not in frame or "path" not in frame:
            raise ValueError("each input must contain canonical sample_id and path columns")
        frame["dataset_id"] = dataset_id
        frame["sample_id"] = dataset_id + ":" + frame["sample_id"].astype(str)
    combined = pd.concat([left, right], ignore_index=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
