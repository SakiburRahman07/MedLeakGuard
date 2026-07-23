# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from medleakguard.config import AuditConfig


def pytest_configure(config: pytest.Config) -> None:
    """Give each run an isolated base directory that never needs prior cleanup."""
    if config.option.basetemp is None:
        config.option.basetemp = Path.cwd() / f".pytest-run-{uuid4().hex}"


@pytest.fixture
def manifest_factory(tmp_path: Path) -> Callable[..., tuple[pd.DataFrame, Path, AuditConfig]]:
    def factory(
        *,
        count: int = 8,
        duplicate: bool = False,
        corrupt: bool = False,
        privacy_mode: str = "hash",
    ) -> tuple[pd.DataFrame, Path, AuditConfig]:
        image_dir = tmp_path / f"images_{count}_{duplicate}_{corrupt}_{privacy_mode}"
        image_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for index in range(count):
            path = image_dir / f"image_{index}.png"
            if corrupt and index == count - 1:
                path.write_text("not an image", encoding="utf-8")
            elif duplicate and index == count - 1:
                path.write_bytes((image_dir / "image_0.png").read_bytes())
            else:
                rng = np.random.default_rng(index)
                array = np.clip(
                    np.indices((48, 48))[0] * 2 + rng.normal(0, 15, (48, 48)) + index * 8,
                    0,
                    255,
                ).astype(np.uint8)
                Image.fromarray(array).save(path)
            rows.append(
                {
                    "sample_id": f"RAW_SAMPLE_{index}",
                    "path": str(path),
                    "dataset_id": "a" if index < count // 2 else "b",
                    "split": ["train", "val", "test"][index % 3],
                    "label": "x" if index % 2 == 0 else "y",
                    "patient_id": f"RAW_PATIENT_{index // 2}",
                    "lesion_id": f"RAW_LESION_{index // 2}",
                    "exam_id": f"exam_{index}",
                    "study_id": f"study_{index}",
                    "series_id": f"series_{index}",
                    "institution_id": f"site_{index % 2}",
                    "device_id": f"device_{index % 3}",
                    "modality": "synthetic",
                    "acquisition_datetime": f"2024-01-{index + 1:02d}T00:00:00Z",
                    "source_uri": "https://example.invalid/source",
                    "source_version": "1",
                    "license": "Apache-2.0",
                }
            )
        frame = pd.DataFrame(rows)
        manifest = tmp_path / f"manifest_{count}_{duplicate}_{corrupt}_{privacy_mode}.csv"
        frame.to_csv(manifest, index=False)
        config = AuditConfig.model_validate(
            {
                "input": {"manifest": manifest},
                "privacy": {"mode": privacy_mode},
                "audit": {"shortcut_test": False, "permutation_count": 0},
                "splitting": {"local_iterations": 5},
                "runtime": {"output_dir": tmp_path / "output", "seed": 7},
            }
        )
        return frame, manifest, config

    return factory
