#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

python -m pip install -e ".[benchmark]"
python -m medleakguard.cli benchmark --config configs/benchmark_paper.yaml

if [[ -f data/isic2019/ISIC_2019_Training_GroundTruth.csv ]]; then
  python -m medleakguard.cli run --config configs/isic2019.yaml
else
  printf 'ISIC 2019 data not found; obtain it under its license and see docs/datasets.md.\n'
fi

printf 'Paper benchmark directory: %s\n' "$(pwd)/outputs/benchmark_paper"

