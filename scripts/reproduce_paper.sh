#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

python -m pip install -e ".[benchmark]"
python -m medleakguard.cli benchmark --config configs/benchmark_paper.yaml

if [[ -f "data/isic2016/isic 2016/ISBI2016_ISIC_Part3B_Training_GroundTruth.csv" ]]; then
  python -m medleakguard.cli prepare-isic2016 \
    --data-root data/isic2016 \
    --manifest data/isic2016/medleakguard_manifest.csv
  python -m medleakguard.cli run --config configs/isic2016.yaml
else
  printf 'Kaggle ISIC 2016 data not found; download it and see docs/datasets.md.\n'
fi

printf 'Paper benchmark directory: %s\n' "$(pwd)/outputs/benchmark_paper"
