#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

python -m pip install -e .
python -m medleakguard.cli demo --output outputs/demo
python -m medleakguard.cli benchmark --config configs/benchmark_quick.yaml
python -m pytest -q tests/integration/test_end_to_end.py
printf 'Demo report: %s\n' "$(pwd)/outputs/demo/audit_report.html"
printf 'Benchmark results: %s\n' "$(pwd)/outputs/benchmark_quick/benchmark_metrics.csv"

