#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

DATA_ROOT="${1:-data/isic2016}"
OUTPUT="${2:-outputs/isic2016}"

python -m medleakguard.cli isic2016 \
  --data-root "$DATA_ROOT" \
  --output "$OUTPUT"

printf 'ISIC 2016 report: %s\n' "$(pwd)/$OUTPUT/audit_report.html"
