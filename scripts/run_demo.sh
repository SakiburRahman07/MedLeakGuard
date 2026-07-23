#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

OUTPUT="${1:-outputs/demo}"
python -m medleakguard.cli demo --output "$OUTPUT"
python -m medleakguard.cli --help >/dev/null
test -s "$OUTPUT/audit_report.html"
printf 'Report: %s\n' "$(cd "$(dirname "$OUTPUT/audit_report.html")" && pwd)/audit_report.html"

