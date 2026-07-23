#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

REPO=""
BRANCH="main"
PROFILE="demo"
OUTPUT="/content/medleakguard_outputs"
DATA_ROOT=""

usage() {
  printf 'Usage: %s --repo URL [--branch NAME] [--profile demo|quick|paper] [--output PATH] [--data-root PATH]\n' "$0"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo) REPO="${2:?missing --repo value}"; shift 2 ;;
    --branch) BRANCH="${2:?missing --branch value}"; shift 2 ;;
    --profile) PROFILE="${2:?missing --profile value}"; shift 2 ;;
    --output) OUTPUT="${2:?missing --output value}"; shift 2 ;;
    --data-root) DATA_ROOT="${2:?missing --data-root value}"; shift 2 ;;
    --help|-h) usage; exit 0 ;;
    *) printf 'Unknown argument: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$REPO" ]]; then
  printf '%s\n' '--repo is required' >&2
  exit 2
fi
if [[ "$REPO" == *"@"* ]]; then
  printf '%s\n' 'Repository URLs containing embedded credentials are not accepted.' >&2
  exit 2
fi

WORK_ROOT="/content/medleakguard"
printf 'Python: '; python --version
printf 'Platform: '; uname -a
printf 'Repository: %s\nBranch: %s\nProfile: %s\n' "$REPO" "$BRANCH" "$PROFILE"

if [[ ! -d "$WORK_ROOT/.git" ]]; then
  git clone --depth 1 --branch "$BRANCH" "$REPO" "$WORK_ROOT"
else
  CURRENT_ORIGIN="$(git -C "$WORK_ROOT" remote get-url origin)"
  if [[ "$CURRENT_ORIGIN" != "$REPO" ]]; then
    printf 'Existing clone origin mismatch: %s\n' "$CURRENT_ORIGIN" >&2
    exit 3
  fi
  if [[ -n "$(git -C "$WORK_ROOT" status --porcelain)" ]]; then
    printf '%s\n' 'Existing clone has local changes; refusing to update.' >&2
    exit 3
  fi
  git -C "$WORK_ROOT" fetch --depth 1 origin "$BRANCH"
  git -C "$WORK_ROOT" merge --ff-only "origin/$BRANCH"
fi

cd "$WORK_ROOT"
mkdir -p "$OUTPUT"
case "$PROFILE" in
  demo)
    python -m pip install -e .
    python -m medleakguard.cli demo --output "$OUTPUT/demo"
    REPORT="$OUTPUT/demo/audit_report.html"
    ;;
  quick)
    python -m pip install -e .
    python -m medleakguard.cli demo --output "$OUTPUT/demo"
    python -m medleakguard.cli benchmark --config configs/benchmark_quick.yaml
    cp -R outputs/benchmark_quick "$OUTPUT/"
    REPORT="$OUTPUT/demo/audit_report.html"
    ;;
  paper)
    python -m pip install -e ".[benchmark]"
    if [[ -z "$DATA_ROOT" ]]; then
      printf '%s\n' '--data-root is required for the paper profile.' >&2
      exit 4
    fi
    python -m medleakguard.cli benchmark --config configs/benchmark_paper.yaml
    cp -R outputs/benchmark_paper "$OUTPUT/"
    REPORT="$OUTPUT/benchmark_paper/benchmark_summary.json"
    ;;
  *)
    printf 'Unsupported profile: %s\n' "$PROFILE" >&2
    exit 2
    ;;
esac

python -m medleakguard.cli --help >/dev/null
python -c "import medleakguard; assert medleakguard.__version__"
ZIP_PATH="${OUTPUT%/}.zip"
(
  cd "$(dirname "$OUTPUT")"
  zip -qr "$ZIP_PATH" "$(basename "$OUTPUT")" -x '*/.private/*' '*/id_key'
)
test -s "$REPORT"
test -s "$ZIP_PATH"
printf 'Report: %s\nZIP: %s\n' "$REPORT" "$ZIP_PATH"

