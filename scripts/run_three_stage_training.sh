#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

echo "[pipeline] repo_root=${REPO_ROOT}"
echo "[pipeline] launching 3-stage training pipeline..."

python3 pipeline/run_three_stage_pipeline.py "$@"

echo "[pipeline] completed."
