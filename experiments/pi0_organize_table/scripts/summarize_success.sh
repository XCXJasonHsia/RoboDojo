#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../config.env"

cd "${ROBODOJO_ROOT}"
mkdir -p "${OUTPUT_ROOT}"

EVAL_ROOT="${ROBODOJO_EVAL_ROOT:-${ROBODOJO_ROOT}/eval_result/RoboDojo}"
SUMMARY_FILE="${EVAL_ROOT}/_summary.md"

ROBODOJO_EVAL_ROOT="${EVAL_ROOT}" python3 scripts/internal/summarize_result.py

echo "[INFO] wrote ${SUMMARY_FILE}"
echo "[INFO] organize_table rows:"
grep -n "${TASK_NAME}" "${SUMMARY_FILE}" || true
