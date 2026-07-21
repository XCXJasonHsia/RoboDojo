#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../config.env"

cd "${ROBODOJO_ROOT}"
mkdir -p "${LOG_ROOT}"

LOG_FILE="${LOG_ROOT}/eval_${EXP_NAME}_${CKPT_NAME}_$(date +%Y%m%d_%H%M%S).log"

[[ -d "${POLICY_DIR}" ]] || {
  echo "[FAIL] Policy dir not found: ${POLICY_DIR}" >&2
  exit 1
}

echo "[INFO] task=${TASK_NAME}"
echo "[INFO] ckpt=${CKPT_NAME}"
echo "[INFO] eval_num=${EVAL_NUM}"
echo "[INFO] log=${LOG_FILE}"

EVAL_NUM="${EVAL_NUM}" bash scripts/robodojo.sh eval \
  --dataset "${BENCH_NAME}" \
  --task "${TASK_NAME}" \
  --ckpt "${CKPT_NAME}" \
  --env-cfg "${ENV_CFG}" \
  --action-type "${ACTION_TYPE}" \
  --seed "${SEED}" \
  --policy-gpu "${POLICY_GPU}" \
  --env-gpu "${ENV_GPU}" \
  --policy-env "${POLICY_ENV}" \
  --eval-env "${EVAL_ENV}" \
  --policy-dir "${POLICY_DIR}" \
  2>&1 | tee "${LOG_FILE}"

exit "${PIPESTATUS[0]}"

