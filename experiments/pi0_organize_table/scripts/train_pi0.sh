#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../config.env"

mkdir -p "${OUTPUT_ROOT}" "${LOG_ROOT}"

LOG_FILE="${LOG_ROOT}/train_${EXP_NAME}_$(date +%Y%m%d_%H%M%S).log"

fail() { echo "[FAIL] $*" >&2; exit 1; }

[[ -d "${ORGANIZE_TABLE_DATA_DIR}" ]] || fail "Training data not found: ${ORGANIZE_TABLE_DATA_DIR}. Run download_organize_table_data.sh first."
[[ -d "${POLICY_DIR}" ]] || fail "Policy dir not found: ${POLICY_DIR}. Initialize XPolicyLab and install the pi0 policy first."

cd "${POLICY_DIR}"

export ROBODOJO_DATASET_DIR="${ORGANIZE_TABLE_DATA_DIR}"
export ROBODOJO_OUTPUT_DIR="${OUTPUT_ROOT}"
export ROBODOJO_TASK_NAME="${TASK_NAME}"
export ROBODOJO_ENV_CFG="${ENV_CFG}"
export PI0_BASE_CKPT
export PI0_FINETUNED_CKPT

echo "[INFO] policy_dir=${POLICY_DIR}"
echo "[INFO] data=${ROBODOJO_DATASET_DIR}"
echo "[INFO] output=${ROBODOJO_OUTPUT_DIR}"
echo "[INFO] log=${LOG_FILE}"

if [[ -n "${TRAIN_ENTRY}" ]]; then
  echo "[INFO] running TRAIN_ENTRY=${TRAIN_ENTRY}"
  bash -lc "${TRAIN_ENTRY}" 2>&1 | tee "${LOG_FILE}"
  exit "${PIPESTATUS[0]}"
fi

if [[ -x "./train.sh" ]]; then
  cmd=(./train.sh "${BENCH_NAME}" "${TASK_NAME}" "${PI0_BASE_CKPT}" "${PI0_FINETUNED_CKPT}" "${ACTION_TYPE}" "${SEED}" "${POLICY_GPU}" "${POLICY_ENV}")
  if [[ -n "${MAX_STEPS}" ]]; then
    export MAX_STEPS
  fi
  printf '[INFO] running:'
  printf ' %q' "${cmd[@]}"
  printf '\n'
  "${cmd[@]}" 2>&1 | tee "${LOG_FILE}"
  exit "${PIPESTATUS[0]}"
fi

if [[ -f "./train.py" ]]; then
  cmd=(python -u train.py --dataset_dir "${ROBODOJO_DATASET_DIR}" --task "${TASK_NAME}" --output_dir "${ROBODOJO_OUTPUT_DIR}" --base_ckpt "${PI0_BASE_CKPT}" --run_name "${PI0_FINETUNED_CKPT}")
  if [[ -n "${MAX_STEPS}" ]]; then
    cmd+=(--max_steps "${MAX_STEPS}")
  fi
  printf '[INFO] running:'
  printf ' %q' "${cmd[@]}"
  printf '\n'
  "${cmd[@]}" 2>&1 | tee "${LOG_FILE}"
  exit "${PIPESTATUS[0]}"
fi

fail "No known pi0 training entry found. Set TRAIN_ENTRY in experiments/pi0_organize_table/config.env after checking XPolicyLab pi0 docs."

