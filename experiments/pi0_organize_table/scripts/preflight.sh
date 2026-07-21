#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../config.env"

ok() { echo "[OK] $*"; }
warn() { echo "[WARN] $*"; }
fail() { echo "[FAIL] $*"; exit 1; }

cd "${ROBODOJO_ROOT}"

echo "[INFO] repo=${ROBODOJO_ROOT}"
echo "[INFO] exp=${ROBODOJO_EXP_ROOT}"
echo "[INFO] data=${ORGANIZE_TABLE_DATA_DIR}"
echo "[INFO] policy_dir=${POLICY_DIR}"

[[ -f "task/RoboDojo/config/${TASK_NAME}.yml" ]] || fail "Missing RoboDojo task config: task/RoboDojo/config/${TASK_NAME}.yml"
ok "RoboDojo task config exists"

[[ -f "env_cfg/${ENV_CFG}.yml" ]] || fail "Missing env config: env_cfg/${ENV_CFG}.yml"
ok "RoboDojo env config exists"

if [[ -d ".git" ]]; then
  ok "Git repository detected"
else
  warn "No .git directory detected"
fi

if [[ -d "XPolicyLab/.git" || -f "XPolicyLab/README.md" || -d "XPolicyLab/policy" ]]; then
  ok "XPolicyLab appears to be present"
else
  warn "XPolicyLab is empty or not initialized. Run: git submodule update --init --recursive XPolicyLab"
fi

if [[ -d "${POLICY_DIR}" ]]; then
  ok "pi0 policy directory exists: ${POLICY_DIR}"
else
  warn "pi0 policy directory not found: ${POLICY_DIR}"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  warn "nvidia-smi not found. This is expected on your local CPU-only VM, but not on AutoDL GPU runtime."
fi

for cmd in git git-lfs python; do
  if command -v "${cmd}" >/dev/null 2>&1; then
    ok "${cmd} is available"
  else
    warn "${cmd} is not available"
  fi
done

mkdir -p "${DATA_ROOT}" "${OUTPUT_ROOT}" "${LOG_ROOT}"
ok "Experiment directories are ready"

