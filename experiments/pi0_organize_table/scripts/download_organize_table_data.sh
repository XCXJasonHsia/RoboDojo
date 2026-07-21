#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../config.env"

CACHE_DIR="${ROBODOJO_EXP_ROOT}/hf_cache/RoboDojo_organize_table_repo"
TARGET_DIR="${ORGANIZE_TABLE_DATA_DIR}"

info() { echo "[INFO] $*"; }
fail() { echo "[FAIL] $*"; exit 1; }

command -v git >/dev/null 2>&1 || fail "git is required"
git lfs version >/dev/null 2>&1 || fail "git-lfs is required"

mkdir -p "$(dirname "${CACHE_DIR}")" "$(dirname "${TARGET_DIR}")"

if [[ -f "${TARGET_DIR}/.download_complete" ]]; then
  info "Data already marked complete: ${TARGET_DIR}"
  exit 0
fi

if [[ ! -d "${CACHE_DIR}/.git" ]]; then
  info "Cloning sparse Hugging Face dataset repo: ${HF_REPO_URL}"
  GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --sparse --branch "${HF_REVISION}" "${HF_REPO_URL}" "${CACHE_DIR}"
else
  info "Using existing sparse repo cache: ${CACHE_DIR}"
fi

info "Sparse checkout: ${HF_REMOTE_DATA_DIR}"
GIT_LFS_SKIP_SMUDGE=1 git -C "${CACHE_DIR}" sparse-checkout set "${HF_REMOTE_DATA_DIR}"
GIT_LFS_SKIP_SMUDGE=1 git -C "${CACHE_DIR}" checkout --quiet "${HF_REVISION}"

if ! git -C "${CACHE_DIR}" cat-file -e "HEAD:${HF_REMOTE_DATA_DIR}" 2>/dev/null; then
  fail "Remote folder does not exist: ${HF_REMOTE_DATA_DIR}"
fi

info "Pulling LFS objects only for ${HF_REMOTE_DATA_DIR}"
git -C "${CACHE_DIR}" lfs install --local >/dev/null
git -C "${CACHE_DIR}" lfs pull --include="${HF_REMOTE_DATA_DIR}/**" --exclude=""

REMOTE_LOCAL_DIR="${CACHE_DIR}/${HF_REMOTE_DATA_DIR}"
[[ -d "${REMOTE_LOCAL_DIR}" ]] || fail "Expected downloaded directory not found: ${REMOTE_LOCAL_DIR}"

if [[ -e "${TARGET_DIR}" || -L "${TARGET_DIR}" ]]; then
  fail "Target already exists but is not marked complete: ${TARGET_DIR}"
fi

ln -s "${REMOTE_LOCAL_DIR}" "${TARGET_DIR}"

cat > "${TARGET_DIR}/.download_complete" <<EOF
repo_id=${HF_REPO_ID}
revision=${HF_REVISION}
remote_dir=${HF_REMOTE_DATA_DIR}
target_dir=${TARGET_DIR}
EOF

info "Ready: ${TARGET_DIR}"

