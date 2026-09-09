#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${project_root}/.venv/bin/python" "${project_root}/main.py" "${1:-configs/default.yaml}"
