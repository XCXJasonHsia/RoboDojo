#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/setup_wsl.sh"

python3 "$SCRIPT_DIR/gemini2_ros2_bridge.py" --host 0.0.0.0 --port "$GEMINI2_BRIDGE_PORT"
