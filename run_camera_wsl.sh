#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/setup_wsl.sh"

ros2 run orbbec_camera orbbec_camera_node --ros-args \
    -r __ns:=/camera \
    -r __node:=camera \
    -p enable_color:=true \
    -p enable_depth:=true \
    -p enable_ir:=true \
    -p depth_registration:=true \
    -p enable_point_cloud:=false \
    -p publish_tf:=true \
    -p depth_format:=Y16 \
    -p ir_format:=Y8 \
    -p color_format:=MJPG \
    -p enable_frame_sync:=true \
    -p uvc_backend:=libuvc
