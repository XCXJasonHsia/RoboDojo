#!/usr/bin/env bash
# FiveFinger WSL runtime environment for LBot + Orbbec Gemini 2.
# Source this file in every shell that will use ROS2 or the camera.

source /opt/ros/jazzy/setup.bash

export FIVEFINGER_PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export FIVEFINGER_LBOT_WS="${FIVEFINGER_LBOT_WS:-$HOME/lbot_ws}"
export FIVEFINGER_ORBBEC_WS="${FIVEFINGER_ORBBEC_WS:-$HOME/orbbec_ws}"
export GEMINI2_SERIAL="${GEMINI2_SERIAL:-}"

if [[ -f "$FIVEFINGER_LBOT_WS/install/setup.bash" ]]; then
    source "$FIVEFINGER_LBOT_WS/install/setup.bash"
else
    echo "提示：未找到 LBot 工作空间，跳过：$FIVEFINGER_LBOT_WS" >&2
fi
if [[ -f "$FIVEFINGER_ORBBEC_WS/install/setup.bash" ]]; then
    source "$FIVEFINGER_ORBBEC_WS/install/setup.bash"
else
    echo "提示：未找到 Orbbec 工作空间，请设置 FIVEFINGER_ORBBEC_WS" >&2
fi

gemini2_list() {
    ros2 run orbbec_camera list_devices_node
}

gemini2_launch() {
    # The packaged Jazzy composable launch can leave the container alive
    # without loading OBCameraNodeDriver in this WSL USB/IP setup.  The
    # ordinary node path is the one verified with Gemini 2 on this machine.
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
}

gemini2_bridge() {
    python3 "$FIVEFINGER_PROJECT_DIR/gemini2_ros2_bridge.py" --port 8765
}
