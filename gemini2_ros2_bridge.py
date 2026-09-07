#!/usr/bin/env python3
"""Expose ROS2 Gemini 2 RGB-D frames to the Windows web app.

Run this inside WSL after sourcing ROS2 and the Orbbec workspace.  The bridge
uses only rclpy, numpy, OpenCV and Python's standard library, all of which are
already available in the configured WSL environment.
"""

from __future__ import annotations

import json
import struct
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image


class FrameStore:
    def __init__(self) -> None:
        self.condition = threading.Condition()
        self.color: Optional[np.ndarray] = None
        self.depth_mm: Optional[np.ndarray] = None
        self.frame_id = 0
        self.color_stamp = 0.0
        self.depth_stamp = 0.0
        self.color_encoding = ""
        self.depth_encoding = ""
        self.intrinsics: Optional[dict[str, float]] = None

    def set_intrinsics(self, message: CameraInfo) -> None:
        if len(message.k) >= 9 and message.k[0] > 0 and message.k[4] > 0:
            with self.condition:
                self.intrinsics = {
                    "fx": float(message.k[0]),
                    "fy": float(message.k[4]),
                    "cx": float(message.k[2]),
                    "cy": float(message.k[5]),
                    "width": float(message.width),
                    "height": float(message.height),
                }
                self.condition.notify_all()

    def get_intrinsics(self, timeout: float = 2.0) -> Optional[dict[str, float]]:
        deadline = time.monotonic() + timeout
        with self.condition:
            while self.intrinsics is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self.condition.wait(remaining)
            return dict(self.intrinsics)

    def set_color(self, image: np.ndarray, encoding: str) -> None:
        with self.condition:
            self.color = image
            self.color_encoding = encoding
            self.color_stamp = time.time()
            self.frame_id += 1
            self.condition.notify_all()

    def set_depth(self, image: np.ndarray, encoding: str) -> None:
        with self.condition:
            self.depth_mm = image
            self.depth_encoding = encoding
            self.depth_stamp = time.time()
            self.condition.notify_all()

    def snapshot(self, timeout: float = 2.0) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
        deadline = time.monotonic() + timeout
        with self.condition:
            while self.color is None or self.depth_mm is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("等待 ROS2 RGB/Depth 帧超时")
                self.condition.wait(remaining)
            color = self.color.copy()
            depth = self.depth_mm.copy()
            meta = {
                "frame_id": self.frame_id,
                "color_encoding": self.color_encoding,
                "depth_encoding": self.depth_encoding,
                "color_age_ms": round((time.time() - self.color_stamp) * 1000, 1),
                "depth_age_ms": round((time.time() - self.depth_stamp) * 1000, 1),
            }
            return color, depth, meta


def image_message_to_array(message: Image) -> np.ndarray:
    encoding = message.encoding.lower()
    raw = np.frombuffer(message.data, dtype=np.uint8)
    if message.step <= 0 or message.height <= 0 or message.width <= 0:
        raise ValueError("ROS2 Image 尺寸或 step 无效")
    rows = raw[: message.height * message.step].reshape(message.height, message.step)

    if encoding in {"bgr8", "rgb8"}:
        channels = 3
        data = rows[:, : message.width * channels].reshape(message.height, message.width, channels)
        return cv2.cvtColor(data, cv2.COLOR_RGB2BGR) if encoding == "rgb8" else data.copy()
    if encoding in {"mono8", "8uc1"}:
        return rows[:, : message.width].reshape(message.height, message.width).copy()
    if encoding in {"16uc1", "mono16", "y16"}:
        row_bytes = message.width * 2
        data = rows[:, :row_bytes].copy().view("<u2").reshape(message.height, message.width)
        return data.astype(np.float32)
    if encoding in {"32fc1", "32fc"}:
        row_bytes = message.width * 4
        data = rows[:, :row_bytes].copy().view("<f4").reshape(message.height, message.width)
        return data.astype(np.float32) * 1000.0
    raise ValueError(f"不支持的 ROS2 图像编码：{message.encoding}")


class GeminiBridgeNode(Node):
    def __init__(self, store: FrameStore, color_topic: str, depth_topic: str, color_info_topic: str) -> None:
        super().__init__("fivefinger_gemini2_bridge")
        self.store = store
        # The Orbbec ROS2 wrapper publishes these topics as RELIABLE.  A
        # BEST_EFFORT subscription is QoS-incompatible and silently receives
        # nothing, so use a small reliable queue for all three streams.
        stream_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.create_subscription(Image, color_topic, self.on_color, stream_qos)
        self.create_subscription(Image, depth_topic, self.on_depth, stream_qos)
        self.create_subscription(CameraInfo, color_info_topic, self.on_color_info, stream_qos)
        self.get_logger().info(f"订阅 RGB: {color_topic}")
        self.get_logger().info(f"订阅 Depth: {depth_topic}")
        self.get_logger().info(f"订阅 RGB CameraInfo: {color_info_topic}")

    def on_color_info(self, message: CameraInfo) -> None:
        self.store.set_intrinsics(message)

    def on_color(self, message: Image) -> None:
        try:
            image = image_message_to_array(message)
            if image.ndim == 2:
                image = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_GRAY2BGR)
            self.store.set_color(image, message.encoding)
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warning(f"RGB 转换失败：{exc}")

    def on_depth(self, message: Image) -> None:
        try:
            depth = image_message_to_array(message)
            if depth.ndim != 2:
                raise ValueError("深度图不是单通道")
            # Orbbec Y16/16UC1 is in millimetres for this ROS2 wrapper.  Keep
            # the unit explicit in the bridge contract consumed by the app.
            self.store.set_depth(depth, message.encoding)
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warning(f"Depth 转换失败：{exc}")


class BridgeHandler(BaseHTTPRequestHandler):
    store: FrameStore

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self.send_json({"ok": True, "service": "gemini2_ros2_bridge", "intrinsics": self.store.intrinsics is not None})
            return
        if self.path == "/calibration":
            intrinsics = self.store.get_intrinsics()
            if intrinsics is None:
                self.send_json({"error": "尚未收到 Gemini 2 RGB CameraInfo"}, status=503)
            else:
                self.send_json(intrinsics)
            return
        if self.path != "/frame":
            self.send_error(404, "not found")
            return
        try:
            color, depth, meta = self.store.snapshot()
            if depth.shape != color.shape[:2]:
                depth = cv2.resize(depth, (color.shape[1], color.shape[0]), interpolation=cv2.INTER_NEAREST)
            ok, encoded = cv2.imencode(".jpg", color, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if not ok:
                raise RuntimeError("RGB JPEG 编码失败")
            depth_blob = zlib.compress(np.asarray(depth, dtype="<f4").tobytes(), level=1)
            header = struct.pack("<4s6I", b"G2F1", len(encoded), len(depth_blob), color.shape[1], color.shape[0], depth.shape[1], depth.shape[0])
            payload = header + encoded.tobytes() + depth_blob
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("X-Gemini2-Frame", json.dumps(meta, ensure_ascii=False))
            self.end_headers()
            self.wfile.write(payload)
        except Exception as exc:  # noqa: BLE001
            # BaseHTTPRequestHandler.send_error() may encode the message as
            # latin-1 on some Python versions.  Return a UTF-8 JSON error so
            # the Windows client receives a useful diagnostic instead.
            payload = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
            self.send_response(503)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    def send_json(self, value: dict[str, object], status: int = 200) -> None:
        payload = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Gemini 2 ROS2 RGB-D HTTP bridge")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--color-topic", default="/camera/color/image_raw")
    parser.add_argument("--depth-topic", default="/camera/depth/image_raw")
    parser.add_argument("--color-info-topic", default="/camera/color/camera_info")
    args = parser.parse_args()

    rclpy.init()
    store = FrameStore()
    node = GeminiBridgeNode(store, args.color_topic, args.depth_topic, args.color_info_topic)
    server = ThreadingHTTPServer((args.host, args.port), BridgeHandler)
    BridgeHandler.store = store
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()
    print(f"Gemini 2 RGB-D bridge: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        node.destroy_node()
        if rclpy.ok():
            try:
                rclpy.shutdown()
            except Exception:  # noqa: BLE001
                # The ROS executor thread can observe shutdown first.  The
                # bridge is already stopping in that case, so cleanup is
                # complete even if the context reports a second shutdown.
                pass


if __name__ == "__main__":
    main()
