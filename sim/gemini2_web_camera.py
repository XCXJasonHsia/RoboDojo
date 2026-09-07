#!/usr/bin/env python3
"""
Gemini2 ROS2 相机网页查看器

资料中记录的默认图像话题：
  /camera/color/image_raw
  /camera/depth/image_raw
  /camera/depth/image_rect_raw

脚本会自动发现 ROS2 中类型为 sensor_msgs/msg/Image 的图像话题，因此同一
网络/ROS_DOMAIN_ID 下有多个相机时也可以一起显示。网页端口默认是 8080，
拍照结果默认保存到本文件旁边的 captures/ 文件夹。

运行前请在机器人 Linux/ROS2 环境中：
  source /opt/ros/jazzy/setup.bash
  source ~/orbbec_ws/install/setup.bash
  python3 gemini2_web_camera.py

依赖：rclpy、sensor_msgs、numpy、opencv-python、Flask

相机参数：
header:
  stamp:
    sec: 1788598334
    nanosec: 199689000
  frame_id: camera_color_optical_frame
height: 720
width: 1280
encoding: rgb8
is_bigendian: 0
step: 3840
data: '<sequence type: uint8, length: 2764800>'
"""

from __future__ import annotations

import argparse
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Optional

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template_string

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image


LOG = logging.getLogger("gemini2_web_camera")


@dataclass
class CameraFrame:
    """保存某个 ROS2 图像话题最近一帧的原图和网页预览图。"""

    topic: str
    key: str
    lock: threading.Lock = field(default_factory=threading.Lock)
    bgr: Optional[np.ndarray] = None
    web_jpeg: Optional[bytes] = None
    raw_encoding: str = ""
    width: int = 0
    height: int = 0
    frame_no: int = 0
    received_at: float = 0.0

    def update(self, bgr: np.ndarray, web_image: np.ndarray, encoding: str, width: int, height: int) -> None:
        ok, encoded = cv2.imencode(".jpg", web_image, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            LOG.warning("JPEG 编码失败: %s", self.topic)
            return
        with self.lock:
            self.bgr = bgr.copy()
            self.web_jpeg = encoded.tobytes()
            self.raw_encoding = encoding
            self.width = width
            self.height = height
            self.frame_no += 1
            self.received_at = time.time()

    def snapshot(self) -> tuple[Optional[np.ndarray], Optional[bytes], dict]:
        with self.lock:
            metadata = {
                "topic": self.topic,
                "encoding": self.raw_encoding,
                "width": self.width,
                "height": self.height,
                "frame_no": self.frame_no,
                "age_s": None if not self.received_at else round(time.time() - self.received_at, 2),
            }
            return (
                None if self.bgr is None else self.bgr.copy(),
                self.web_jpeg,
                metadata,
            )


def topic_key(topic: str) -> str:
    """把 ROS2 话题转成稳定且适合放进 URL 的 key。"""

    key = re.sub(r"[^a-zA-Z0-9_-]+", "_", topic.strip("/"))
    return key.strip("_") or "camera"


def is_depth_topic(topic: str) -> bool:
    lowered = topic.lower()
    return "depth" in lowered or "disparity" in lowered


def ros_image_to_numpy(message: Image) -> np.ndarray:
    """将常见 ROS2 Image 编码转换为 numpy 数组，不依赖 cv_bridge。"""

    encoding = message.encoding.lower()
    dtype_and_channels = {
        "bgr8": (np.uint8, 3),
        "8uc3": (np.uint8, 3),
        "rgb8": (np.uint8, 3),
        "bgra8": (np.uint8, 4),
        "rgba8": (np.uint8, 4),
        "mono8": (np.uint8, 1),
        "8uc1": (np.uint8, 1),
        "16uc1": (np.uint16, 1),
        "mono16": (np.uint16, 1),
        "32fc1": (np.float32, 1),
    }
    if encoding not in dtype_and_channels:
        raise ValueError(f"暂不支持的图像编码 {message.encoding!r}")

    dtype, channels = dtype_and_channels[encoding]
    itemsize = np.dtype(dtype).itemsize
    expected_row_bytes = message.width * channels * itemsize
    if message.step < expected_row_bytes:
        raise ValueError(f"step={message.step} 小于一行所需字节数 {expected_row_bytes}")

    data = np.frombuffer(message.data, dtype=dtype)
    row_items = message.step // itemsize
    required_items = row_items * message.height
    if data.size < required_items:
        raise ValueError(f"图像数据不完整: {data.size} < {required_items}")
    array = data[:required_items].reshape(message.height, row_items)
    array = array[:, : message.width * channels]
    if channels > 1:
        array = array.reshape(message.height, message.width, channels)
    else:
        array = array.reshape(message.height, message.width)
    return array


def to_bgr_and_preview(message: Image, array: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """返回适合保存的 BGR 图和适合网页显示的 BGR 图。"""

    encoding = message.encoding.lower()
    if encoding == "bgr8" or encoding == "8uc3":
        bgr = array
    elif encoding == "rgb8":
        bgr = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
    elif encoding == "bgra8":
        bgr = cv2.cvtColor(array, cv2.COLOR_BGRA2BGR)
    elif encoding == "rgba8":
        bgr = cv2.cvtColor(array, cv2.COLOR_RGBA2BGR)
    elif array.ndim == 2:
        if encoding in {"16uc1", "mono16"}:
            save_image = array
            valid = array[np.isfinite(array) & (array > 0)]
            max_value = float(np.percentile(valid, 98)) if valid.size else 1.0
            max_value = max(max_value, 1.0)
            preview_gray = np.clip(array.astype(np.float32) * 255.0 / max_value, 0, 255).astype(np.uint8)
        elif encoding == "32fc1":
            save_image = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            valid = save_image[np.isfinite(save_image) & (save_image > 0)]
            max_value = float(np.percentile(valid, 98)) if valid.size else 1.0
            max_value = max(max_value, 1e-6)
            preview_gray = np.clip(save_image * 255.0 / max_value, 0, 255).astype(np.uint8)
        else:
            save_image = array
            preview_gray = cv2.normalize(array, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        bgr = cv2.cvtColor(save_image if save_image.dtype == np.uint8 else preview_gray, cv2.COLOR_GRAY2BGR)
        preview = (
            cv2.applyColorMap(preview_gray, cv2.COLORMAP_JET)
            if encoding in {"16uc1", "mono16", "32fc1"}
            else cv2.cvtColor(preview_gray, cv2.COLOR_GRAY2BGR)
        )
        return bgr, preview
    else:
        raise ValueError(f"无法转换编码 {message.encoding!r}")

    return bgr, bgr


class CameraRosNode(Node):
    """自动发现并订阅所有 sensor_msgs/msg/Image 话题。"""

    def __init__(self, store: Dict[str, CameraFrame], store_lock: threading.Lock, discovery_period: float = 2.0) -> None:
        super().__init__("gemini2_web_camera")
        self.store = store
        self.store_lock = store_lock
        self._subscriptions: Dict[str, object] = {}
        self.create_timer(discovery_period, self.discover_topics)
        self.discover_topics()

    def discover_topics(self) -> None:
        image_topics = {
            name
            for name, types in self.get_topic_names_and_types()
            if "sensor_msgs/msg/Image" in types and name not in {"/rosout"}
        }
        for topic in sorted(image_topics):
            if topic in self._subscriptions:
                continue
            key = topic_key(topic)
            with self.store_lock:
                existing_keys = {frame.key for frame in self.store.values()}
                if key in existing_keys:
                    key = f"{key}_{len(existing_keys) + 1}"
                self.store[topic] = CameraFrame(topic=topic, key=key)
            self._subscriptions[topic] = self.create_subscription(
                Image,
                topic,
                lambda message, topic=topic: self.on_image(topic, message),
                10,
            )
            LOG.info("已订阅图像话题: %s", topic)

    def on_image(self, topic: str, message: Image) -> None:
        try:
            array = ros_image_to_numpy(message)
            bgr, preview = to_bgr_and_preview(message, array)
            with self.store_lock:
                frame = self.store.get(topic)
            if frame is not None:
                frame.update(bgr, preview, message.encoding, message.width, message.height)
        except Exception as exc:  # noqa: BLE001 - 单个话题异常不应拖垮其他相机
            LOG.warning("处理 %s 失败: %s", topic, exc)


PAGE = """
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>机械臂摄像头实时画面</title>
  <style>
    body { margin: 0; background: #f4f6f8; color: #18212b; font-family: system-ui, sans-serif; }
    header { padding: 18px 24px; background: #172b4d; color: white; }
    h1 { margin: 0 0 6px; font-size: 23px; }
    .hint { opacity: .85; font-size: 14px; }
    main { padding: 20px 24px; }
    #status { margin-bottom: 15px; color: #465362; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 18px; }
    .card { background: white; border-radius: 10px; padding: 14px; box-shadow: 0 2px 9px #0001; }
    .card h2 { margin: 0 0 8px; font-size: 17px; }
    .topic { color: #657486; font: 12px monospace; overflow-wrap: anywhere; }
    img { width: 100%; min-height: 180px; object-fit: contain; background: #101418; border-radius: 6px; margin: 10px 0; }
    button { border: 0; border-radius: 6px; padding: 9px 15px; color: white; background: #1769aa; cursor: pointer; }
    button:hover { background: #0d4f83; }
    .empty { padding: 30px; background: white; border-radius: 10px; }
  </style>
</head>
<body>
  <header>
    <h1>机械臂摄像头实时画面</h1>
    <div class="hint">ROS2 Image 话题自动发现 · 端口 {{ port }} · 照片保存目录：{{ save_dir }}</div>
  </header>
  <main>
    <div id="status">正在加载图像话题……</div>
    <div id="grid" class="grid"></div>
  </main>
  <script>
    const grid = document.getElementById('grid');
    const status = document.getElementById('status');
    let known = new Set();
    async function refresh() {
      const response = await fetch('/api/cameras');
      const cameras = await response.json();
      status.textContent = cameras.length ? `已发现 ${cameras.length} 个图像话题` : '暂未发现图像话题，请确认相机驱动已经启动';
      for (const camera of cameras) {
        if (known.has(camera.key)) continue;
        known.add(camera.key);
        const card = document.createElement('section');
        card.className = 'card';
        card.id = `card-${camera.key}`;
        card.innerHTML = `<h2>${camera.label}</h2><div class="topic">${camera.topic}</div><img src="/stream/${camera.key}" alt="${camera.topic}"><button data-key="${camera.key}">拍照保存</button><span class="result" style="margin-left:10px;color:#465362"></span>`;
        card.querySelector('button').addEventListener('click', async () => {
          const result = card.querySelector('.result');
          result.textContent = '保存中……';
          const res = await fetch(`/api/capture/${camera.key}`, {method: 'POST'});
          const body = await res.json();
          result.textContent = body.ok ? `已保存：${body.file}` : `失败：${body.error}`;
        });
        grid.appendChild(card);
      }
    }
    refresh();
    setInterval(refresh, 2000);
  </script>
</body>
</html>
"""


def make_app(store: Dict[str, CameraFrame], store_lock: threading.Lock, save_dir: Path, port: int) -> Flask:
    app = Flask(__name__)

    def frames() -> Iterable[CameraFrame]:
        with store_lock:
            return list(store.values())

    def find_frame(key: str) -> Optional[CameraFrame]:
        return next((frame for frame in frames() if frame.key == key), None)

    @app.get("/")
    def index() -> str:
        return render_template_string(PAGE, port=port, save_dir=str(save_dir))

    @app.get("/api/cameras")
    def cameras():
        result = []
        for frame in frames():
            _, _, metadata = frame.snapshot()
            result.append({
                "key": frame.key,
                "topic": frame.topic,
                "label": frame.topic.strip("/") or frame.topic,
                "ready": metadata["frame_no"] > 0,
                "metadata": metadata,
            })
        return jsonify(result)

    @app.get("/stream/<key>")
    def stream(key: str):
        frame = find_frame(key)
        if frame is None:
            return jsonify({"error": "未知图像话题"}), 404

        def generate():
            last_frame_no = -1
            while True:
                _, jpeg, metadata = frame.snapshot()
                if jpeg is not None and metadata["frame_no"] != last_frame_no:
                    last_frame_no = metadata["frame_no"]
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                time.sleep(0.03)

        return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.post("/api/capture/<key>")
    def capture(key: str):
        frame = find_frame(key)
        if frame is None:
            return jsonify({"ok": False, "error": "未知图像话题"}), 404
        original, _, metadata = frame.snapshot()
        if original is None:
            return jsonify({"ok": False, "error": "该话题还没有收到图像"}), 409

        save_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        safe_key = re.sub(r"[^a-zA-Z0-9_-]+", "_", key)
        extension = ".png" if is_depth_topic(frame.topic) and original.dtype != np.uint8 else ".jpg"
        path = save_dir / f"{stamp}_{safe_key}{extension}"
        if not cv2.imwrite(str(path), original):
            return jsonify({"ok": False, "error": "OpenCV 写入文件失败"}), 500
        LOG.info("已保存照片: %s", path)
        return jsonify({"ok": True, "file": str(path), "metadata": metadata})

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="通过 ROS2 读取全部 Image 话题并提供网页实时预览")
    parser.add_argument("--host", default="0.0.0.0", help="网页监听地址，默认 0.0.0.0，允许同网段设备访问")
    parser.add_argument("--port", type=int, default=8080, help="网页端口，默认 8080；不能使用 8000")
    parser.add_argument("--save-dir", type=Path, default=Path(__file__).resolve().parent / "captures", help="拍照保存文件夹")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 1 <= args.port <= 65535:
        raise SystemExit("端口必须在 1 到 65535 之间")
    if args.port == 8000:
        raise SystemExit("按要求不能使用 8000 端口，请改用例如 8080")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.save_dir = args.save_dir.resolve()
    args.save_dir.mkdir(parents=True, exist_ok=True)
    store: Dict[str, CameraFrame] = {}
    store_lock = threading.Lock()

    rclpy.init()
    node = CameraRosNode(store, store_lock)
    app = make_app(store, store_lock, args.save_dir, args.port)
    web_thread = threading.Thread(
        target=lambda: app.run(host=args.host, port=args.port, threaded=True, debug=False, use_reloader=False),
        name="camera-web-server",
        daemon=True,
    )
    web_thread.start()
    LOG.info("网页已启动: http://127.0.0.1:%d", args.port)
    LOG.info("局域网访问地址请使用机器人 IP，例如 http://<机器人IP>:%d", args.port)
    LOG.info("照片保存目录: %s", args.save_dir)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        LOG.info("收到 Ctrl+C，正在退出")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
