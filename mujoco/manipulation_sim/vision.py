"""Policy-side RGB-D object recognition and base-frame localization."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from .config import CameraConfig
from .protocol import DetectedObject, Observation


class ObjectDetector(Protocol):
    """A detector returns class, confidence and an xyxy pixel box per object."""

    def detect(self, color_bgr: np.ndarray) -> list[dict[str, Any]]: ...


class YoloObjectDetector:
    """Adapter around the existing Ultralytics YOLO recognition algorithm."""

    def __init__(self, model: str | Path, confidence: float = 0.25, image_size: int = 640):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("vision requires ultralytics; install the root requirements") from exc
        self.model = YOLO(str(model))
        self.confidence = confidence
        self.image_size = image_size

    def detect(self, color_bgr: np.ndarray) -> list[dict[str, Any]]:
        result = self.model.predict(
            source=color_bgr, verbose=False, conf=self.confidence,
            imgsz=self.image_size, device=None,
        )[0]
        names = result.names
        detections = []
        if result.boxes is None:
            return detections
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            detections.append({
                "class_name": names.get(class_id, str(class_id)) if isinstance(names, dict) else str(class_id),
                "confidence": float(box.conf[0].item()),
                "box": tuple(float(value) for value in box.xyxy[0].cpu().numpy()),
            })
        return detections


def _rpy_matrix(rpy: tuple[float, ...]) -> np.ndarray:
    roll, pitch, yaw = rpy
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


class VisionPipeline:
    """Turn raw RGB-D observations into object centers in ``base_link``."""

    sensor_fields = frozenset({"camera.color", "camera.depth"})

    def __init__(self, detector: ObjectDetector, camera: CameraConfig):
        self.detector = detector
        self.camera = camera
        self._base_from_optical = _rpy_matrix(camera.optical_rpy)
        self._optical_origin = np.asarray(camera.optical_position, dtype=float)

    def localize(self, color_bgr: np.ndarray, depth_m: np.ndarray) -> tuple[DetectedObject, ...]:
        if depth_m.ndim != 2:
            raise ValueError("camera depth must be a 2-D metric-depth image")
        fx, fy = self.camera.matrix[0, 0], self.camera.matrix[1, 1]
        cx0, cy0 = self.camera.matrix[0, 2], self.camera.matrix[1, 2]
        objects = []
        for detection in self.detector.detect(color_bgr):
            x1, y1, x2, y2 = detection["box"]
            u, v = int(round((x1 + x2) / 2)), int(round((y1 + y2) / 2))
            if not (0 <= u < depth_m.shape[1] and 0 <= v < depth_m.shape[0]):
                continue
            patch = depth_m[max(0, v - 2):v + 3, max(0, u - 2):u + 3]
            valid = patch[np.isfinite(patch) & (patch > 0)]
            if valid.size == 0:
                continue
            depth = float(np.median(valid))
            if self.camera.apply_distortion:
                normalized = cv2.undistortPoints(
                    np.array([[[u, v]]], dtype=np.float64),
                    self.camera.matrix,
                    self.camera.distortion,
                )[0, 0]
                ray_x, ray_y = map(float, normalized)
            else:
                ray_x, ray_y = (u - cx0) / fx, (v - cy0) / fy
            optical = np.array([ray_x * depth, ray_y * depth, depth])
            position = self._optical_origin + self._base_from_optical @ optical
            objects.append(DetectedObject(
                str(detection["class_name"]), float(detection["confidence"]),
                (u, v), position, depth,
            ))
        return tuple(objects)

    def process(self, observation: Observation) -> Observation:
        if observation.camera_color is None or observation.camera_depth is None:
            return replace(observation, objects=())
        return replace(
            observation,
            objects=self.localize(observation.camera_color, observation.camera_depth),
        )
