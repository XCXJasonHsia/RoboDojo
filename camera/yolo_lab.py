#!/usr/bin/env python3
"""
Gemini 2 + YOLOv11 实时测试与 Fine-tune 网页实验台。

运行方式：
  python gemini2_yolo_lab.py --source auto --port 8080

auto 会优先尝试 pyorbbecsdk；没有该 SDK 时按 VID/PID 枚举并锁定 Gemini 2 RGB UVC 设备，最后才回退到普通 OpenCV 摄像头。
网页默认只监听本机，使用 --host 0.0.0.0 才允许局域网访问。
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import logging
import os
import re
import struct
import threading
import time
import uuid
import urllib.error
import urllib.request
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template_string, request

try:
    from cv2_enumerate_cameras import enumerate_cameras  # type: ignore
except ImportError:
    enumerate_cameras = None


LOG = logging.getLogger("gemini2_yolo_lab")
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "yolo_lab_data"
MODEL_DIR = DATA_DIR / "models"
RUN_DIR = DATA_DIR / "runs"
GEMINI_VID = 0x2BC5
GEMINI_PID = 0x0670


def now_text() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return default


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def resolve_project_path(value: str) -> Path:
    """Resolve relative model/training paths from this project, not the cwd."""
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else ROOT / path


@dataclass
class FrameState:
    lock: threading.Lock = field(default_factory=threading.Lock)
    bgr: Optional[np.ndarray] = None
    depth_mm: Optional[np.ndarray] = None
    jpeg: Optional[bytes] = None
    depth_jpeg: Optional[bytes] = None
    depth_enhanced_jpeg: Optional[bytes] = None
    depth_min_mm: Optional[float] = None
    depth_max_mm: Optional[float] = None
    frame_no: int = 0
    timestamp: float = 0.0
    detections: list[dict[str, Any]] = field(default_factory=list)
    geometry: dict[str, Any] = field(default_factory=dict)
    fps: float = 0.0
    latency_ms: float = 0.0
    camera: str = "未连接"
    error: str = ""

    def update(self, bgr: np.ndarray, depth_mm: Optional[np.ndarray], jpeg: bytes,
               depth_jpeg: Optional[bytes], depth_enhanced_jpeg: Optional[bytes],
               detections: list[dict[str, Any]], geometry: dict[str, Any],
               latency_ms: float, camera: str) -> None:
        with self.lock:
            current = time.time()
            delta = current - self.timestamp if self.timestamp else 0
            instant_fps = 1.0 / delta if delta > 0 else 0.0
            self.fps = instant_fps if not self.fps else self.fps * 0.85 + instant_fps * 0.15
            self.bgr = bgr.copy()
            self.depth_mm = None if depth_mm is None else depth_mm.copy()
            self.jpeg = jpeg
            self.depth_jpeg = depth_jpeg
            self.depth_enhanced_jpeg = depth_enhanced_jpeg
            if depth_mm is not None:
                valid_depth = depth_mm[np.isfinite(depth_mm) & (depth_mm > 0)]
                self.depth_min_mm = round(float(np.percentile(valid_depth, 2)), 1) if valid_depth.size else None
                self.depth_max_mm = round(float(np.percentile(valid_depth, 98)), 1) if valid_depth.size else None
            else:
                self.depth_min_mm = None
                self.depth_max_mm = None
            self.detections = detections
            self.geometry = geometry
            self.latency_ms = latency_ms
            self.camera = camera
            self.frame_no += 1
            self.timestamp = current
            self.error = ""

    def snapshot(self) -> tuple[Optional[bytes], dict[str, Any]]:
        with self.lock:
            return self.jpeg, {
                "frame_no": self.frame_no,
                "age_s": round(time.time() - self.timestamp, 2) if self.timestamp else None,
                "fps": round(self.fps, 1),
                "latency_ms": round(self.latency_ms, 1),
                "camera": self.camera,
                "depth_available": self.depth_mm is not None,
                "depth_min_mm": self.depth_min_mm,
                "depth_max_mm": self.depth_max_mm,
                "detections": list(self.detections),
                "geometry": dict(self.geometry),
                "error": self.error,
            }


class CameraSource:
    name = "未连接"

    def read(self) -> tuple[np.ndarray, Optional[np.ndarray]]:
        raise NotImplementedError

    def close(self) -> None:
        pass


def depth_preview_bgr(depth_mm: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if depth_mm is None:
        return None
    valid = depth_mm[np.isfinite(depth_mm) & (depth_mm > 0)]
    if valid.size == 0:
        return None
    low, high = np.percentile(valid, [2, 98])
    if high <= low:
        high = low + 1.0
    normalized = np.clip((depth_mm - low) * 255.0 / (high - low), 0, 255).astype(np.uint8)
    preview = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
    preview[~np.isfinite(depth_mm) | (depth_mm <= 0)] = 0
    return preview


def depth_preview_jpeg(depth_mm: Optional[np.ndarray]) -> Optional[bytes]:
    preview = depth_preview_bgr(depth_mm)
    if preview is None:
        return None
    ok, encoded = cv2.imencode(".jpg", preview, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return encoded.tobytes() if ok else None


@dataclass
class TrayGeometryMemory:
    quad_px: Optional[np.ndarray] = None
    boundaries_u: Optional[np.ndarray] = None
    axis: str = ""
    updated_at: float = 0.0
    # Temporal state for the RGB-D tray geometry.  The displayed geometry is
    # deliberately kept separate from a newly detected candidate so one bad
    # depth frame cannot move the robot target immediately.
    pending_boundaries_u: Optional[np.ndarray] = None
    pending_count: int = 0
    transition_target_u: Optional[np.ndarray] = None
    pending_quad_px: Optional[np.ndarray] = None
    pending_quad_count: int = 0
    transition_target_quad_px: Optional[np.ndarray] = None
    stale_frames: int = 0
    stable_frames: int = 0
    last_reason: str = ""
    last_widths: Optional[np.ndarray] = None


def _ordered_quad(points: np.ndarray) -> np.ndarray:
    """Return four convex points in cyclic image order.

    A sum/difference ordering only works for axis-aligned rectangles and can
    swap the long and short edges for a portrait tray.  Cyclic ordering keeps
    the perspective quadrilateral valid for the homography.
    """
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if points.shape[0] != 4:
        raise ValueError("quad needs four points")
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    ordered = points[np.argsort(angles)]
    start = int(np.lexsort((ordered[:, 0], ordered[:, 1]))[0])
    return np.roll(ordered, -start, axis=0).astype(np.float32)


def _normalize_score(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.zeros_like(values, dtype=np.float32)
    low, high = np.percentile(finite, [35, 95])
    if high <= low + 1e-6:
        return np.zeros_like(values, dtype=np.float32)
    return np.clip((values - low) / (high - low), 0.0, 1.0)


def _ordered_polygon(points: np.ndarray) -> np.ndarray:
    """Put a convex polygon's vertices into cyclic image order."""
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    return points[np.argsort(angles)].astype(np.float32)


def _line_intersection(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> Optional[np.ndarray]:
    """Return the intersection of two infinite 2-D lines, if not parallel."""
    a, b, c, d = [np.asarray(p, dtype=np.float32) for p in (a, b, c, d)]
    first = b - a
    second = d - c
    cross = float(first[0] * second[1] - first[1] * second[0])
    if abs(cross) < 1e-6:
        return None
    delta = c - a
    t = float(delta[0] * second[1] - delta[1] * second[0]) / cross
    return a + t * first


def _polygon_angle_error(points: np.ndarray, target_angle: float = 120.0) -> float:
    points = _ordered_polygon(points)
    errors: list[float] = []
    for index in range(len(points)):
        previous = points[(index - 1) % len(points)] - points[index]
        following = points[(index + 1) % len(points)] - points[index]
        denominator = max(1e-6, float(np.linalg.norm(previous) * np.linalg.norm(following)))
        cosine = float(np.clip(np.dot(previous, following) / denominator, -1.0, 1.0))
        errors.append(abs(float(np.degrees(np.arccos(cosine))) - target_angle))
    return float(np.mean(errors)) if errors else 180.0


def _sample_depth(depth_mm: Optional[np.ndarray], center: tuple[float, float], radius: int) -> Optional[float]:
    if depth_mm is None or depth_mm.ndim != 2:
        return None
    cx, cy = int(round(center[0])), int(round(center[1]))
    if not (0 <= cx < depth_mm.shape[1] and 0 <= cy < depth_mm.shape[0]):
        return None
    radius = max(1, int(radius))
    patch = depth_mm[max(0, cy - radius):cy + radius + 1, max(0, cx - radius):cx + radius + 1]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    return round(float(np.median(valid)), 1) if valid.size else None


def _verify_hex_nut(
    bgr: np.ndarray,
    depth_mm: Optional[np.ndarray],
    detection: dict[str, Any],
    blue_mask: Optional[np.ndarray] = None,
    intrinsics: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Verify a YOLO nut ROI using a dark outer contour and an inner hole.

    YOLO remains the recall-oriented proposal stage.  This verifier is only
    used for the third RGB-D view: projective-invariant checks happen before
    the homography, while angle/circularity checks happen after warping the
    candidate to a regular hexagon template.
    """
    result: dict[str, Any] = {
        "shape": "not-verified",
        "shape_confidence": 0.0,
        "shape_verified": False,
        "polygon_px": [],
        "hole_center_px": [],
        "hole_depth_mm": None,
        "outer_diameter_mm": None,
        "reprojection_error_px": None,
        "hole_circularity": None,
        "reason": "未找到带内孔的暗轮廓",
    }
    try:
        x1, y1, x2, y2 = [int(value) for value in detection.get("box", [])]
    except (TypeError, ValueError):
        return result
    h, w = bgr.shape[:2]
    if x2 <= x1 or y2 <= y1:
        return result
    pad_x = max(3, int((x2 - x1) * 0.18))
    pad_y = max(3, int((y2 - y1) * 0.18))
    rx1, ry1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    rx2, ry2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
    crop = bgr[ry1:ry2, rx1:rx2]
    if crop.shape[0] < 18 or crop.shape[1] < 18:
        result["reason"] = "候选框分辨率过低"
        return result

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # The reference set contains dark nuts, while the live scene can also
    # contain a silver nut whose gray value is only moderately below the
    # tabletop.  Use Otsu as a local-contrast fallback but keep a cap so a
    # uniformly dark ROI does not turn into one giant foreground blob.
    otsu_threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    percentile_threshold = int(np.clip(np.percentile(gray, 42), 65, 125))
    threshold = int(np.clip(max(percentile_threshold, int(otsu_threshold)), 65, 180))
    dark = cv2.inRange(gray, 0, threshold)
    if blue_mask is not None and blue_mask.shape[:2] == bgr.shape[:2]:
        dark[blue_mask[ry1:ry2, rx1:rx2] > 0] = 0
    kernel = np.ones((3, 3), dtype=np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))
    expected_center = np.array([(x1 + x2) * 0.5 - rx1, (y1 + y2) * 0.5 - ry1], dtype=np.float32)
    roi_area = float(crop.shape[0] * crop.shape[1])
    def extract_candidates(mask: np.ndarray) -> list[tuple[float, np.ndarray, np.ndarray, np.ndarray]]:
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None or not contours:
            return []
        found: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []
        for index, contour in enumerate(contours):
            if hierarchy[0][index][3] != -1:
                continue
            outer_area = float(cv2.contourArea(contour))
            if outer_area < max(20.0, roi_area * 0.012):
                continue
            child_index = int(hierarchy[0][index][2])
            if child_index < 0:
                continue
            child = contours[child_index]
            hole_area = float(cv2.contourArea(child))
            if hole_area <= 0 or not (0.015 <= hole_area / outer_area <= 0.68):
                continue
            approx_choices: list[np.ndarray] = []
            perimeter = float(cv2.arcLength(contour, True))
            for epsilon_ratio in (0.015, 0.025, 0.035, 0.05):
                approx = cv2.approxPolyDP(contour, epsilon_ratio * perimeter, True).reshape(-1, 2).astype(np.float32)
                if 5 <= len(approx) <= 7 and cv2.isContourConvex(approx.reshape(-1, 1, 2).astype(np.float32)):
                    approx_choices.append(approx)
            if not approx_choices:
                continue
            approx = min(approx_choices, key=lambda points: abs(len(points) - 6))
            moments = cv2.moments(contour)
            if abs(float(moments["m00"])) > 1e-6:
                center = np.array([moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]], dtype=np.float32)
            else:
                center = approx.mean(axis=0)
            center_distance = float(np.linalg.norm(center - expected_center)) / max(1.0, min(crop.shape[:2]) * 0.65)
            area_score = min(1.0, outer_area / max(1.0, roi_area * 0.18))
            found.append((area_score - min(1.0, center_distance) * 0.55, contour, child, approx))
        return found

    candidates = extract_candidates(dark)
    if not candidates:
        # Silver nuts can be brighter than the blue tray.  This fallback is
        # still local to the YOLO ROI and still requires a real inner hole.
        bright_threshold = int(np.clip(max(120, int(otsu_threshold)), 120, 220))
        bright = cv2.inRange(gray, bright_threshold, 255)
        if blue_mask is not None and blue_mask.shape[:2] == bgr.shape[:2]:
            bright[blue_mask[ry1:ry2, rx1:rx2] > 0] = 0
        bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, kernel)
        bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))
        candidates = extract_candidates(bright)
    if not candidates:
        return result
    _, outer, hole, approx = max(candidates, key=lambda item: item[0])

    ordered = _ordered_polygon(approx)
    vertex_count = len(ordered)
    center = ordered.mean(axis=0)
    radius = max(1.0, float(np.mean(np.linalg.norm(ordered - center, axis=1))))
    diagonal_intersections: list[np.ndarray] = []
    if vertex_count == 6:
        for first in range(3):
            point = _line_intersection(ordered[first], ordered[first + 3], ordered[(first + 1) % 6], ordered[(first + 4) % 6])
            if point is not None and np.all(np.isfinite(point)):
                diagonal_intersections.append(point)
    if diagonal_intersections:
        intersection_center = np.mean(diagonal_intersections, axis=0)
        diagonal_error = float(np.mean(np.linalg.norm(np.asarray(diagonal_intersections) - intersection_center, axis=1))) / radius
        diagonal_score = float(np.clip(1.0 - diagonal_error / 0.22, 0.0, 1.0))
    else:
        diagonal_error = 1.0
        diagonal_score = 0.35 if vertex_count in (5, 7) else 0.0

    hole_points = hole.reshape(-1, 2).astype(np.float32)
    hole_area = max(1.0, float(cv2.contourArea(hole)))
    outer_area = max(1.0, float(cv2.contourArea(outer)))
    hole_ratio = hole_area / outer_area
    hole_axis_ratio = 2.0
    hole_center = hole_points.mean(axis=0)
    if len(hole_points) >= 5:
        ellipse = cv2.fitEllipse(hole.reshape(-1, 1, 2).astype(np.float32))
        axes = sorted([float(ellipse[1][0]), float(ellipse[1][1])])
        hole_axis_ratio = axes[1] / max(1e-6, axes[0])
        hole_center = np.asarray(ellipse[0], dtype=np.float32)
    axis_score = float(np.clip((1.55 - hole_axis_ratio) / 0.55, 0.0, 1.0))
    ratio_score = float(np.clip(1.0 - abs(hole_ratio - 0.22) / 0.30, 0.0, 1.0))

    template_center = np.array([110.0, 110.0], dtype=np.float32)
    template_radius = 82.0
    angles = np.deg2rad(np.arange(0.0, 360.0, 60.0) - 30.0)
    template = np.column_stack((template_center[0] + template_radius * np.cos(angles), template_center[1] + template_radius * np.sin(angles))).astype(np.float32)
    best_homography: Optional[np.ndarray] = None
    best_template_source: Optional[np.ndarray] = None
    best_reprojection = float("inf")
    correspondence_sets: list[np.ndarray] = []
    if vertex_count == 6:
        correspondence_sets = [ordered]
    elif vertex_count == 7:
        # A rim highlight or a low-resolution corner can split one true
        # hexagon corner into two vertices.  Try dropping one vertex and let
        # the DLT residual decide which six-point interpretation is valid.
        correspondence_sets = [np.delete(ordered, drop, axis=0) for drop in range(7)]
    if correspondence_sets:
        for orientation in correspondence_sets + [points[::-1] for points in correspondence_sets]:
            for shift in range(6):
                mapped = np.roll(orientation, shift, axis=0).astype(np.float32)
                homography, _ = cv2.findHomography(template, mapped, 0)
                if homography is None:
                    continue
                projected = cv2.perspectiveTransform(template.reshape(1, -1, 2), homography).reshape(-1, 2)
                error = float(np.mean(np.linalg.norm(projected - mapped, axis=1)))
                if error < best_reprojection:
                    best_reprojection = error
                    best_homography = homography
                    best_template_source = mapped

    warped_circularity = 0.0
    warped_center_error = 1.0
    warped_angle_error = 180.0
    if best_homography is not None and np.isfinite(best_reprojection):
        image_to_template = np.linalg.inv(best_homography)
        outer_mask = np.zeros_like(dark)
        hole_mask = np.zeros_like(dark)
        cv2.drawContours(outer_mask, [outer], -1, 255, -1)
        cv2.drawContours(hole_mask, [hole], -1, 255, -1)
        warped_outer = cv2.warpPerspective(outer_mask, image_to_template, (220, 220), flags=cv2.INTER_NEAREST)
        warped_hole = cv2.warpPerspective(hole_mask, image_to_template, (220, 220), flags=cv2.INTER_NEAREST)
        warped_contours, _ = cv2.findContours(warped_hole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if warped_contours:
            warped_hole_contour = max(warped_contours, key=cv2.contourArea)
            warped_area = float(cv2.contourArea(warped_hole_contour))
            warped_perimeter = float(cv2.arcLength(warped_hole_contour, True))
            if warped_perimeter > 1e-6:
                warped_circularity = float(np.clip(4.0 * np.pi * warped_area / (warped_perimeter * warped_perimeter), 0.0, 1.0))
            moments = cv2.moments(warped_hole_contour)
            if abs(float(moments["m00"])) > 1e-6:
                warped_center = np.array([moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]], dtype=np.float32)
                warped_center_error = float(np.linalg.norm(warped_center - template_center)) / template_radius
        if best_template_source is not None:
            transformed_outer = cv2.perspectiveTransform(best_template_source.reshape(1, -1, 2), image_to_template).reshape(-1, 2)
            warped_angle_error = _polygon_angle_error(transformed_outer)

    reprojection_score = float(np.clip(1.0 - best_reprojection / max(4.0, radius * 0.18), 0.0, 1.0)) if np.isfinite(best_reprojection) else 0.0
    circularity_score = float(np.clip((warped_circularity - 0.62) / 0.30, 0.0, 1.0))
    center_score = float(np.clip(1.0 - warped_center_error / 0.34, 0.0, 1.0))
    angle_score = float(np.clip(1.0 - warped_angle_error / 38.0, 0.0, 1.0))
    vertex_score = 1.0 if vertex_count == 6 else 0.72
    score = float(np.clip(
        0.15 * vertex_score + 0.18 * diagonal_score + 0.13 * axis_score + 0.10 * ratio_score
        + 0.16 * reprojection_score + 0.14 * circularity_score + 0.08 * center_score + 0.06 * angle_score,
        0.0,
        1.0,
    ))
    strong_seven_vertex_evidence = bool(
        vertex_count == 7
        and np.isfinite(best_reprojection)
        and best_reprojection <= max(3.0, radius * 0.12)
        and warped_circularity >= 0.60
    )
    verified = bool(
        vertex_count in (5, 6, 7)
        and hole_axis_ratio <= 1.55
        and 0.015 <= hole_ratio <= 0.68
        and (
            (score >= 0.54 and (warped_circularity >= 0.58 or best_reprojection <= max(5.0, radius * 0.08)))
            or strong_seven_vertex_evidence
        )
    )

    global_polygon = ordered + np.array([rx1, ry1], dtype=np.float32)
    global_hole_center = hole_center + np.array([rx1, ry1], dtype=np.float32)
    hole_depth = _sample_depth(depth_mm, (float(global_hole_center[0]), float(global_hole_center[1])), max(2, int(min(x2 - x1, y2 - y1) * 0.08)))
    diameter_mm: Optional[float] = None
    if hole_depth is not None and intrinsics:
        try:
            fx, fy = float(intrinsics.get("fx", 0.0)), float(intrinsics.get("fy", 0.0))
            if fx > 0 and fy > 0:
                span_x = float(np.max(global_polygon[:, 0]) - np.min(global_polygon[:, 0]))
                span_y = float(np.max(global_polygon[:, 1]) - np.min(global_polygon[:, 1]))
                diameter_mm = round(float(np.mean([span_x * hole_depth / fx, span_y * hole_depth / fy])), 1)
        except (TypeError, ValueError):
            diameter_mm = None
    result.update({
        "shape": "hex-nut" if verified else "nut-candidate",
        "shape_confidence": round(score, 3),
        "shape_verified": verified,
        "polygon_px": np.rint(global_polygon).astype(int).tolist(),
        "hole_center_px": [round(float(global_hole_center[0]), 1), round(float(global_hole_center[1]), 1)],
        "hole_depth_mm": hole_depth,
        "outer_diameter_mm": diameter_mm,
        "reprojection_error_px": round(best_reprojection, 2) if np.isfinite(best_reprojection) else None,
        "hole_circularity": round(warped_circularity, 3),
        "reason": "六边形+内孔几何验证通过" if verified else "几何证据不足，保留 YOLO 候选",
    })
    return result


def depth_enhanced_view(
    bgr: np.ndarray,
    depth_mm: Optional[np.ndarray],
    detections: list[dict[str, Any]],
    grid_rows: int,
    grid_cols: int,
    intrinsics: Optional[dict[str, Any]] = None,
    memory: Optional[TrayGeometryMemory] = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Estimate the tray quadrilateral and two divider lines from RGB-D.

    YOLO supplies only a coarse search ROI.  The blue mask proposes the tray
    opening, while aligned depth is warped into a canonical plane and used to
    find the two divider discontinuities.  The result is projected back to the
    original image as three polygons, so the display and grid assignment do
    not depend on an axis-aligned YOLO rectangle.
    """
    view = bgr.copy()
    h, w = view.shape[:2]
    rows = max(1, int(grid_rows))
    cols = max(1, int(grid_cols))
    memory = memory or TrayGeometryMemory()
    now = time.time()
    geometry: dict[str, Any] = {
        "available": False,
        "method": "none",
        "axis": None,
        "confidence": 0.0,
        "quad_px": [],
        "cells_px": {},
        "divider_u": [],
        "hex_count": 0,
        "nut_verifications": [],
        "depth_valid_ratio": 0.0,
        "message": "等待 YOLO 提供螺母筐搜索区域",
    }

    depth_color = depth_preview_bgr(depth_mm)
    if depth_color is not None and depth_color.shape == view.shape:
        valid = np.isfinite(depth_mm) & (depth_mm > 0)
        blended = cv2.addWeighted(view, 0.58, depth_color, 0.42, 0)
        view[valid] = blended[valid]

    for detection in detections:
        detection["grid_id"] = None

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    blue_mask = cv2.inRange(hsv, np.array([85, 45, 25], dtype=np.uint8), np.array([140, 255, 255], dtype=np.uint8))
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, np.ones((9, 9), dtype=np.uint8))
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))

    # The third view has a second, geometry-based nut verifier.  It runs even
    # when tray geometry is temporarily unavailable, so a YOLO box can still
    # be visually diagnosed instead of silently disappearing from the view.
    nut_verifications: list[dict[str, Any]] = []
    for detection in detections:
        if detection.get("class_name") == "box":
            continue
        verification = _verify_hex_nut(bgr, depth_mm, detection, blue_mask, intrinsics)
        detection.update({
            "shape": verification["shape"],
            "shape_confidence": verification["shape_confidence"],
            "shape_verified": verification["shape_verified"],
            "hole_depth_mm": verification["hole_depth_mm"],
            "outer_diameter_mm": verification["outer_diameter_mm"],
        })
        nut_verifications.append({
            "class_name": detection.get("class_name", ""),
            "confidence": detection.get("confidence", 0.0),
            "shape": verification["shape"],
            "shape_confidence": verification["shape_confidence"],
            "shape_verified": verification["shape_verified"],
            "polygon_px": verification["polygon_px"],
            "hole_center_px": verification["hole_center_px"],
            "hole_depth_mm": verification["hole_depth_mm"],
            "outer_diameter_mm": verification["outer_diameter_mm"],
            "reprojection_error_px": verification["reprojection_error_px"],
            "hole_circularity": verification["hole_circularity"],
            "reason": verification["reason"],
        })

    def draw_nut_verifications(target: np.ndarray) -> None:
        for verification in nut_verifications:
            color = (50, 255, 80) if verification["shape_verified"] else (0, 165, 255)
            polygon = verification.get("polygon_px") or []
            if len(polygon) >= 5:
                points = np.asarray(polygon, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(target, [points], True, color, 3, cv2.LINE_AA)
            hole_center = verification.get("hole_center_px") or []
            if len(hole_center) == 2:
                hx, hy = int(round(hole_center[0])), int(round(hole_center[1]))
                cv2.drawMarker(target, (hx, hy), (255, 255, 255), cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
                label = "HEX" if verification["shape_verified"] else "NUT?"
                label += f" {float(verification['shape_confidence']):.2f}"
                cv2.putText(target, label, (hx + 8, hy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.56, color, 2, cv2.LINE_AA)

    draw_nut_verifications(view)

    def clip_rect(rect: list[int], expand: float = 0.12) -> list[int]:
        rx1, ry1, rx2, ry2 = [int(value) for value in rect]
        pad_x = int(max(4, (rx2 - rx1) * expand))
        pad_y = int(max(4, (ry2 - ry1) * expand))
        return [max(0, rx1 - pad_x), max(0, ry1 - pad_y), min(w, rx2 + pad_x), min(h, ry2 + pad_y)]

    def intersection_over_union(left: list[int], right: list[int]) -> float:
        ax1, ay1, ax2, ay2 = left
        bx1, by1, bx2, by2 = right
        ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
        area = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        a = max(1, ax2 - ax1) * max(1, ay2 - ay1)
        b = max(1, bx2 - bx1) * max(1, by2 - by1)
        return area / max(1, a + b - area)

    box_detections = [d for d in detections if d.get("class_name") == "box"]
    candidate_rects: list[tuple[float, list[int]]] = []
    for detection in box_detections:
        rect = clip_rect([int(value) for value in detection["box"]])
        crop = blue_mask[rect[1]:rect[3], rect[0]:rect[2]]
        blue_ratio = float(np.count_nonzero(crop) / max(1, crop.size))
        confidence = float(detection.get("confidence", 0.0))
        score = blue_ratio * 2.0 + confidence * 0.15
        candidate_rects.append((score, rect))

    using_memory = False
    if candidate_rects:
        candidate_rects.sort(key=lambda item: item[0], reverse=True)
        anchor_score, anchor = candidate_rects[0]
        ax1, ay1, ax2, ay2 = anchor
        acx, acy = (ax1 + ax2) / 2, (ay1 + ay2) / 2
        selected: list[list[int]] = []
        for score, rect in candidate_rects:
            rx1, ry1, rx2, ry2 = rect
            rcx, rcy = (rx1 + rx2) / 2, (ry1 + ry2) / 2
            near = np.hypot((rcx - acx) / max(1, ax2 - ax1), (rcy - acy) / max(1, ay2 - ay1)) < 1.25
            if intersection_over_union(rect, anchor) > 0.04 or (near and score >= max(0.01, anchor_score * 0.30)):
                selected.append(rect)
        x1 = min(rect[0] for rect in selected)
        y1 = min(rect[1] for rect in selected)
        x2 = max(rect[2] for rect in selected)
        y2 = max(rect[3] for rect in selected)
        roi_rect = [x1, y1, x2, y2]
    elif memory.quad_px is not None and now - memory.updated_at < 1.2:
        using_memory = True
        roi_rect = [
            max(0, int(np.min(memory.quad_px[:, 0]))),
            max(0, int(np.min(memory.quad_px[:, 1]))),
            min(w, int(np.max(memory.quad_px[:, 0])) + 1),
            min(h, int(np.max(memory.quad_px[:, 1])) + 1),
        ]
    else:
        cv2.putText(view, f"Depth geometry: waiting for box | grid={rows}x{cols}", (18, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2, cv2.LINE_AA)
        return view, geometry

    x1, y1, x2, y2 = roi_rect
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    roi_mask = blue_mask[y1:y2, x1:x2]
    quad: Optional[np.ndarray] = None
    contour_area_ratio = 0.0
    if roi_mask.size:
        contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            contour = max(contours, key=cv2.contourArea)
            area = float(cv2.contourArea(contour))
            contour_area_ratio = area / max(1, roi_mask.shape[0] * roi_mask.shape[1])
            if area > 0.025 * roi_mask.shape[0] * roi_mask.shape[1]:
                hull = cv2.convexHull(contour)
                approx = cv2.approxPolyDP(hull, 0.035 * cv2.arcLength(hull, True), True)
                if len(approx) == 4:
                    quad = approx.reshape(4, 2).astype(np.float32) + np.array([x1, y1], dtype=np.float32)
                else:
                    rect = cv2.minAreaRect(hull)
                    quad = cv2.boxPoints(rect).astype(np.float32) + np.array([x1, y1], dtype=np.float32)

    if quad is None and memory.quad_px is not None and now - memory.updated_at < 1.2:
        quad = memory.quad_px.copy()
        using_memory = True
    if quad is None:
        quad = np.array([[x1, y1], [x2 - 1, y1], [x2 - 1, y2 - 1], [x1, y2 - 1]], dtype=np.float32)
        quad_source = "yolo-rectangle"
    else:
        quad_source = "blue-contour"
    quad = _ordered_quad(np.clip(quad, [0, 0], [w - 1, h - 1]))
    # Map the tray's long physical direction to the canonical vertical axis.
    # This makes G1/G2/G3 independent of whether the tray appears portrait or
    # landscape in the camera image.
    if np.linalg.norm(quad[1] - quad[0]) > np.linalg.norm(quad[2] - quad[1]):
        quad = np.roll(quad, -1, axis=0)

    top_len = float(np.linalg.norm(quad[1] - quad[0]))
    side_len = float(np.linalg.norm(quad[3] - quad[0]))
    axis = "vertical" if side_len >= top_len else "horizontal"
    quad_jump_filtered = False
    if memory.quad_px is not None and memory.axis == axis and not using_memory:
        old_diag = max(1.0, float(np.linalg.norm(memory.quad_px[2] - memory.quad_px[0])))
        movement = float(np.mean(np.linalg.norm(quad - memory.quad_px, axis=1))) / old_diag
        if memory.transition_target_quad_px is not None:
            target_quad = memory.transition_target_quad_px
            quad = memory.quad_px * 0.78 + target_quad * 0.22
            if float(np.mean(np.linalg.norm(quad - target_quad, axis=1))) / old_diag < 0.012:
                quad = target_quad.copy()
                memory.transition_target_quad_px = None
        elif movement <= 0.12:
            quad = memory.quad_px * 0.78 + quad * 0.22
            memory.pending_quad_px = None
            memory.pending_quad_count = 0
        elif memory.pending_quad_px is not None and float(np.mean(np.linalg.norm(quad - memory.pending_quad_px, axis=1))) / old_diag <= 0.06:
            memory.pending_quad_px = memory.pending_quad_px * 0.5 + quad * 0.5
            memory.pending_quad_count += 1
            quad_jump_filtered = True
            if memory.pending_quad_count >= 3:
                memory.transition_target_quad_px = memory.pending_quad_px.copy()
                memory.pending_quad_px = None
                memory.pending_quad_count = 0
                quad = memory.quad_px * 0.90 + memory.transition_target_quad_px * 0.10
                quad_jump_filtered = False
        else:
            memory.pending_quad_px = quad.copy()
            memory.pending_quad_count = 1
            quad = memory.quad_px.copy()
            quad_jump_filtered = True

    if axis == "vertical":
        canonical_w, canonical_h = 360, 600
    else:
        canonical_w, canonical_h = 600, 360
    target = np.array([[0, 0], [canonical_w - 1, 0], [canonical_w - 1, canonical_h - 1], [0, canonical_h - 1]], dtype=np.float32)
    homography = cv2.getPerspectiveTransform(quad, target)
    inverse_homography = cv2.getPerspectiveTransform(target, quad)
    warped_depth = None
    warped_table_residual = None
    table_plane_found = False
    depth_valid_ratio = 0.0
    divider_method = "geometry-prior"
    divider_u = np.array([canonical_h / 3, canonical_h * 2 / 3] if axis == "vertical" else [canonical_w / 3, canonical_w * 2 / 3], dtype=np.float32)
    if depth_mm is not None and depth_mm.shape[:2] == (h, w):
        source_depth = np.asarray(depth_mm, dtype=np.float32).copy()
        source_depth[~np.isfinite(source_depth) | (source_depth <= 0)] = 0
        warped_depth = cv2.warpPerspective(source_depth, homography, (canonical_w, canonical_h), flags=cv2.INTER_NEAREST)
        valid_warped = warped_depth > 0
        depth_valid_ratio = float(np.count_nonzero(valid_warped) / max(1, valid_warped.size))

        # Fit the dominant table plane in 3-D.  This removes the depth slope
        # caused by the oblique camera view before searching for partitions.
        if intrinsics:
            try:
                fx = float(intrinsics.get("fx", 0.0))
                fy = float(intrinsics.get("fy", 0.0))
                cx = float(intrinsics.get("cx", 0.0))
                cy = float(intrinsics.get("cy", 0.0))
            except (TypeError, ValueError):
                fx = fy = cx = cy = 0.0
            if fx > 0 and fy > 0:
                sample_y, sample_x = np.mgrid[0:h:12, 0:w:12]
                sample_depth = source_depth[sample_y, sample_x]
                outside = (
                    (sample_x < max(0, x1 - 24))
                    | (sample_x >= min(w, x2 + 24))
                    | (sample_y < max(0, y1 - 24))
                    | (sample_y >= min(h, y2 + 24))
                )
                valid_samples = (sample_depth > 0) & outside
                sx = sample_x[valid_samples].astype(np.float32)
                sy = sample_y[valid_samples].astype(np.float32)
                sz = sample_depth[valid_samples].astype(np.float32)
                if sz.size > 120:
                    if sz.size > 1800:
                        keep = np.linspace(0, sz.size - 1, 1800).astype(np.int32)
                        sx, sy, sz = sx[keep], sy[keep], sz[keep]
                    points_3d = np.column_stack(((sx - cx) * sz / fx, (sy - cy) * sz / fy, sz))
                    rng = np.random.default_rng(19)
                    best_inliers: Optional[np.ndarray] = None
                    best_count = 0
                    for _ in range(45):
                        ids = rng.choice(points_3d.shape[0], 3, replace=False)
                        p0, p1, p2 = points_3d[ids]
                        normal = np.cross(p1 - p0, p2 - p0)
                        normal_size = float(np.linalg.norm(normal))
                        if normal_size < 1e-6:
                            continue
                        normal /= normal_size
                        offset = -float(np.dot(normal, p0))
                        residual = np.abs(points_3d @ normal + offset)
                        inliers = residual < 8.0
                        count = int(np.count_nonzero(inliers))
                        if count > best_count:
                            best_count = count
                            best_inliers = inliers
                    if best_inliers is not None and best_count > max(80, points_3d.shape[0] * 0.20):
                        table_points = points_3d[best_inliers]
                        center_3d = table_points.mean(axis=0)
                        _, _, vh = np.linalg.svd(table_points - center_3d, full_matrices=False)
                        plane_normal = vh[-1]
                        plane_normal /= max(1e-6, float(np.linalg.norm(plane_normal)))
                        plane_offset = -float(np.dot(plane_normal, center_3d))
                        yy, xx = np.mgrid[y1:y2, x1:x2]
                        local_depth = source_depth[y1:y2, x1:x2]
                        local_x = (xx.astype(np.float32) - cx) * local_depth / fx
                        local_y = (yy.astype(np.float32) - cy) * local_depth / fy
                        residual_image = local_x * plane_normal[0] + local_y * plane_normal[1] + local_depth * plane_normal[2] + plane_offset
                        residual_image[local_depth <= 0] = 0
                        warped_table_residual = cv2.warpPerspective(
                            residual_image.astype(np.float32), homography, (canonical_w, canonical_h), flags=cv2.INTER_NEAREST
                        )
                        table_plane_found = True
        if depth_valid_ratio > 0.30 and rows == 1 and cols == 3:
            if axis == "vertical":
                pair_delta = np.diff(warped_depth, axis=0)
                pair_valid = valid_warped[:-1] & valid_warped[1:]
                profile = np.full(canonical_h, np.nan, dtype=np.float32)
                profile[1:] = np.nanmedian(np.where(pair_valid, np.abs(pair_delta), np.nan), axis=1)
                support = pair_valid.mean(axis=1)
            else:
                pair_delta = np.diff(warped_depth, axis=1)
                pair_valid = valid_warped[:, :-1] & valid_warped[:, 1:]
                profile = np.full(canonical_w, np.nan, dtype=np.float32)
                profile[1:] = np.nanmedian(np.where(pair_valid, np.abs(pair_delta), np.nan), axis=0)
                support = pair_valid.mean(axis=0)
            support = np.r_[support[:1], support]
            known = np.flatnonzero(np.isfinite(profile))
            if known.size >= 12:
                axis_size = profile.size
                profile = np.interp(np.arange(axis_size), known, profile[known]).astype(np.float32)
                smooth_window = max(15, int(axis_size * 0.08) // 2 * 2 + 1)
                smooth = cv2.GaussianBlur(profile.reshape(-1, 1), (1, smooth_window), 0).reshape(-1)
                edge_score = _normalize_score(profile) * 0.35 + _normalize_score(np.abs(np.gradient(profile - smooth))) * 0.65
                edge_score *= np.clip(0.25 + 0.75 * support, 0.0, 1.0)
                if warped_table_residual is not None:
                    if axis == "vertical":
                        residual_delta = np.abs(np.diff(warped_table_residual, axis=0))
                        residual_valid = valid_warped[:-1] & valid_warped[1:]
                        residual_profile = np.nanmedian(np.where(residual_valid, residual_delta, np.nan), axis=1)
                    else:
                        residual_delta = np.abs(np.diff(warped_table_residual, axis=1))
                        residual_valid = valid_warped[:, :-1] & valid_warped[:, 1:]
                        residual_profile = np.nanmedian(np.where(residual_valid, residual_delta, np.nan), axis=0)
                    residual_profile = np.r_[residual_profile[:1], residual_profile]
                    residual_profile = np.nan_to_num(residual_profile, nan=0.0, posinf=0.0, neginf=0.0)
                    edge_score = edge_score * 0.72 + _normalize_score(residual_profile) * 0.28
                margin = max(12, int(axis_size * 0.12))
                expected = np.array([axis_size / 3, axis_size * 2 / 3], dtype=np.float32)
                chosen: list[int] = []
                for expected_u in expected:
                    lo = max(margin, int(expected_u - axis_size * 0.22))
                    hi = min(axis_size - margin, int(expected_u + axis_size * 0.22))
                    if hi > lo:
                        chosen.append(lo + int(np.argmax(edge_score[lo:hi])))
                if len(chosen) == 2 and chosen[0] + margin // 2 < chosen[1]:
                    chosen_score = float(np.mean([edge_score[chosen[0]], edge_score[chosen[1]]]))
                    background_score = float(np.percentile(edge_score[margin:axis_size - margin], 60))
                    if chosen_score > max(0.08, background_score * 1.20):
                        divider_u = np.array(chosen, dtype=np.float32)
                        divider_method = "depth-discontinuity+geometry"

    axis_size = canonical_h if axis == "vertical" else canonical_w
    raw_divider_u = divider_u.copy()

    def width_prior(boundaries: np.ndarray) -> tuple[np.ndarray, float, bool]:
        """Score three cell widths in the rectified tray coordinate system.

        Equal physical cells become close to equal after the tray quad is
        rectified.  This is intentionally a soft prior: depth evidence still
        decides the exact divider position, while an implausibly narrow middle
        cell is rejected before it can enter the temporal filter.
        """
        values = np.array([0.0, float(boundaries[0]), float(boundaries[1]), float(axis_size - 1)], dtype=np.float32)
        widths = np.diff(values)
        if np.any(widths <= 1.0):
            return widths, 0.0, False
        middle_ratio = float(widths[1] / max(1.0, min(widths[0], widths[2])))
        arithmetic_error = abs(float(widths[1] - (widths[0] + widths[2]) * 0.5)) / max(1.0, float(axis_size))
        balance_error = float(np.max(widths) / max(1.0, np.min(widths)) - 1.0)
        expected = float((axis_size - 1) / 3.0)
        equal_error = float(np.mean(np.abs(widths - expected)) / max(1.0, expected))
        # Do not permit a collapsed middle cell.  The other terms keep a
        # candidate from explaining two unrelated depth edges as dividers.
        ok = middle_ratio >= 0.60 and arithmetic_error <= 0.18 and balance_error <= 1.60
        score = float(np.clip(
            1.0 - 0.55 * arithmetic_error / 0.18 - 0.30 * equal_error / 0.55
            - 0.15 * max(0.0, 0.60 - middle_ratio) / 0.60,
            0.0, 1.0,
        ))
        return widths, score, ok

    raw_widths, width_prior_score, width_prior_ok = width_prior(raw_divider_u)
    candidate_from_depth = divider_method != "geometry-prior"
    width_rejected = candidate_from_depth and not width_prior_ok
    jump_filtered = False
    transitioning = False
    pending_count = memory.pending_count

    if width_rejected:
        # A depth edge pair that creates a collapsed middle cell is more
        # likely a nut/hand/background edge than the two tray partitions.
        divider_method = "depth-candidate-rejected-width"
        candidate_from_depth = False
        divider_u = np.array([axis_size / 3, axis_size * 2 / 3], dtype=np.float32)

    if candidate_from_depth:
        if memory.boundaries_u is None or memory.axis != axis:
            memory.pending_boundaries_u = None
            memory.pending_count = 0
            memory.transition_target_u = None
            divider_u = raw_divider_u
            memory.stable_frames = 1
        elif memory.transition_target_u is not None:
            target_u = memory.transition_target_u
            divider_u = memory.boundaries_u * 0.76 + target_u * 0.24
            transitioning = True
            if float(np.max(np.abs(divider_u - target_u))) <= axis_size * 0.012:
                divider_u = target_u.copy()
                memory.transition_target_u = None
                transitioning = False
            memory.pending_boundaries_u = None
            memory.pending_count = 0
            memory.stable_frames += 1
        else:
            previous = memory.boundaries_u
            jump = float(np.max(np.abs(raw_divider_u - previous))) / max(1.0, float(axis_size))
            if jump <= 0.075:
                divider_u = previous * 0.76 + raw_divider_u * 0.24
                memory.pending_boundaries_u = None
                memory.pending_count = 0
                memory.stable_frames += 1
            elif memory.pending_boundaries_u is not None:
                pending_jump = float(np.max(np.abs(raw_divider_u - memory.pending_boundaries_u))) / max(1.0, float(axis_size))
                if pending_jump <= 0.055:
                    memory.pending_boundaries_u = memory.pending_boundaries_u * 0.5 + raw_divider_u * 0.5
                    memory.pending_count += 1
                else:
                    memory.pending_boundaries_u = raw_divider_u.copy()
                    memory.pending_count = 1
                pending_count = memory.pending_count
                if memory.pending_count >= 3:
                    memory.transition_target_u = memory.pending_boundaries_u.copy()
                    memory.pending_boundaries_u = None
                    memory.pending_count = 0
                    divider_u = previous * 0.86 + memory.transition_target_u * 0.14
                    transitioning = True
                    jump_filtered = False
                else:
                    divider_u = previous.copy()
                    jump_filtered = True
            else:
                memory.pending_boundaries_u = raw_divider_u.copy()
                memory.pending_count = 1
                pending_count = 1
                divider_u = previous.copy()
                jump_filtered = True
            if jump_filtered:
                memory.stale_frames += 1
            else:
                memory.stale_frames = 0
    elif memory.boundaries_u is not None and memory.axis == axis:
        divider_u = memory.boundaries_u.copy()
        memory.stale_frames += 1
        jump_filtered = width_rejected or quad_jump_filtered
        pending_count = memory.pending_count
        if divider_method == "geometry-prior":
            divider_method = "geometry-prior+hold"
    else:
        memory.stale_frames = 0

    filtered_widths, filtered_width_score, filtered_width_ok = width_prior(divider_u)
    if not filtered_width_ok and memory.boundaries_u is not None and memory.axis == axis:
        divider_u = memory.boundaries_u.copy()
        filtered_widths, filtered_width_score, filtered_width_ok = width_prior(divider_u)
    elif not filtered_width_ok:
        divider_u = np.array([axis_size / 3, axis_size * 2 / 3], dtype=np.float32)
        filtered_widths, filtered_width_score, filtered_width_ok = width_prior(divider_u)

    quad_area = abs(float(cv2.contourArea(quad.reshape(-1, 1, 2))))
    touches_border = bool(np.any(quad[:, 0] <= 2) or np.any(quad[:, 1] <= 2) or np.any(quad[:, 0] >= w - 3) or np.any(quad[:, 1] >= h - 3))
    temporal_hold_ok = (
        memory.boundaries_u is not None
        and memory.axis == axis
        and memory.stale_frames <= 15
    )
    geometry_evidence_ok = (
        using_memory
        or temporal_hold_ok
        or (
            depth_valid_ratio >= 0.30
            and contour_area_ratio >= 0.04
            and quad_area >= h * w * 0.025
            and not touches_border
        )
    )
    if not geometry_evidence_ok:
        geometry.update({
            "method": "rejected",
            "confidence": 0.0,
            "hex_count": int(sum(1 for item in nut_verifications if item["shape_verified"])),
            "nut_verifications": nut_verifications,
            "depth_valid_ratio": round(depth_valid_ratio, 3),
            "message": "深度/轮廓证据不足，暂不输出格子",
            "source": quad_source,
        })
        cv2.putText(view, "RGB-D geometry: insufficient evidence", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 255, 255), 2, cv2.LINE_AA)
        return view, geometry

    memory.quad_px = quad.copy()
    memory.boundaries_u = divider_u.copy()
    memory.axis = axis
    memory.updated_at = now
    memory.last_widths = filtered_widths.copy()

    canonical_boundaries = np.array([0, divider_u[0], divider_u[1], axis_size - 1], dtype=np.float32)

    def project_back(points: np.ndarray) -> np.ndarray:
        projected = cv2.perspectiveTransform(np.asarray(points, dtype=np.float32).reshape(1, -1, 2), inverse_homography)
        return projected.reshape(-1, 2)

    cell_polygons: list[np.ndarray] = []
    cell_depths: list[Optional[float]] = []
    for index in range(cols):
        start_u, end_u = canonical_boundaries[index], canonical_boundaries[index + 1]
        if axis == "vertical":
            canonical_cell = np.array([[0, start_u], [canonical_w - 1, start_u], [canonical_w - 1, end_u], [0, end_u]], dtype=np.float32)
        else:
            canonical_cell = np.array([[start_u, 0], [end_u, 0], [end_u, canonical_h - 1], [start_u, canonical_h - 1]], dtype=np.float32)
        polygon = project_back(canonical_cell)
        cell_polygons.append(polygon)
        if warped_depth is not None:
            mask = np.zeros((canonical_h, canonical_w), dtype=np.uint8)
            cv2.fillPoly(mask, [np.rint(canonical_cell).astype(np.int32)], 255)
            values = warped_depth[mask > 0]
            values = values[values > 0]
            cell_depths.append(round(float(np.median(values)), 1) if values.size else None)
        else:
            cell_depths.append(None)

    overlay = view.copy()
    colors = [(70, 210, 80), (40, 180, 255), (210, 100, 255)]
    for index, polygon in enumerate(cell_polygons):
        points = np.rint(polygon).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(overlay, [points], colors[index % len(colors)])
    view = cv2.addWeighted(overlay, 0.18, view, 0.82, 0)
    cv2.polylines(view, [np.rint(quad).astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 255), 3, cv2.LINE_AA)
    for index, polygon in enumerate(cell_polygons):
        points = np.rint(polygon).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(view, [points], True, colors[index % len(colors)], 3, cv2.LINE_AA)
        center = np.mean(polygon, axis=0).astype(int)
        depth_label = f" Z={cell_depths[index]:.0f}" if cell_depths[index] is not None else " Z=--"
        cv2.putText(view, f"G{index + 1}{depth_label}", tuple(center), cv2.FONT_HERSHEY_SIMPLEX, 0.68, colors[index % len(colors)], 2, cv2.LINE_AA)
    for divider in divider_u:
        if axis == "vertical":
            divider_points = project_back(np.array([[0, divider], [canonical_w - 1, divider]], dtype=np.float32))
        else:
            divider_points = project_back(np.array([[divider, 0], [divider, canonical_h - 1]], dtype=np.float32))
        cv2.line(view, tuple(np.rint(divider_points[0]).astype(int)), tuple(np.rint(divider_points[1]).astype(int)), (255, 0, 255), 4, cv2.LINE_AA)

    for detection in detections:
        if detection.get("class_name") == "box":
            continue
        center_x, center_y = detection["center"]
        for index, polygon in enumerate(cell_polygons):
            if cv2.pointPolygonTest(polygon.astype(np.float32), (float(center_x), float(center_y)), False) >= 0:
                detection["grid_id"] = f"B1-G{index + 1}"
                cv2.circle(view, (center_x, center_y), 7, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(view, detection["grid_id"], (center_x + 8, center_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
                break

    # Re-draw the nut geometry after grid labels so the final third view makes
    # the verified hexagonal boundary visible above the translucent cells.
    draw_nut_verifications(view)

    depth_quality = min(1.0, depth_valid_ratio / 0.70)
    contour_quality = min(1.0, contour_area_ratio / 0.25)
    temporal_quality = 0.55 if jump_filtered else (0.78 if transitioning else 1.0)
    confidence = (
        0.30 * contour_quality
        + 0.38 * depth_quality
        + 0.20 * filtered_width_score
        + 0.12 * (1.0 if candidate_from_depth else 0.45)
    ) * temporal_quality
    if jump_filtered:
        stability_status = "hold-after-jump"
        message = f"跳变候选已过滤，保持上一稳定边界（{memory.pending_count}/3）"
    elif transitioning:
        stability_status = "transitioning"
        message = "新位置已连续确认，正在平滑过渡"
    elif width_rejected:
        stability_status = "width-rejected"
        message = "深度候选违反三格宽度先验，" + ("保持上一稳定边界" if memory.stale_frames else "回退三等分先验")
    elif candidate_from_depth:
        stability_status = "stable"
        message = "深度断层已确认"
    else:
        stability_status = "prior-hold" if memory.stale_frames else "prior"
        message = "深度证据不足，暂用几何先验" + ("并保持上一稳定边界" if memory.stale_frames else "")
    geometry.update({
        "available": True,
        "method": divider_method,
        "axis": axis,
        "confidence": round(float(confidence), 3),
        "quad_px": np.rint(quad).astype(int).tolist(),
        "cells_px": {f"G{index + 1}": np.rint(polygon).astype(int).tolist() for index, polygon in enumerate(cell_polygons)},
        "hex_count": int(sum(1 for item in nut_verifications if item["shape_verified"])),
        "nut_verifications": nut_verifications,
        "divider_u": [round(float(value), 1) for value in divider_u],
        "raw_divider_u": [round(float(value), 1) for value in raw_divider_u],
        "widths_canonical": [round(float(value), 1) for value in filtered_widths],
        "width_prior_score": round(float(filtered_width_score), 3),
        "width_prior_ok": bool(filtered_width_ok),
        "depth_valid_ratio": round(depth_valid_ratio, 3),
        "table_plane_removed": table_plane_found,
        "jump_filtered": bool(jump_filtered),
        "transitioning": bool(transitioning),
        "pending_frames": int(memory.pending_count),
        "stale_frames": int(memory.stale_frames),
        "stable_frames": int(memory.stable_frames),
        "stability": stability_status,
        "smoothing_alpha": 0.24 if not transitioning else 0.14,
        "message": message,
        "source": quad_source,
    })
    label = f"RGB-D | {stability_status} | G widths={','.join(f'{value:.0f}' for value in filtered_widths)} | conf={confidence:.2f}"
    cv2.putText(view, label, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 255, 255), 2, cv2.LINE_AA)
    return view, geometry


class OpenCVCameraSource(CameraSource):
    def __init__(self, index: int = 0) -> None:
        self.name = f"OpenCV 摄像头 #{index}"
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if os.name == "nt" else 0)
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开 OpenCV 摄像头 #{index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    def read(self) -> tuple[np.ndarray, Optional[np.ndarray]]:
        ok, frame = self.cap.read()
        if not ok or frame is None:
            raise RuntimeError("OpenCV 摄像头读取失败")
        return frame, None

    def close(self) -> None:
        self.cap.release()


class GeminiUvcCameraSource(CameraSource):
    """通过 VID/PID 枚举并打开 Gemini 2 的 RGB UVC 接口。

    这条路线只保证 RGB。深度仍需要 pyorbbecsdk 或 ROS2 话题适配。
    """

    def __init__(self) -> None:
        if enumerate_cameras is None:
            raise RuntimeError("缺少 cv2-enumerate-cameras，请先更新 requirements.txt")

        devices = list(enumerate_cameras())
        rgb_devices = [
            device for device in devices
            if device.vid == GEMINI_VID
            and device.pid == GEMINI_PID
            and "RGB" in device.name.upper()
        ]
        if not rgb_devices:
            raise RuntimeError(
                "Windows 没有发现 Gemini 2 RGB UVC 设备；请确认相机已从 WSL detach"
            )

        self.info = rgb_devices[0]
        self.cap = cv2.VideoCapture(self.info.index, self.info.backend)
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开 Gemini 2 RGB 设备：{self.info.name}")

        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        ok, frame = self.cap.read()
        if not ok or frame is None:
            self.cap.release()
            raise RuntimeError(f"Gemini 2 RGB 设备无法读取图像：{self.info.name}")

        self.name = f"{self.info.name} [VID:PID {self.info.vid:04X}:{self.info.pid:04X}]"
        LOG.info(
            "已锁定 Gemini 2 RGB：name=%s index=%s backend=%s resolution=%sx%s",
            self.info.name,
            self.info.index,
            self.info.backend,
            frame.shape[1],
            frame.shape[0],
        )

    def read(self) -> tuple[np.ndarray, Optional[np.ndarray]]:
        ok, frame = self.cap.read()
        if not ok or frame is None:
            raise RuntimeError("Gemini 2 RGB 图像读取失败")
        return frame, None

    def close(self) -> None:
        self.cap.release()


class Ros2BridgeCameraSource(CameraSource):
    """Read synchronized RGB-D frames from the WSL ROS2 bridge."""

    def __init__(self, base_url: str = "http://127.0.0.1:8765") -> None:
        self.base_url = base_url.rstrip("/")
        try:
            with urllib.request.urlopen(f"{self.base_url}/health", timeout=2) as response:
                if response.status != 200:
                    raise RuntimeError(f"ROS2 bridge HTTP 状态异常：{response.status}")
        except (OSError, urllib.error.URLError) as exc:
            raise RuntimeError(
                f"无法连接 WSL Gemini 2 RGB-D bridge：{self.base_url}；请先启动 ROS2 相机和 bridge"
            ) from exc
        try:
            with urllib.request.urlopen(f"{self.base_url}/calibration", timeout=3) as response:
                self.intrinsics = json.loads(response.read().decode("utf-8"))
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
            raise RuntimeError("无法读取 Gemini 2 RGB CameraInfo，不能计算可靠的三维相对位置") from exc
        self.name = "Orbbec Gemini 2 RGB + Depth（WSL ROS2）"

    def read(self) -> tuple[np.ndarray, Optional[np.ndarray]]:
        with urllib.request.urlopen(f"{self.base_url}/frame", timeout=3) as response:
            payload = response.read()
        header_size = struct.calcsize("<4s6I")
        if len(payload) < header_size:
            raise RuntimeError("ROS2 bridge 返回数据不完整")
        magic, color_len, depth_len, color_width, color_height, depth_width, depth_height = struct.unpack(
            "<4s6I", payload[:header_size]
        )
        if magic != b"G2F1":
            raise RuntimeError("ROS2 bridge 返回了未知帧格式")
        color_start = header_size
        color_end = color_start + color_len
        depth_end = color_end + depth_len
        if depth_end > len(payload):
            raise RuntimeError("ROS2 bridge RGB-D 数据长度不匹配")
        bgr = cv2.imdecode(np.frombuffer(payload[color_start:color_end], dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape[:2] != (color_height, color_width):
            raise RuntimeError("ROS2 bridge RGB 解码失败")
        depth = np.frombuffer(zlib.decompress(payload[color_end:depth_end]), dtype="<f4")
        depth = depth.reshape((depth_height, depth_width)).copy()
        if depth.shape != bgr.shape[:2]:
            depth = cv2.resize(depth, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
        return bgr, depth

    def close(self) -> None:
        pass


class OrbbecCameraSource(CameraSource):
    """对 pyorbbecsdk 的常见 API 做适配；SDK 不存在时给出明确错误。"""

    def __init__(self) -> None:
        try:
            from pyorbbecsdk import (  # type: ignore
                Config, OBAlignMode, OBFormat, OBStreamType, Pipeline,
            )
        except ImportError as exc:
            raise RuntimeError("未安装 pyorbbecsdk，无法直接读取 Gemini 2") from exc

        self._sdk = (Config, OBAlignMode, OBFormat, OBStreamType, Pipeline)
        Config, OBAlignMode, OBFormat, OBStreamType, Pipeline = self._sdk
        self.pipeline = Pipeline()
        self.config = Config()
        color_profiles = self.pipeline.get_stream_profile_list(OBStreamType.COLOR)
        depth_profiles = self.pipeline.get_stream_profile_list(OBStreamType.DEPTH)
        color = color_profiles.get_video_stream_profile(640, 480, OBFormat.RGB, 30)
        depth = depth_profiles.get_video_stream_profile(640, 480, OBFormat.Y16, 30)
        self.config.enable_stream(color)
        self.config.enable_stream(depth)
        try:
            self.config.set_align_mode(OBAlignMode.ALIGN_D2C_HW_MODE)
        except Exception:
            try:
                self.config.set_align_mode(OBAlignMode.HW_MODE)
            except Exception:
                LOG.info("当前 pyorbbecsdk 不支持硬件对齐，继续读取原始流")
        self.pipeline.start(self.config)
        self.name = "Orbbec Gemini 2（RGB + Depth）"

    def read(self) -> tuple[np.ndarray, Optional[np.ndarray]]:
        frames = self.pipeline.wait_for_frames(1000)
        if frames is None:
            raise RuntimeError("Gemini 2 等待帧超时")
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if color_frame is None:
            raise RuntimeError("Gemini 2 没有收到 RGB 帧")
        color = np.asanyarray(color_frame.get_data())
        color = color.reshape((color_frame.get_height(), color_frame.get_width(), 3))
        bgr = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
        depth_mm = None
        if depth_frame is not None:
            depth = np.asanyarray(depth_frame.get_data())
            depth = depth.reshape((depth_frame.get_height(), depth_frame.get_width()))
            try:
                depth_mm = depth.astype(np.float32) * float(depth_frame.get_depth_scale())
            except Exception:
                depth_mm = depth.astype(np.float32)
        return bgr, depth_mm

    def close(self) -> None:
        try:
            self.pipeline.stop()
        except Exception:
            pass


class CameraManager:
    def __init__(self, source_name: str, camera_index: int, bridge_url: str) -> None:
        self.source_name = source_name
        self.camera_index = camera_index
        self.bridge_url = bridge_url
        self.source: Optional[CameraSource] = None
        self.lock = threading.Lock()

    def connect(self) -> CameraSource:
        with self.lock:
            if self.source is not None:
                return self.source
            errors: list[str] = []
            candidates = ["ros2", "orbbec", "gemini", "opencv"] if self.source_name == "auto" else [self.source_name]
            for candidate in candidates:
                try:
                    if candidate == "ros2":
                        self.source = Ros2BridgeCameraSource(self.bridge_url)
                    elif candidate == "orbbec":
                        self.source = OrbbecCameraSource()
                    elif candidate == "gemini":
                        self.source = GeminiUvcCameraSource()
                    else:
                        self.source = OpenCVCameraSource(self.camera_index)
                    LOG.info("摄像头已连接：%s", self.source.name)
                    return self.source
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{candidate}: {exc}")
            raise RuntimeError("；".join(errors))

    def close(self) -> None:
        with self.lock:
            if self.source:
                self.source.close()
            self.source = None


class LabState:
    def __init__(self, camera: CameraManager, imgsz: int = 640, grid_rows: int = 3, grid_cols: int = 4) -> None:
        DATA_DIR.mkdir(exist_ok=True)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        self.camera = camera
        self.imgsz = imgsz
        self.grid_rows = max(1, int(grid_rows))
        self.grid_cols = max(1, int(grid_cols))
        self.frames = FrameState()
        self.tray_geometry = TrayGeometryMemory()
        self.model_lock = threading.Lock()
        self.model: Any = None
        self.model_path = ""
        self.model_name = ""
        self.model_error = ""
        self.capture_running = True
        self.stop_event = threading.Event()
        self.inference_thread = threading.Thread(target=self._capture_loop, daemon=True, name="camera-inference")
        self.inference_thread.start()
        self.job_lock = threading.Lock()
        self.job: Optional[dict[str, Any]] = None

    @property
    def models_path(self) -> Path:
        return DATA_DIR / "models.json"

    @property
    def experiments_path(self) -> Path:
        return DATA_DIR / "experiments.json"

    def models(self) -> list[dict[str, Any]]:
        return read_json(self.models_path, [])

    def experiments(self) -> list[dict[str, Any]]:
        return read_json(self.experiments_path, [])

    def load_model(self, path: str, name: str = "") -> None:
        path_obj = resolve_project_path(path).resolve()
        if not path_obj.is_file() or path_obj.suffix.lower() != ".pt":
            raise ValueError(f"模型文件不存在或不是 .pt：{path_obj}")
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:
            raise RuntimeError("未安装 ultralytics，请先安装 requirements.txt") from exc
        with self.model_lock:
            self.model = YOLO(str(path_obj))
            self.model_path = str(path_obj)
            self.model_name = name or path_obj.stem
            self.model_error = ""
        LOG.info("已加载模型：%s", path_obj)

    def _capture_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                source = self.camera.connect()
                start = time.perf_counter()
                bgr, depth = source.read()
                annotated = bgr.copy()
                detections: list[dict[str, Any]] = []
                with self.model_lock:
                    model = self.model
                if model is not None:
                    result = model.predict(source=bgr, verbose=False, conf=0.25, imgsz=self.imgsz, device=None)[0]
                    annotated = result.plot()
                    names = result.names
                    boxes = result.boxes
                    if boxes is not None:
                        for box in boxes:
                            xyxy = box.xyxy[0].cpu().numpy().tolist()
                            cls = int(box.cls[0].item())
                            confidence = float(box.conf[0].item())
                            x1, y1, x2, y2 = [int(x) for x in xyxy]
                            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                            distance_mm = None
                            position_mm = None
                            if depth is not None and 0 <= cy < depth.shape[0] and 0 <= cx < depth.shape[1]:
                                patch = depth[max(0, cy - 2):cy + 3, max(0, cx - 2):cx + 3]
                                valid = patch[np.isfinite(patch) & (patch > 0)]
                                if valid.size:
                                    distance_mm = round(float(np.median(valid)), 1)
                                    if distance_mm and self.camera.source_name == "ros2":
                                        intrinsics = getattr(source, "intrinsics", None)
                                        if intrinsics and intrinsics["fx"] > 0 and intrinsics["fy"] > 0:
                                            position_mm = [
                                                round((cx - intrinsics["cx"]) * distance_mm / intrinsics["fx"], 1),
                                                round((cy - intrinsics["cy"]) * distance_mm / intrinsics["fy"], 1),
                                                distance_mm,
                                            ]
                            detections.append({
                                "class_id": cls,
                                "class_name": names.get(cls, str(cls)) if isinstance(names, dict) else str(cls),
                                "confidence": round(confidence, 3),
                                "box": [x1, y1, x2, y2],
                                "center": [cx, cy],
                                "distance_mm": distance_mm,
                                "position_mm": position_mm,
                                "grid_id": None,
                            })
                depth_enhanced, geometry = depth_enhanced_view(
                    bgr,
                    depth,
                    detections,
                    self.grid_rows,
                    self.grid_cols,
                    getattr(source, "intrinsics", None),
                    self.tray_geometry,
                )
                latency = (time.perf_counter() - start) * 1000
                ok, encoded = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                enhanced_ok, enhanced_encoded = cv2.imencode(
                    ".jpg", depth_enhanced, [int(cv2.IMWRITE_JPEG_QUALITY), 85]
                )
                if ok and enhanced_ok:
                    self.frames.update(
                        bgr,
                        depth,
                        encoded.tobytes(),
                        depth_preview_jpeg(depth),
                        enhanced_encoded.tobytes(),
                        detections,
                        geometry,
                        latency,
                        source.name,
                    )
            except Exception as exc:  # noqa: BLE001
                with self.frames.lock:
                    self.frames.error = str(exc)
                    self.frames.camera = "连接失败"
                self.camera.close()
                time.sleep(2)

    def stop(self) -> None:
        self.stop_event.set()
        self.camera.close()

    def save_experiment(self, data: dict[str, Any]) -> dict[str, Any]:
        _, telemetry = self.frames.snapshot()
        record = {
            "id": uuid.uuid4().hex[:10],
            "created_at": now_text(),
            "model": self.model_name or data.get("model", ""),
            "model_path": self.model_path,
            "camera": telemetry.get("camera"),
            "telemetry": telemetry,
            "fields": data,
        }
        records = self.experiments()
        records.insert(0, record)
        write_json(self.experiments_path, records)
        return record

    def start_training(self, config: dict[str, Any]) -> dict[str, Any]:
        with self.job_lock:
            if self.job and self.job["status"] == "running":
                raise RuntimeError("已有训练任务在运行")
            base = resolve_project_path(str(config.get("base_model", ""))).resolve()
            data = resolve_project_path(str(config.get("data_yaml", ""))).resolve()
            if not base.is_file() or base.suffix.lower() != ".pt":
                raise ValueError(f"基础模型不存在：{base}")
            if not data.is_file() or data.suffix.lower() not in {".yaml", ".yml"}:
                raise ValueError(f"data.yaml 不存在：{data}")
            try:
                import ultralytics  # type: ignore  # noqa: F401
            except ImportError as exc:
                raise RuntimeError("未安装 ultralytics，请先安装 requirements.txt") from exc
            job_id = uuid.uuid4().hex[:10]
            job_dir = RUN_DIR / f"{time.strftime('%Y%m%d_%H%M%S')}_{job_id}"
            job = {
                "id": job_id, "status": "running", "created_at": now_text(),
                "config": config, "run_dir": str(job_dir), "logs": [], "history": [],
                "progress": 0, "best_model": "", "metrics": {}, "error": "",
            }
            self.job = job
            thread = threading.Thread(target=self._training_worker, args=(job,), daemon=True, name=f"train-{job_id}")
            job["stop_event"] = threading.Event()
            thread.start()
            return self.public_job(job)

    def public_job(self, job: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
        if not job:
            return None
        return {k: v for k, v in job.items() if k != "stop_event"}

    def refresh_job_from_disk(self) -> None:
        with self.job_lock:
            job = self.job
            if not job:
                return
            results_path = Path(job["run_dir"]) / "train" / "results.csv"
        history = self._read_history(results_path)
        if not history:
            return
        with self.job_lock:
            if self.job is job:
                job["history"] = history
                job["metrics"] = history[-1]

    def _training_worker(self, job: dict[str, Any]) -> None:
        class JobWriter:
            def __init__(self, outer: LabState) -> None:
                self.outer = outer

            def write(self, text: str) -> int:
                text = text.rstrip()
                if text:
                    with self.outer.job_lock:
                        job["logs"].append(text[-500:])
                        job["logs"] = job["logs"][-120:]
                        match = re.search(r"(\d+)\s*/\s*(\d+)", text)
                        if match:
                            job["progress"] = round(int(match.group(1)) * 100 / max(1, int(match.group(2))), 1)
                return len(text)

            def flush(self) -> None:
                pass

        try:
            from ultralytics import YOLO  # type: ignore
            cfg = job["config"]
            job_dir = Path(job["run_dir"])
            job_dir.mkdir(parents=True, exist_ok=True)
            model = YOLO(str(Path(cfg["base_model"]).expanduser().resolve()))

            def check_stop(_trainer: Any) -> None:
                if job["stop_event"].is_set():
                    raise KeyboardInterrupt("用户停止训练")

            model.add_callback("on_train_epoch_end", check_stop)
            train_args: dict[str, Any] = {
                "data": str(Path(cfg["data_yaml"]).expanduser().resolve()),
                "epochs": int(cfg.get("epochs", 100)),
                "imgsz": int(cfg.get("imgsz", 640)),
                "batch": int(cfg.get("batch", 16)),
                "device": cfg.get("device", "0") or "0",
                "workers": int(cfg.get("workers", 2)),
                "project": str(job_dir), "name": "train", "exist_ok": True,
                "verbose": True,
            }
            if cfg.get("lr0"):
                train_args["lr0"] = float(cfg["lr0"])
            if cfg.get("freeze"):
                train_args["freeze"] = int(cfg["freeze"])
            with contextlib.redirect_stdout(JobWriter(self)), contextlib.redirect_stderr(JobWriter(self)):
                model.train(**train_args)
            best = job_dir / "train" / "weights" / "best.pt"
            job["best_model"] = str(best) if best.exists() else ""
            history = self._read_history(job_dir / "train" / "results.csv")
            job["history"] = history
            job["metrics"] = history[-1] if history else {}
            if best.exists():
                entry = {
                    "id": uuid.uuid4().hex[:10], "name": cfg.get("name") or best.stem,
                    "version": cfg.get("version", ""), "path": str(best),
                    "created_at": now_text(), "source": "fine-tune", "job_id": job["id"],
                    "notes": cfg.get("notes", ""), "metrics": job["metrics"],
                }
                models = self.models()
                models.insert(0, entry)
                write_json(self.models_path, models)
            job["progress"] = 100
            job["status"] = "completed"
        except KeyboardInterrupt:
            job["status"] = "stopped"
            job["error"] = "训练已停止，可能已保存 last.pt"
        except Exception as exc:  # noqa: BLE001
            LOG.exception("训练失败")
            job["status"] = "failed"
            job["error"] = str(exc)
        finally:
            with self.job_lock:
                job["logs"] = job["logs"][-120:]

    @staticmethod
    def _read_history(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        try:
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            history = []
            for row in rows:
                result: dict[str, Any] = {}
                for key, value in row.items():
                    try:
                        result[key.strip()] = round(float(value), 5)
                    except (TypeError, ValueError):
                        result[key.strip()] = value
                history.append(result)
            return history[-300:]
        except OSError:
            return []


def register_model(state: LabState, data: dict[str, Any]) -> dict[str, Any]:
    path = str(resolve_project_path(str(data.get("path", ""))).resolve())
    if not Path(path).is_file() or Path(path).suffix.lower() != ".pt":
        raise ValueError("模型路径不存在，或文件不是 .pt")
    entry = {
        "id": uuid.uuid4().hex[:10], "name": data.get("name") or Path(path).stem,
        "version": data.get("version", ""), "path": path, "created_at": now_text(),
        "source": data.get("source", "manual"), "notes": data.get("notes", ""),
        "metrics": data.get("metrics", {}),
    }
    models = state.models()
    models.insert(0, entry)
    write_json(state.models_path, models)
    return entry


PAGE = r"""
<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gemini 2 · YOLOv11 实验台</title>
<style>
:root{--bg:#f4f6f8;--card:#fff;--ink:#17212b;--muted:#657486;--blue:#1769aa;--green:#17834b;--red:#b3261e;--line:#dfe5eb}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px system-ui,-apple-system,"Microsoft YaHei",sans-serif}
header{background:#172b4d;color:white;padding:18px 24px}header h1{margin:0 0 5px;font-size:23px}header p{margin:0;opacity:.84}
nav{display:flex;gap:8px;padding:12px 24px;background:white;border-bottom:1px solid var(--line);position:sticky;top:0;z-index:2}nav button{background:white;color:var(--ink);border:1px solid var(--line)}nav button.active{background:var(--blue);color:white;border-color:var(--blue)}
main{padding:20px 24px;max-width:1500px;margin:auto}.tab{display:none}.tab.active{display:block}.grid{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(300px,.8fr);gap:18px}.card{background:var(--card);border-radius:12px;padding:16px;box-shadow:0 2px 9px #0000000d;margin-bottom:18px}.card h2{font-size:18px;margin:0 0 14px}.card h3{font-size:15px;margin:16px 0 8px}.video{width:100%;min-height:300px;background:#101418;border-radius:8px;object-fit:contain}.dual-video{display:grid;grid-template-columns:1fr 1fr;gap:12px}.triple-video{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.dual-video h2,.triple-video h2{font-size:16px;margin-bottom:8px}.depth-note{margin:7px 0 0;color:var(--muted);font-size:12px}.row{display:flex;gap:9px;align-items:end;flex-wrap:wrap}.field{display:flex;flex-direction:column;gap:5px;flex:1;min-width:160px}.field label{color:var(--muted);font-size:12px}.field input,.field select,.field textarea{width:100%;padding:9px;border:1px solid #cbd5df;border-radius:6px;background:white;color:var(--ink)}textarea{min-height:75px;resize:vertical}button{border:0;border-radius:6px;padding:9px 14px;color:white;background:var(--blue);cursor:pointer}button.secondary{background:#eef3f7;color:var(--ink)}button.green{background:var(--green)}button.danger{background:var(--red)}button:disabled{opacity:.5;cursor:not-allowed}.metric-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:9px}.metric{background:#f5f8fa;border-radius:7px;padding:10px}.metric small{display:block;color:var(--muted)}.metric strong{font-size:20px}.pill{display:inline-block;border-radius:20px;padding:4px 9px;background:#e8eef5;color:#345}.ok{color:var(--green)}.bad{color:var(--red)}.muted{color:var(--muted)}table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:9px;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--muted);font-weight:500}.scroll{max-height:260px;overflow:auto}.log{font:12px ui-monospace,Consolas,monospace;background:#111923;color:#d8e4ed;padding:10px;border-radius:7px;white-space:pre-wrap;max-height:240px;overflow:auto}.bar{height:10px;background:#e6ebef;border-radius:9px;overflow:hidden}.bar i{display:block;height:100%;background:var(--blue);width:0}.notice{padding:10px;border-radius:7px;background:#fff8e1;color:#755b00}.empty{padding:24px;color:var(--muted);text-align:center}.hidden{display:none!important}@media(max-width:1100px){.triple-video{grid-template-columns:1fr}}@media(max-width:900px){.grid{grid-template-columns:1fr}.dual-video{grid-template-columns:1fr}.metric-grid{grid-template-columns:repeat(2,1fr)}}
</style></head><body>
<header><h1>Gemini 2 · YOLOv11 实时测试与 Fine-tune</h1><p>本地实验台：实时观测、模型登记、微调训练、真实效果记录</p></header>
<nav><button class="active" data-tab="live">实时测试</button><button data-tab="train">Fine-tune 训练</button><button data-tab="models">模型管理</button><button data-tab="experiments">实验记录</button></nav>
<main>
<section id="live" class="tab active"><div class="grid"><div class="card"><div class="triple-video"><div><h2>实时 RGB 检测画面</h2><img id="stream" class="video" src="/api/stream" alt="实时 RGB 检测画面"></div><div><h2>Gemini 2 深度测量图</h2><img id="depth-stream" class="video" src="/api/depth-stream" alt="Gemini 2 实时深度伪彩图"><p class="depth-note">这是 Gemini 2 的 RGB-D 深度测量伪彩图，不是 YOLO 直接预测的单目深度：蓝色表示相对近，红色表示相对远；目标表格中的距离是中心区域深度中值。</p></div><div><h2>深度增强三格视图</h2><img id="depth-enhanced-stream" class="video" src="/api/depth-enhanced-stream" alt="YOLO 检测后结合深度划分三个格子的实时画面"><p class="depth-note">YOLO 只提供螺母筐粗略位置；算法自动判断长轴方向，在透视坐标中利用桌面平面校正后的深度断层寻找两个隔板，再投影回原图显示三个实时四边形格子。</p></div></div><div class="row" style="margin-top:12px"><div class="field"><label>选择模型</label><select id="live-model"></select></div><button id="load-model">加载模型</button><button id="refresh-models" class="secondary">刷新</button><button id="save-shot" class="secondary">保存截图</button></div><p id="live-message" class="muted"></p></div>
<div><div class="card"><h2>运行状态</h2><div class="metric-grid"><div class="metric"><small>摄像头</small><strong id="camera">--</strong></div><div class="metric"><small>FPS</small><strong id="fps">--</strong></div><div class="metric"><small>延迟</small><strong id="latency">--</strong></div><div class="metric"><small>目标数</small><strong id="count">--</strong></div><div class="metric"><small>当前模型</small><strong id="current-model" style="font-size:14px">未加载</strong></div><div class="metric"><small>帧状态</small><strong id="frame">--</strong></div><div class="metric"><small>深度范围</small><strong id="depth-range" style="font-size:14px">--</strong></div><div class="metric"><small>格子几何</small><strong id="geometry" style="font-size:14px">等待螺母筐</strong></div></div><p id="camera-error" class="bad"></p></div>
<div class="card"><h2>当前目标</h2><div id="detections" class="scroll"><div class="empty">暂时没有检测结果</div></div></div><div class="card"><h2>保存本次测试效果</h2><div class="field"><label>场景</label><input id="exp-scene" placeholder="例如：白色背景、距离 50 cm、室内灯光"></div><div class="field" style="margin-top:9px"><label>实际效果 / 失败原因</label><textarea id="exp-notes" placeholder="例如：强光下银色螺母漏检 2 次，坐标较稳定"></textarea></div><div class="row" style="margin-top:9px"><div class="field"><label>实际目标数</label><input id="actual-count" type="number" min="0"></div><div class="field"><label>正确检测数</label><input id="correct-count" type="number" min="0"></div><div class="field"><label>漏检数</label><input id="miss-count" type="number" min="0"></div><div class="field"><label>误检数</label><input id="false-count" type="number" min="0"></div></div><button id="save-exp" class="green" style="margin-top:10px">保存实验记录</button><span id="exp-message" class="muted" style="margin-left:8px"></span></div></div></div></section>
<section id="train" class="tab"><div class="grid"><div class="card"><h2>启动 Fine-tune</h2><div class="notice">训练在本机 Python 后台执行。训练期间建议先停止实时推理，避免 GPU 资源互相争抢。</div><h3>模型与数据</h3><div class="field"><label>基础模型 .pt 路径</label><input id="base-model" placeholder="D:\\models\\yolo11n.pt"></div><div class="field"><label>数据集 data.yaml 路径</label><input id="data-yaml" placeholder="D:\\datasets\\nuts\\data.yaml"></div><div class="row" style="margin-top:9px"><div class="field"><label>输出模型名称</label><input id="train-name" placeholder="nut_v4"></div><div class="field"><label>版本</label><input id="train-version" placeholder="v4"></div></div><h3>训练参数</h3><div class="row"><div class="field"><label>Epochs</label><input id="epochs" type="number" value="100" min="1"></div><div class="field"><label>Image size</label><input id="imgsz" type="number" value="640" min="32"></div><div class="field"><label>Batch</label><input id="batch" type="number" value="16" min="-1"></div><div class="field"><label>Device</label><input id="device" value="0" placeholder="0 或 cpu"></div></div><div class="row" style="margin-top:9px"><div class="field"><label>Workers</label><input id="workers" type="number" value="2" min="0"></div><div class="field"><label>学习率 lr0（可空）</label><input id="lr0" type="number" step="0.00001" placeholder="默认值"></div><div class="field"><label>冻结层数（可空）</label><input id="freeze" type="number" min="0" placeholder="不冻结"></div></div><div class="field" style="margin-top:9px"><label>本次微调目标和备注</label><textarea id="train-notes" placeholder="例如：加入强光、遮挡和反光样本"></textarea></div><div class="row" style="margin-top:12px"><button id="start-train" class="green">开始 Fine-tune</button><button id="stop-train" class="danger" disabled>停止训练</button><span id="train-message" class="muted"></span></div></div>
<div class="card"><h2>训练状态</h2><div class="metric-grid"><div class="metric"><small>状态</small><strong id="job-status">无任务</strong></div><div class="metric"><small>进度</small><strong id="job-progress">0%</strong></div><div class="metric"><small>最佳模型</small><strong id="job-best" style="font-size:12px;word-break:break-all">--</strong></div></div><div class="bar" style="margin:14px 0"><i id="job-bar"></i></div><h3>训练曲线</h3><canvas id="job-chart" height="180" style="width:100%;background:#f7f9fa;border-radius:7px"></canvas><p id="job-chart-note" class="muted">训练开始后从 results.csv 读取 mAP50 和 loss</p><h3>最后指标</h3><div id="job-metrics" class="muted">训练结束后显示 results.csv 最后一行</div><h3>训练日志</h3><div id="job-log" class="log">暂无日志</div></div></div></section>
<section id="models" class="tab"><div class="card"><h2>登记已有模型</h2><div class="row"><div class="field"><label>模型 .pt 路径</label><input id="model-path" placeholder="D:\\models\\best.pt"></div><div class="field"><label>名称</label><input id="model-name" placeholder="螺母检测"></div><div class="field"><label>版本</label><input id="model-version" placeholder="v1"></div></div><div class="field" style="margin-top:9px"><label>备注</label><input id="model-notes" placeholder="训练数据或用途"></div><button id="register-model" style="margin-top:10px">登记模型</button><span id="model-message" class="muted" style="margin-left:8px"></span></div><div class="card"><h2>模型列表</h2><div id="model-table"></div></div></section>
<section id="experiments" class="tab"><div class="card"><h2>历史实验记录</h2><div id="experiment-table"></div></div></section>
</main>
<script>
const $=id=>document.getElementById(id); const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>{document.querySelectorAll('nav button').forEach(x=>x.classList.remove('active'));document.querySelectorAll('.tab').forEach(x=>x.classList.remove('active'));b.classList.add('active');$(b.dataset.tab).classList.add('active');if(b.dataset.tab==='models')refreshModels();if(b.dataset.tab==='experiments')refreshExperiments()});
async function api(url,opt){const r=await fetch(url,opt);const j=await r.json();if(!r.ok)throw Error(j.error||'请求失败');return j}
async function refreshModels(){const ms=await api('/api/models');$('live-model').innerHTML='<option value="">不加载模型（只看相机）</option>'+ms.map(m=>`<option value="${esc(m.path)}" data-name="${esc(m.name)}">${esc(m.name)} ${esc(m.version)}</option>`).join('');$('model-table').innerHTML=ms.length?`<table><tr><th>名称</th><th>版本</th><th>路径</th><th>来源</th><th>操作</th></tr>${ms.map(m=>`<tr><td>${esc(m.name)}</td><td>${esc(m.version)}</td><td><code>${esc(m.path)}</code></td><td>${esc(m.source)}</td><td><button class="secondary" onclick="loadPath(${JSON.stringify(m.path)},${JSON.stringify(m.name)})">加载</button></td></tr>`).join('')}</table>`:'<div class="empty">还没有登记模型</div>'}
async function loadPath(path,name){try{await api('/api/model/load',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path,name})});$('live-message').textContent='已加载：'+name}catch(e){$('live-message').textContent=e.message}}
async function status(){try{const s=await api('/api/status');const g=s.geometry||{};$('camera').textContent=s.camera;$('fps').textContent=s.fps+' FPS';$('latency').textContent=s.latency_ms+' ms';$('count').textContent=s.detections.length;$('current-model').textContent=s.model||'未加载';$('frame').textContent=s.frame_no;$('depth-range').textContent=s.depth_available?(s.depth_min_mm+'–'+s.depth_max_mm+' mm'):'无深度';$('geometry').textContent=g.available?`${g.axis||'--'} / ${g.confidence} / ${g.method}`:(g.message||'等待螺母筐');$('camera-error').textContent=s.error||'';$('detections').innerHTML=s.detections.length?`<table><tr><th>类别</th><th>置信度</th><th>中心</th><th>格子</th><th>深度 Z</th><th>相机坐标 X,Y,Z</th></tr>${s.detections.map(d=>`<tr><td>${esc(d.class_name)}</td><td>${d.confidence}</td><td>${d.center.join(', ')}</td><td>${d.grid_id||'--'}</td><td>${d.distance_mm==null?'--':d.distance_mm+' mm'}</td><td>${d.position_mm==null?'--':d.position_mm.join(', ')+' mm'}</td></tr>`).join('')}</table>`:'<div class="empty">暂时没有检测结果</div>'}catch(e){$('camera-error').textContent=e.message}}
$('refresh-models').onclick=refreshModels;$('load-model').onclick=()=>{const o=$('live-model').selectedOptions[0];if(!$('live-model').value){loadPath('', '');return}loadPath($('live-model').value,o.dataset.name)};
$('save-shot').onclick=async()=>{try{const j=await api('/api/snapshot',{method:'POST'});$('live-message').textContent='已保存：'+j.file}catch(e){$('live-message').textContent=e.message}};
$('register-model').onclick=async()=>{try{const j=await api('/api/models',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path:val('model-path'),name:val('model-name'),version:val('model-version'),notes:val('model-notes')})});$('model-message').textContent='已登记：'+j.name;refreshModels()}catch(e){$('model-message').textContent=e.message}};
$('save-exp').onclick=async()=>{try{const j=await api('/api/experiments',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({scene:$('exp-scene').value,notes:$('exp-notes').value,actual_count:$('actual-count').value,correct_count:$('correct-count').value,miss_count:$('miss-count').value,false_positive_count:$('false-count').value})});$('exp-message').textContent='已保存 '+j.id;refreshExperiments()}catch(e){$('exp-message').textContent=e.message}};
function val(id){return $(id).value} function numberOrNull(id){const x=val(id);return x===''?null:Number(x)}
$('start-train').onclick=async()=>{try{const j=await api('/api/train/start',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({base_model:val('base-model'),data_yaml:val('data-yaml'),name:val('train-name'),version:val('train-version'),epochs:Number(val('epochs')),imgsz:Number(val('imgsz')),batch:Number(val('batch')),device:val('device'),workers:Number(val('workers')),lr0:numberOrNull('lr0'),freeze:numberOrNull('freeze'),notes:val('train-notes')})});$('train-message').textContent='训练已启动：'+j.id;pollJob()}catch(e){$('train-message').textContent=e.message}};
$('stop-train').onclick=async()=>{try{await api('/api/train/stop',{method:'POST'});$('train-message').textContent='已请求停止训练'}catch(e){$('train-message').textContent=e.message}};
function drawChart(history){const c=$('job-chart'),ctx=c.getContext('2d'),w=c.clientWidth||600,h=180,d=devicePixelRatio||1;c.width=w*d;c.height=h*d;ctx.scale(d,d);ctx.clearRect(0,0,w,h);if(!history||history.length<1){$('job-chart-note').textContent='训练开始后从 results.csv 读取 mAP50 和 loss';return}const keys=Object.keys(history[0]);const pick=(terms)=>keys.find(k=>terms.some(t=>k.toLowerCase().includes(t)));const mapKey=pick(['map50']);const lossKey=pick(['train/box_loss','train/cls_loss','loss']);const series=[];if(mapKey)series.push({key:mapKey,color:'#1769aa',label:'mAP50'});if(lossKey)series.push({key:lossKey,color:'#d97706',label:'loss'});if(!series.length){$('job-chart-note').textContent='results.csv 中暂未找到可绘制的 mAP/loss 列';return}let vals=series.flatMap(s=>history.map(r=>Number(r[s.key])).filter(Number.isFinite));let min=Math.min(...vals),max=Math.max(...vals);if(min===max){min-=1;max+=1}const x=i=>36+(w-52)*(i/Math.max(1,history.length-1)),y=v=>h-22-(h-42)*(v-min)/(max-min);ctx.strokeStyle='#d8e0e7';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(36,10);ctx.lineTo(36,h-22);ctx.lineTo(w-10,h-22);ctx.stroke();for(const s of series){ctx.strokeStyle=s.color;ctx.lineWidth=2;ctx.beginPath();history.forEach((r,i)=>{const v=Number(r[s.key]);if(!Number.isFinite(v))return;i?ctx.lineTo(x(i),y(v)):ctx.moveTo(x(i),y(v))});ctx.stroke()}ctx.font='12px system-ui';series.forEach((s,i)=>{ctx.fillStyle=s.color;ctx.fillText(s.label,48+i*90,16)});$('job-chart-note').textContent=`已绘制 ${history.length} 个 Epoch：${series.map(s=>s.label).join('、')}`}
async function pollJob(){try{const j=await api('/api/train/status');if(!j){$('job-status').textContent='无任务';return}$('job-status').textContent=j.status;$('job-progress').textContent=j.progress+'%';$('job-bar').style.width=j.progress+'%';$('job-best').textContent=j.best_model||'--';$('job-log').textContent=(j.logs||[]).join('\n');$('job-log').scrollTop=$('job-log').scrollHeight;$('job-metrics').textContent=Object.entries(j.metrics||{}).map(([k,v])=>k+': '+v).join(' · ')||'训练中';drawChart(j.history||[]);$('stop-train').disabled=j.status!=='running';if(j.status==='running')setTimeout(pollJob,1500);else {refreshModels();$('train-message').textContent=j.status==='completed'?'训练完成，best.pt 已自动登记':(j.error||j.status)}}catch(e){$('train-message').textContent=e.message}}
async function refreshExperiments(){const xs=await api('/api/experiments');$('experiment-table').innerHTML=xs.length?`<table><tr><th>时间</th><th>模型</th><th>场景</th><th>实时性能</th><th>人工效果</th></tr>${xs.map(x=>`<tr><td>${esc(x.created_at)}</td><td>${esc(x.model)}</td><td>${esc(x.fields.scene)}</td><td>FPS ${esc(x.telemetry.fps)}<br>延迟 ${esc(x.telemetry.latency_ms)} ms</td><td>实际 ${esc(x.fields.actual_count)}，正确 ${esc(x.fields.correct_count)}，漏检 ${esc(x.fields.miss_count)}，误检 ${esc(x.fields.false_positive_count)}<br>${esc(x.fields.notes)}</td></tr>`).join('')}</table>`:'<div class="empty">还没有实验记录</div>'}
async function geometryDetails(){try{const s=await api('/api/status'),g=s.geometry||{},hex=Number(g.hex_count||0);if(g.available){$('geometry').textContent=`${g.stability||g.method||'--'} / ${(g.widths_canonical||[]).map(x=>Math.round(x)).join(',')} / HEX ${hex} / conf ${g.confidence}`}else if(hex){$('geometry').textContent=`HEX ${hex} / ${g.message||'几何待确认'}`}}catch(e){}}
refreshModels();refreshExperiments();status();geometryDetails();setInterval(status,1000);setInterval(geometryDetails,1000);setInterval(()=>{if($('train').classList.contains('active'))pollJob()},5000);
</script></body></html>
"""


def make_app(state: LabState, port: int) -> Flask:
    app = Flask(__name__)

    @app.get("/")
    def index() -> str:
        return render_template_string(PAGE, port=port)

    @app.get("/api/status")
    def status():
        _, telemetry = state.frames.snapshot()
        return jsonify({"model": state.model_name, **telemetry})

    @app.get("/api/stream")
    def stream():
        def generate():
            last = -1
            while True:
                jpeg, telemetry = state.frames.snapshot()
                if jpeg is not None and telemetry["frame_no"] != last:
                    last = telemetry["frame_no"]
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                time.sleep(0.03)
        return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/depth-stream")
    def depth_stream():
        def generate():
            last = -1
            while True:
                with state.frames.lock:
                    depth_jpeg = state.frames.depth_jpeg
                    frame_no = state.frames.frame_no
                if depth_jpeg is not None and frame_no != last:
                    last = frame_no
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + depth_jpeg + b"\r\n"
                time.sleep(0.03)
        return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/depth-enhanced-stream")
    def depth_enhanced_stream():
        def generate():
            last = -1
            while True:
                with state.frames.lock:
                    enhanced_jpeg = state.frames.depth_enhanced_jpeg
                    frame_no = state.frames.frame_no
                if enhanced_jpeg is not None and frame_no != last:
                    last = frame_no
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + enhanced_jpeg + b"\r\n"
                time.sleep(0.03)
        return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/models")
    def list_models():
        return jsonify(state.models())

    @app.post("/api/models")
    def add_model():
        try:
            return jsonify(register_model(state, request.get_json(silent=True) or {}))
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/model/load")
    def load_model():
        try:
            data = request.get_json(silent=True) or {}
            if not data.get("path"):
                with state.model_lock:
                    state.model = None
                    state.model_name = ""
                    state.model_path = ""
                return jsonify({"ok": True, "message": "已卸载模型"})
            state.load_model(str(data["path"]), str(data.get("name", "")))
            return jsonify({"ok": True, "model": state.model_name})
        except Exception as exc:
            state.model_error = str(exc)
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/snapshot")
    def snapshot():
        with state.frames.lock:
            image = None if state.frames.bgr is None else state.frames.bgr.copy()
        if image is None:
            return jsonify({"error": "还没有收到相机画面"}), 409
        path = DATA_DIR / "captures" / f"{time.strftime('%Y%m%d_%H%M%S')}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), image):
            return jsonify({"error": "保存截图失败"}), 500
        return jsonify({"ok": True, "file": str(path)})

    @app.get("/api/experiments")
    def list_experiments():
        return jsonify(state.experiments())

    @app.post("/api/experiments")
    def add_experiment():
        try:
            return jsonify(state.save_experiment(request.get_json(silent=True) or {}))
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/train/start")
    def start_train():
        try:
            return jsonify(state.start_training(request.get_json(silent=True) or {}))
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    @app.get("/api/train/status")
    def train_status():
        state.refresh_job_from_disk()
        with state.job_lock:
            return jsonify(state.public_job(state.job))

    @app.post("/api/train/stop")
    def stop_train():
        with state.job_lock:
            if not state.job or state.job["status"] != "running":
                return jsonify({"error": "当前没有正在运行的训练任务"}), 409
            state.job["stop_event"].set()
        return jsonify({"ok": True})

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gemini 2 + YOLOv11 实时测试与 Fine-tune 网页")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址，局域网访问时使用 0.0.0.0")
    parser.add_argument("--port", type=int, default=8080, help="网页端口，不能使用 8000")
    parser.add_argument(
        "--source",
        choices=["auto", "ros2", "gemini", "orbbec", "opencv"],
        default="auto",
        help="auto 优先使用 WSL ROS2 RGB-D bridge；ros2 强制 RGB-D；gemini 强制 Windows Gemini 2 RGB UVC；opencv 才按编号打开普通摄像头",
    )
    parser.add_argument("--camera-index", type=int, default=0, help="OpenCV 回退摄像头编号")
    parser.add_argument("--ros2-bridge-url", default="http://127.0.0.1:8765", help="WSL ROS2 Gemini 2 bridge 地址")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO 实时推理尺寸，例如 640 或 1024")
    parser.add_argument("--grid-rows", type=int, default=1, help="深度后处理视图的格子行数")
    parser.add_argument("--grid-cols", type=int, default=3, help="深度后处理视图的格子列数")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.port == 8000:
        raise SystemExit("不能使用 8000 端口，请使用 8080 等其他端口")
    if not 1 <= args.port <= 65535:
        raise SystemExit("端口必须在 1 到 65535 之间")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.imgsz < 32:
        raise SystemExit("imgsz 必须不小于 32")
    state = LabState(
        CameraManager(args.source, args.camera_index, args.ros2_bridge_url),
        args.imgsz,
        args.grid_rows,
        args.grid_cols,
    )
    app = make_app(state, args.port)
    LOG.info("打开 http://127.0.0.1:%d", args.port)
    try:
        app.run(host=args.host, port=args.port, threaded=True, debug=False, use_reloader=False)
    finally:
        state.stop()


if __name__ == "__main__":
    main()
