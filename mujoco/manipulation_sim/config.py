"""Typed loading and validation for simulator configuration files."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _yaml(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as stream:
            value = yaml.safe_load(stream)
    except FileNotFoundError as exc:
        raise ValueError(f"YAML file not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path}: document root must be a mapping")
    return value


def _mapping(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be a mapping")
    return value


def _number(value: Any, where: str, *, positive: bool = False,
            nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where} must be a number")
    result = float(value)
    if not np.isfinite(result) or positive and result <= 0 or nonnegative and result < 0:
        qualifier = "positive" if positive else "nonnegative" if nonnegative else "finite"
        raise ValueError(f"{where} must be {qualifier}")
    return result


def _vector(value: Any, where: str, length: int) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{where} must contain {length} numbers")
    return tuple(_number(item, f"{where}[{i}]") for i, item in enumerate(value))


def _path(value: Any, where: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be a nonempty path")
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _boolean(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{where} must be boolean")
    return value


@dataclass(frozen=True)
class MotionStep:
    pose: str
    move: float
    hold: float


@dataclass(frozen=True)
class CameraConfig:
    enabled: bool
    apply_distortion: bool
    fps: float
    name: str
    width: int
    height: int
    matrix: np.ndarray
    distortion: np.ndarray
    rectification: np.ndarray
    optical_position: tuple[float, ...]
    optical_rpy: tuple[float, ...]
    link_to_optical_position: tuple[float, ...]
    link_to_optical_rpy: tuple[float, ...]
    mesh_position: tuple[float, ...]
    sensor_size: tuple[float, ...]


@dataclass(frozen=True)
class PolicyConfig:
    """A policy implementation name and its implementation-specific arguments."""

    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class EnvironmentConfig:
    type: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class VisionConfig:
    enabled: bool
    model: Path | None
    confidence: float
    image_size: int


@dataclass(frozen=True)
class NutConfig:
    name: str
    model: Path
    radius: float


@dataclass(frozen=True)
class GroundConfig:
    position: tuple[float, ...]
    size: tuple[float, ...]
    rgba: tuple[float, ...]


@dataclass(frozen=True)
class SceneConfig:
    name: str
    type: str
    seed: int | None
    ground: GroundConfig | None = None
    table_model: Path | None = None
    table_position: tuple[float, ...] | None = None
    table_top_z: float | None = None
    paper_size: tuple[float, ...] | None = None
    paper_center_y: float | None = None
    frame_size: tuple[float, ...] | None = None
    nuts: tuple[NutConfig, ...] = ()
    object_clearance: float | None = None
    bin_size: tuple[float, ...] | None = None
    bin_center_y: float | None = None
    bin_wall_thickness: float | None = None
    success_order: tuple[str, ...] = ()


@dataclass(frozen=True)
class RunConfig:
    robot: Path
    camera_mesh: Path
    default_nut_half_height: float
    scene: SceneConfig
    headless: bool
    time_scale: float
    timestep: float
    integrator: str
    viewer_fps: float
    camera: CameraConfig
    policy: PolicyConfig
    environment: EnvironmentConfig
    vision: VisionConfig


def _load_positions(path: Path) -> dict[str, dict[str, float]]:
    raw = _mapping(_yaml(path).get("positions"), f"{path}: positions")
    if not raw:
        raise ValueError(f"{path}: positions cannot be empty")
    return {
        str(pose): {str(joint): _number(angle, f"{path}: {pose}.{joint}")
                    for joint, angle in _mapping(joints, f"{path}: positions.{pose}").items()}
        for pose, joints in raw.items()
    }


def _load_flow(path: Path) -> tuple[tuple[MotionStep, ...], Path]:
    document = _yaml(path)
    positions_path = _path(document.get("positions"), f"{path}: positions")
    steps = document.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError(f"{path}: steps must be a nonempty list")
    parsed = []
    for index, value in enumerate(steps):
        step = _mapping(value, f"{path}: steps[{index}]")
        pose = step.get("pose")
        if not isinstance(pose, str) or not pose:
            raise ValueError(f"{path}: steps[{index}].pose must be a name")
        parsed.append(MotionStep(
            pose, _number(step.get("move"), f"steps[{index}].move", positive=True),
            _number(step.get("hold", 0), f"steps[{index}].hold", nonnegative=True)))
    return tuple(parsed), positions_path


def _camera(raw: dict[str, Any]) -> CameraConfig:
    calibration = _mapping(raw.get("calibration"), "camera.calibration")
    mounting = _mapping(raw.get("mounting"), "camera.mounting")
    matrix = np.asarray(calibration.get("matrix"), dtype=float)
    rectification = np.asarray(calibration.get("rectification"), dtype=float)
    distortion = np.asarray(calibration.get("distortion"), dtype=float)
    if matrix.shape != (3, 3) or rectification.shape != (3, 3):
        raise ValueError("camera calibration matrices must be 3x3")
    if distortion.ndim != 1 or not all(np.all(np.isfinite(x)) for x in (matrix, rectification, distortion)):
        raise ValueError("camera calibration values must be finite")
    width, height = raw.get("width"), raw.get("height")
    if any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in (width, height)):
        raise ValueError("camera width and height must be positive integers")
    return CameraConfig(
        _boolean(raw.get("enabled"), "camera.enabled"),
        _boolean(raw.get("apply_distortion"), "camera.apply_distortion"),
        _number(raw.get("fps"), "camera.fps", positive=True), str(raw.get("name")),
        width, height, matrix, distortion, rectification,
        _vector(mounting.get("optical_position"), "camera.mounting.optical_position", 3),
        _vector(mounting.get("optical_rpy"), "camera.mounting.optical_rpy", 3),
        _vector(mounting.get("link_to_optical_position"), "camera.mounting.link_to_optical_position", 3),
        _vector(mounting.get("link_to_optical_rpy"), "camera.mounting.link_to_optical_rpy", 3),
        _vector(mounting.get("mesh_position"), "camera.mounting.mesh_position", 3),
        _vector(calibration.get("sensor_size"), "camera.calibration.sensor_size", 2))


def _scene(path: Path) -> SceneConfig:
    raw = _yaml(path)
    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{path}: name must be a nonempty name")
    seed = raw.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError(f"{path}: seed must be an integer or null")
    scene_type = raw.get("type", "task_1")
    if scene_type == "robot_ground":
        ground = _mapping(raw.get("ground"), f"{path}: ground")
        size = _vector(ground.get("size"), f"{path}: ground.size", 3)
        if any(value <= 0 for value in size):
            raise ValueError(f"{path}: ground.size values must be positive")
        rgba = _vector(ground.get("rgba"), f"{path}: ground.rgba", 4)
        if any(value < 0 or value > 1 for value in rgba):
            raise ValueError(f"{path}: ground.rgba values must be between 0 and 1")
        return SceneConfig(
            name=name,
            type=scene_type,
            seed=seed,
            ground=GroundConfig(
                _vector(ground.get("position"), f"{path}: ground.position", 3),
                size,
                rgba,
            ),
        )
    if scene_type != "task_1":
        raise ValueError(f"{path}: unsupported scene type {scene_type!r}")
    table = _mapping(raw.get("table"), f"{path}: table")
    paper = _mapping(raw.get("paper"), f"{path}: paper")
    bin_raw = _mapping(raw.get("sorting_bin"), f"{path}: sorting_bin")
    nut_values = raw.get("nuts")
    if not isinstance(nut_values, list) or not nut_values:
        raise ValueError(f"{path}: nuts must be a nonempty list")
    nuts = []
    for index, value in enumerate(nut_values):
        item = _mapping(value, f"{path}: nuts[{index}]")
        nut_name = item.get("name")
        if not isinstance(nut_name, str) or not nut_name.strip():
            raise ValueError(f"{path}: nuts[{index}].name must be a nonempty name")
        nuts.append(NutConfig(
            nut_name, _path(item.get("model"), f"{path}: nuts[{index}].model"),
            _number(item.get("radius"), f"{path}: nuts[{index}].radius", positive=True)))
    if len({nut.name for nut in nuts}) != len(nuts):
        raise ValueError(f"{path}: nut names must be unique")
    success = _mapping(raw.get("success"), f"{path}: success")
    order = success.get("near_to_far")
    if not isinstance(order, list) or not all(isinstance(x, str) for x in order):
        raise ValueError(f"{path}: success.near_to_far must be a list of nut names")
    order_tuple = tuple(order)
    if len(order_tuple) != 3 or set(order_tuple) != {nut.name for nut in nuts}:
        raise ValueError(f"{path}: success.near_to_far must name all three nuts exactly once")
    return SceneConfig(
        name=name, type=scene_type, seed=seed,
        table_model=_path(table.get("model"), f"{path}: table.model"),
        table_position=_vector(table.get("position"), f"{path}: table.position", 3),
        table_top_z=_number(table.get("top_z"), f"{path}: table.top_z"),
        paper_size=_vector(paper.get("size"), f"{path}: paper.size", 2),
        paper_center_y=_number(paper.get("center_y"), f"{path}: paper.center_y"),
        frame_size=_vector(paper.get("frame_size"), f"{path}: paper.frame_size", 2),
        nuts=tuple(nuts),
        object_clearance=_number(raw.get("object_clearance"), f"{path}: object_clearance", nonnegative=True),
        bin_size=_vector(bin_raw.get("size"), f"{path}: sorting_bin.size", 3),
        bin_center_y=_number(bin_raw.get("center_y"), f"{path}: sorting_bin.center_y"),
        bin_wall_thickness=_number(bin_raw.get("wall_thickness"), f"{path}: sorting_bin.wall_thickness", positive=True),
        success_order=order_tuple)


def load_run_config(path: Path) -> RunConfig:
    """Load one complete run configuration; referenced paths are project-relative."""
    raw = _yaml(path.expanduser().resolve())
    model = _mapping(raw.get("model"), "model")
    scene_path = _path(raw.get("scene_config"), "scene_config")
    scene = _scene(scene_path)
    simulation = _mapping(raw.get("simulation"), "simulation")
    display = _mapping(raw.get("display"), "display")
    policy_raw = _mapping(raw.get("policy"), "policy")
    policy_name = policy_raw.get("name")
    if not isinstance(policy_name, str) or not policy_name.strip():
        raise ValueError("policy.name must be a nonempty name")
    arguments = dict(_mapping(policy_raw.get("arguments", {}), "policy.arguments"))
    # Paths are resolved while loading instead of being interpreted by policies.
    if policy_name in {"smooth_joint_flow", "vision_joint_flow"}:
        flow_path = _path(arguments.get("flow"), "policy.arguments.flow")
        flow, positions_path = _load_flow(flow_path)
        positions = _load_positions(positions_path)
        missing = sorted({step.pose for step in flow} - positions.keys())
        if missing:
            raise ValueError(f"flow references undefined positions: {', '.join(missing)}")
        arguments = {"flow": flow, "positions": positions}
    headless = display.get("headless")
    if not isinstance(headless, bool):
        raise ValueError("display.headless must be boolean")
    environment_raw = _mapping(raw.get("environment", {"type": "mujoco"}), "environment")
    environment_type = environment_raw.get("type", "mujoco")
    if environment_type not in {"mujoco", "real"}:
        raise ValueError("environment.type must be 'mujoco' or 'real'")
    vision_raw = _mapping(raw.get("vision", {"enabled": False}), "vision")
    vision_enabled = _boolean(vision_raw.get("enabled", False), "vision.enabled")
    vision_model_raw = vision_raw.get("model")
    vision_model = _path(vision_model_raw, "vision.model") if vision_model_raw is not None else None
    if vision_enabled and vision_model is None:
        raise ValueError("vision.model is required when vision.enabled is true")
    image_size = vision_raw.get("image_size", 640)
    if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size < 32:
        raise ValueError("vision.image_size must be an integer >= 32")
    confidence = _number(vision_raw.get("confidence", 0.25), "vision.confidence", positive=True)
    if confidence > 1:
        raise ValueError("vision.confidence must be <= 1")
    return RunConfig(
        _path(model.get("robot"), "model.robot"), _path(model.get("camera_mesh"), "model.camera_mesh"),
        _number(model.get("default_nut_half_height"), "model.default_nut_half_height", positive=True), scene,
        headless, _number(simulation.get("time_scale"), "simulation.time_scale", positive=True),
        _number(simulation.get("timestep"), "simulation.timestep", positive=True),
        str(simulation.get("integrator")),
        _number(display.get("viewer_fps"), "display.viewer_fps", positive=True),
        _camera(_mapping(raw.get("camera"), "camera")), PolicyConfig(policy_name, arguments),
        EnvironmentConfig(environment_type, dict(_mapping(environment_raw.get("arguments", {}), "environment.arguments"))),
        VisionConfig(vision_enabled, vision_model, confidence, image_size))
