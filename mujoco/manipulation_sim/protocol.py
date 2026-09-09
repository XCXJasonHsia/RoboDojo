"""Messages shared by environment clients and policy servers."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np


OBSERVATION_FIELDS = frozenset({
    "time", "qpos", "camera.color", "camera.depth", "objects",
})


def validate_observation_fields(fields) -> frozenset[str]:
    """Validate and freeze the observation fields requested by a policy."""
    result = frozenset(fields)
    unknown = result - OBSERVATION_FIELDS
    if unknown:
        raise ValueError(f"unknown observation fields: {sorted(unknown)}")
    return result


@dataclass(frozen=True)
class RobotSpec:
    actuator_names: tuple[str, ...]
    initial_control: np.ndarray
    control_lower: np.ndarray
    control_upper: np.ndarray
    timestep: float
    time_scale: float


@dataclass(frozen=True)
class Observation:
    """Only requested fields are populated; all other fields are ``None``."""

    time: float | None = None
    qpos: np.ndarray | None = None
    camera_color: np.ndarray | None = None
    camera_depth: np.ndarray | None = None
    objects: tuple["DetectedObject", ...] | None = None

    @property
    def video_frame(self) -> np.ndarray | None:
        """Compatibility alias for the former RGB field."""
        return self.camera_color


@dataclass(frozen=True)
class Action:
    control: np.ndarray
    label: str = ""
    duration: float = 0.0
    hold: float = 0.0
    active_joints: tuple[str, ...] = ()


@dataclass(frozen=True)
class DetectedObject:
    """Policy-facing object location expressed in the robot base frame."""

    class_name: str
    confidence: float
    center_pixel: tuple[int, int]
    position_baselink: np.ndarray
    depth_m: float


@dataclass(frozen=True)
class StepResult:
    observation: Observation
    tracking_error: float
    done: bool
    info: dict[str, Any] = field(default_factory=dict)
