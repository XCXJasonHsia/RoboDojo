"""Real robot environment with the same protocol as the MuJoCo environment."""

from __future__ import annotations

import json
import struct
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import yaml

from manipulation_sim.config import RunConfig
from manipulation_sim.protocol import Action, Observation, RobotSpec, StepResult, validate_observation_fields


class CommandAdapter(Protocol):
    def start(self) -> None: ...
    def send(self, names: tuple[str, ...], control: np.ndarray, duration: float,
             active_joints: tuple[str, ...] = ()) -> None: ...
    def close(self) -> None: ...


class RosCommandAdapter:
    """Convert policy joint targets to LBot ROS 2 arm and L6 commands."""

    def __init__(self, calibration_path: Path, *, speed: float = 0.15,
                 acceleration: float = 0.15, dry_run: bool = True):
        raw = yaml.safe_load(calibration_path.read_text(encoding="utf-8"))
        self.arms = raw["arms"]
        self.hand = raw["left_hand"]["channels"]
        self.speed, self.acceleration, self.dry_run = speed, acceleration, dry_run
        self.node = None

    def start(self) -> None:
        if self.dry_run:
            return
        try:
            import rclpy
            from lbot_arm_interfaces.srv import MoveJ
            from std_msgs.msg import UInt8MultiArray
        except ImportError as exc:
            raise RuntimeError("real environment requires ROS 2 rclpy, lbot_arm_interfaces and std_msgs") from exc
        self._rclpy, self._MoveJ, self._HandMsg = rclpy, MoveJ, UInt8MultiArray
        if not rclpy.ok():
            rclpy.init()
            self._owns_context = True
        else:
            self._owns_context = False
        self.node = rclpy.create_node("fivefinger_policy_adapter")
        self.arm_clients = {side: self.node.create_client(MoveJ, f"{side}_arm/move_joint") for side in self.arms}
        self.hand_publishers = {"left": self.node.create_publisher(UInt8MultiArray, "left_hand/set_l6_joint", 10)}
        for side, client in self.arm_clients.items():
            if not client.wait_for_service(timeout_sec=10.0):
                raise RuntimeError(f"ROS service unavailable: {side}_arm/move_joint")

    def _arm_values(self, side: str, by_name: dict[str, float]) -> list[float] | None:
        prefix = "arm_left_L" if side == "left" else "arm_right_R"
        joint_names = [f"{prefix}{index}_Joint" for index in range(1, 8)]
        if not all(name in by_name for name in joint_names):
            return None
        config = self.arms[side]
        return [(by_name[name] - zero) / direction for name, zero, direction in
                zip(joint_names, config["zero"], config["direction"])]

    def _hand_values(self, by_name: dict[str, float]) -> list[int] | None:
        if not all(channel["joint"] in by_name for channel in self.hand):
            return None
        result = []
        for channel in self.hand:
            low, high = channel["angle_range"]
            input_low, input_high = channel["input_range"]
            ratio = np.clip((by_name[channel["joint"]] - low) / (high - low), 0.0, 1.0)
            result.append(int(round(input_low + ratio * (input_high - input_low))))
        return result

    def send(self, names: tuple[str, ...], control: np.ndarray, duration: float,
             active_joints: tuple[str, ...] = ()) -> None:
        by_name = dict(zip(names, map(float, control)))
        active = set(active_joints)
        commands = {
            side: self._arm_values(side, by_name)
            if any(name.startswith(f"arm_{side}_") for name in active) else None
            for side in self.arms
        }
        hand = self._hand_values(by_name) if any(name.startswith("hand_left_") for name in active) else None
        if self.dry_run:
            print(f"ROS dry-run duration={duration:.3f}s arms={commands} left_hand={hand}", flush=True)
            return
        for side, values in commands.items():
            if values is None:
                continue
            request = self._MoveJ.Request()
            request.joints = values
            request.speed = self.speed
            request.acce = self.acceleration
            request.block = True
            future = self.arm_clients[side].call_async(request)
            self._rclpy.spin_until_future_complete(self.node, future)
            if not future.result() or not future.result().success:
                raise RuntimeError(f"{side} arm MOVEJ failed")
        if hand is not None:
            message = self._HandMsg()
            message.data = hand
            self.hand_publishers["left"].publish(message)
            self._rclpy.spin_once(self.node, timeout_sec=0.05)

    def close(self) -> None:
        if self.node is not None:
            self.node.destroy_node()
            if self._owns_context and self._rclpy.ok():
                self._rclpy.shutdown()
            self.node = None


class Ros2BridgeCamera:
    """Read aligned RGB-D from the existing Gemini ROS2 HTTP bridge."""

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        with urllib.request.urlopen(f"{self.base_url}/frame", timeout=3.0) as response:
            payload = response.read()
        header_size = struct.calcsize("<4s6I")
        magic, jpeg_size, depth_size, width, height, depth_width, depth_height = struct.unpack(
            "<4s6I", payload[:header_size])
        if magic != b"G2F1" or len(payload) != header_size + jpeg_size + depth_size:
            raise RuntimeError("invalid Gemini2 bridge frame")
        color = cv2.imdecode(np.frombuffer(payload[header_size:header_size + jpeg_size], np.uint8), cv2.IMREAD_COLOR)
        depth = np.frombuffer(zlib.decompress(payload[header_size + jpeg_size:]), dtype="<f4").reshape(depth_height, depth_width)
        if color is None:
            raise RuntimeError("Gemini2 bridge JPEG decode failed")
        if depth.shape != color.shape[:2]:
            depth = cv2.resize(depth, (color.shape[1], color.shape[0]), interpolation=cv2.INTER_NEAREST)
        return color, depth / 1000.0


class RealWorldEnv:
    """Policy environment backed by ROS commands and a real RGB-D camera."""

    def __init__(self, model, config: RunConfig, adapter: CommandAdapter | None = None, camera=None):
        joint_ids = model.actuator_trnid[:, 0]
        addresses = model.jnt_qposadr[joint_ids]
        names = tuple(model.joint(int(joint)).name for joint in joint_ids)
        initial = model.qpos0[addresses].copy()
        self.spec = RobotSpec(names, initial, model.actuator_ctrlrange[:, 0].copy(),
                              model.actuator_ctrlrange[:, 1].copy(), config.timestep, config.time_scale)
        arguments = config.environment.arguments
        active_sides = arguments.get("active_sides", ["left"])
        if not isinstance(active_sides, list) or not active_sides or not set(active_sides) <= {"left", "right"}:
            raise ValueError("environment.arguments.active_sides must contain left and/or right")
        self.active_sides = frozenset(active_sides)
        calibration = Path(arguments.get("robot_calibration", "flows_from_lbot/robot_calibration.yaml"))
        if not calibration.is_absolute():
            calibration = Path(__file__).resolve().parents[1] / calibration
        self.adapter = adapter or RosCommandAdapter(
            calibration, speed=float(arguments.get("speed", 0.15)),
            acceleration=float(arguments.get("acceleration", 0.15)),
            dry_run=bool(arguments.get("dry_run", True)),
        )
        self.camera = camera or Ros2BridgeCamera(str(arguments.get("camera_bridge_url", "http://127.0.0.1:8765")))
        self.observation_fields = frozenset({"time", "qpos"})
        self._qpos = initial
        self._time = 0.0
        self.paused = False
        self.running = True

    def request_observations(self, fields) -> None:
        self.observation_fields = validate_observation_fields(fields)

    def __enter__(self):
        self.adapter.start()
        return self

    def __exit__(self, *args):
        self.adapter.close()

    def observe(self) -> Observation:
        color = depth = None
        if self.observation_fields & {"camera.color", "camera.depth"}:
            color, depth = self.camera.read()
        return Observation(
            time=self._time if "time" in self.observation_fields else None,
            qpos=self._qpos.copy() if "qpos" in self.observation_fields else None,
            camera_color=color if "camera.color" in self.observation_fields else None,
            camera_depth=depth if "camera.depth" in self.observation_fields else None,
        )

    def step(self, action: Action) -> StepResult:
        control = np.asarray(action.control, dtype=float)
        if control.shape != self._qpos.shape or not np.all(np.isfinite(control)):
            raise ValueError(f"policy control must have shape {self._qpos.shape} and be finite")
        if np.any(control < self.spec.control_lower) or np.any(control > self.spec.control_upper):
            raise ValueError("policy control is outside robot limits")
        active_joints = tuple(
            name for name in action.active_joints
            if any(name.startswith((f"arm_{side}_", f"hand_{side}_")) for side in self.active_sides)
        )
        self.adapter.send(self.spec.actuator_names, control, action.duration, active_joints)
        if action.hold > 0:
            time.sleep(action.hold)
        self._qpos = control.copy()
        self._time += action.duration + action.hold
        return StepResult(self.observe(), 0.0, False, {"action_label": action.label, "environment": "real"})

    def idle(self) -> None:
        time.sleep(0.05)
