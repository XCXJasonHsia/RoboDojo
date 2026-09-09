"""MuJoCo environment client implementing one action per simulation step."""

from contextlib import nullcontext
import time

import mujoco
import numpy as np

from manipulation_sim.camera import CameraView
from manipulation_sim.config import RunConfig
from manipulation_sim.protocol import (
    Action, Observation, RobotSpec, StepResult, validate_observation_fields,
)

class EnvClient:
    def __init__(self, model, config: RunConfig):
        integrators = {
            name.removeprefix("mjINT_"): value
            for name, value in vars(mujoco.mjtIntegrator).items() if name.startswith("mjINT_")
        }
        if config.integrator not in integrators:
            raise ValueError(f"unknown integrator {config.integrator!r}; choose from {sorted(integrators)}")
        model.opt.timestep, model.opt.integrator = config.timestep, integrators[config.integrator]
        self.model, self.config = model, config
        self.data = mujoco.MjData(model)
        mujoco.mj_forward(model, self.data)
        joint_ids = model.actuator_trnid[:, 0]
        self.addresses = model.jnt_qposadr[joint_ids]
        names = tuple(model.joint(int(joint)).name for joint in joint_ids)
        lower, upper = model.actuator_ctrlrange[:, 0].copy(), model.actuator_ctrlrange[:, 1].copy()
        thumb = names.index("hand_left_lh_thumb_cmc_pitch") if "hand_left_lh_thumb_cmc_pitch" in names else None
        if thumb is not None:
            upper[thumb] = min(upper[thumb], 1.08 / 2.29)
        initial = self.data.qpos[self.addresses].copy()
        self.data.ctrl[:] = initial
        self.spec = RobotSpec(names, initial, lower, upper, config.timestep, config.time_scale)
        self.camera = CameraView(model, config.camera) if config.camera.enabled else None
        self.display = None
        self.paused = False
        self.observation_fields = frozenset({"time", "qpos", "camera.color"})
        self._last_color = None
        self._last_depth = None
        self._next_viewer_frame = 0.0
        self._camera_running = True
        self._done = False
        self.EPI = 0.0001

    def request_observations(self, fields) -> None:
        """Configure which fields are collected and returned to the policy."""
        fields = validate_observation_fields(fields)
        camera_fields = fields & {"camera.color", "camera.depth"}
        if camera_fields and self.camera is None:
            raise ValueError(
                f"policy requests {sorted(camera_fields)}, but camera.enabled is false")
        self.observation_fields = fields

    def __enter__(self):
        context = nullcontext(None)
        if not self.config.headless:
            from mujoco import viewer
            context = viewer.launch_passive(self.model, self.data, key_callback=self._on_key)
        self._display_context = context
        self.display = context.__enter__()
        if self.display is not None:
            base_pos = self.data.xpos[self.model.body("base_base_link").id]

            with self.display.lock():
                self.display.cam.lookat[:] = base_pos + np.array([0.0, 0.0, 0.5])
                self.display.cam.distance = 2.5
                self.display.cam.azimuth = 90
                self.display.cam.elevation = -15

        self._capture_frame(force=True)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return self._display_context.__exit__(exc_type, exc_value, traceback)
        finally:
            if self.camera is not None:
                self.camera.close()

    def _on_key(self, key):
        if key == 32:
            self.paused = not self.paused

    def _capture_frame(self, force=False):
        # Camera display is controlled solely by camera.enabled.  Observation
        # fields only determine which cached images are exposed to the policy.
        if self.camera is not None:
            images = self.camera.capture(
                self.data, color=True, depth=True, force=force)
            if images is not None:
                color_image, depth_image = images
                self._last_color = color_image
                self._last_depth = depth_image
                self._camera_running = self.camera.show(color_image, depth_image)

    def _is_success(self) -> bool:
        """Each named nut's center must be inside its near-to-far compartment."""
        scene = self.config.scene
        if scene.type != "task_1":
            return False
        table_x, table_y, _ = scene.table_position
        length, width, height = scene.bin_size
        wall = scene.bin_wall_thickness
        near_x = table_x - 0.25
        bin_y = table_y + scene.bin_center_y
        compartment = length / 3
        for index, nut_name in enumerate(scene.success_order):
            position = self.data.xpos[self.model.body(nut_name).id]
            x_low = near_x + index * compartment + wall
            x_high = near_x + (index + 1) * compartment - wall
            if not (x_low < position[0] < x_high
                    and abs(position[1] - bin_y) < width / 2 - wall
                    and scene.table_top_z < position[2] < scene.table_top_z + height):
                return False
        return True

    def observe(self) -> Observation:
        requested = self.observation_fields
        return Observation(
            time=self.data.time if "time" in requested else None,
            qpos=self.data.qpos[self.addresses].copy() if "qpos" in requested else None,
            camera_color=(self._last_color.copy()
                          if "camera.color" in requested and self._last_color is not None else None),
            camera_depth=(self._last_depth.copy()
                          if "camera.depth" in requested and self._last_depth is not None else None),
        )

    @property
    def running(self) -> bool:
        return self._camera_running and (self.display is None or self.display.is_running())

    def idle(self) -> None:
        if self.display is not None:
            self.display.sync()
        self._capture_frame(force=True)
        time.sleep(self.config.timestep)

    def step(self, action: Action) -> StepResult:
        started = time.perf_counter()
        control = np.asarray(action.control, dtype=float)
        if control.shape != self.data.ctrl.shape or not np.all(np.isfinite(control)):
            raise ValueError(f"policy control must have shape {self.data.ctrl.shape} and be finite")
        outside = (control < self.spec.control_lower - self.EPI) | (control > self.spec.control_upper + self.EPI)
        if np.any(outside):
            index = int(np.flatnonzero(outside)[0])
            raise ValueError(
                f"policy control {self.spec.actuator_names[index]}={control[index]} outside "
                f"[{self.spec.control_lower[index]}, {self.spec.control_upper[index]}]")
        start_control = self.data.ctrl.copy()
        duration = max(float(action.duration), self.config.timestep)
        start_time = self.data.time
        end_time = start_time + duration + max(0.0, float(action.hold))
        while self.data.time < end_time:
            elapsed = self.data.time - start_time
            value = np.clip(elapsed / duration, 0.0, 1.0)
            weight = value**3 * (10.0 - 15.0 * value + 6.0 * value**2)
            self.data.ctrl[:] = start_control + weight * (control - start_control)
            mujoco.mj_step(self.model, self.data)
            if not np.all(np.isfinite(self.data.qpos)):
                raise RuntimeError("simulation became unstable")
            if np.any(self.data.warning.number):
                raise RuntimeError(f"MuJoCo warnings: {self.data.warning.number}")
            self._capture_frame()
            if self.display is not None and self.data.time >= self._next_viewer_frame:
                self.display.sync()
                self._next_viewer_frame = self.data.time + 1.0 / self.config.viewer_fps
            if self.display is not None or self.camera is not None:
                time.sleep(max(0.0, self.config.timestep - (time.perf_counter() - started)))
                started = time.perf_counter()
        self.data.ctrl[:] = control
        error = float(np.max(np.abs(self.data.qpos[self.addresses] - self.data.ctrl)))
        self._done = self._done or self._is_success()
        observation = self.observe()
        return StepResult(observation, error, self._done, {"action_label": action.label})
