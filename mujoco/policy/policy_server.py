"""Pluggable policies and the policy-facing side of the step protocol."""

from typing import Any, Callable, Protocol

import numpy as np

from manipulation_sim.config import MotionStep, PolicyConfig
from manipulation_sim.protocol import (
    Action, Observation, RobotSpec, StepResult, validate_observation_fields,
)


class Policy(Protocol):
    observation_fields: frozenset[str]
    def reset(self, observation: Observation) -> None: ...
    def act(self, observation: Observation) -> Action | None: ...


PolicyFactory = Callable[[RobotSpec, dict[str, Any]], Policy]
_POLICIES: dict[str, PolicyFactory] = {}


def register_policy(name: str, factory: PolicyFactory) -> None:
    if not name or name in _POLICIES:
        raise ValueError(f"policy already registered or invalid: {name!r}")
    _POLICIES[name] = factory


class SmoothJointFlowPolicy:
    """Emit named joint targets; environments own trajectory execution."""

    observation_fields = frozenset({"time", "qpos"})

    def __init__(self, spec: RobotSpec, arguments: dict[str, Any]):
        self.spec = spec
        self.flow: tuple[MotionStep, ...] = arguments["flow"]
        self.positions: dict[str, dict[str, float]] = arguments["positions"]
        self._targets = self._validate_targets()
        self._index = 0
        self._previous_target = spec.initial_control.copy()

    def _validate_targets(self) -> list[np.ndarray]:
        indices = {name: index for index, name in enumerate(self.spec.actuator_names)}
        targets = []
        for step in self.flow:
            target = self.spec.initial_control.copy()
            for name, angle in self.positions[step.pose].items():
                if name not in indices:
                    raise ValueError(f"unknown or non-actuated joint: {name}")
                index = indices[name]
                if not self.spec.control_lower[index] <= angle <= self.spec.control_upper[index]:
                    raise ValueError(
                        f"{name}: {angle} outside "
                        f"[{self.spec.control_lower[index]}, {self.spec.control_upper[index]}]")
                target[index] = angle
            targets.append(target)
        return targets

    def reset(self, observation: Observation) -> None:
        assert observation.time is not None
        self._index = 0
        self._previous_target = self.spec.initial_control.copy()

    def act(self, observation: Observation) -> Action | None:
        assert observation.time is not None
        if self._index >= len(self.flow):
            return None
        step = self.flow[self._index]
        target = self._targets[self._index].copy()
        active = tuple(
            name for name, before, after in
            zip(self.spec.actuator_names, self._previous_target, target)
            if not np.isclose(before, after, atol=1e-9, rtol=0.0)
        )
        action = Action(
            target,
            step.pose,
            step.move * self.spec.time_scale,
            step.hold * self.spec.time_scale,
            active,
        )
        self._previous_target = target
        self._index += 1
        return action


register_policy("smooth_joint_flow", SmoothJointFlowPolicy)


class VisionJointFlowPolicy(SmoothJointFlowPolicy):
    """Temporary flow policy that also consumes localized visual objects."""

    observation_fields = frozenset({"time", "qpos", "objects"})

    def reset(self, observation: Observation) -> None:
        self.objects = observation.objects or ()
        super().reset(observation)

    def act(self, observation: Observation) -> Action | None:
        self.objects = observation.objects or ()
        return super().act(observation)


register_policy("vision_joint_flow", VisionJointFlowPolicy)


class PolicyServer:
    def __init__(self, config: PolicyConfig, spec: RobotSpec, vision=None):
        try:
            factory = _POLICIES[config.name]
        except KeyError as exc:
            raise ValueError(f"unknown policy {config.name!r}; choose from {sorted(_POLICIES)}") from exc
        self.policy = factory(spec, dict(config.arguments))
        try:
            fields = self.policy.observation_fields
        except AttributeError as exc:
            raise ValueError(
                f"policy {config.name!r} must declare observation_fields") from exc
        self.observation_fields = validate_observation_fields(fields)
        self.vision = vision
        if "objects" in self.observation_fields and vision is None:
            raise ValueError(f"policy {config.name!r} requests objects, but vision is disabled")
        self.environment_observation_fields = self.observation_fields - {"objects"}
        if "objects" in self.observation_fields:
            self.environment_observation_fields |= vision.sensor_fields

    def detect_objects(self, observation: Observation):
        """Public policy-side vision interface; positions are in ``base_link``."""
        if self.vision is None:
            raise RuntimeError("vision is disabled")
        return self.vision.process(observation).objects

    def _process(self, observation: Observation) -> Observation:
        return self.vision.process(observation) if "objects" in self.observation_fields else observation

    def reset(self, observation: Observation) -> None:
        self.policy.reset(self._process(observation))

    def act(self, result: Observation | StepResult) -> Action | None:
        if isinstance(result, StepResult) and result.done:
            return None
        observation = result.observation if isinstance(result, StepResult) else result
        return self.policy.act(self._process(observation))
