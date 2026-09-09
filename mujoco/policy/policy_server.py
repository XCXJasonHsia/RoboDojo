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
    """Play named joint poses with quintic smoothstep interpolation."""

    observation_fields = frozenset({"time", "qpos"})

    def __init__(self, spec: RobotSpec, arguments: dict[str, Any]):
        self.spec = spec
        self.flow: tuple[MotionStep, ...] = arguments["flow"]
        self.positions: dict[str, dict[str, float]] = arguments["positions"]
        self._targets = self._validate_targets()
        self._index = 0
        self._start_time = 0.0
        self._start = spec.initial_control.copy()
        self._announced = -1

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
        self._start_time = observation.time
        self._start = self.spec.initial_control.copy()
        self._announced = -1

    def act(self, observation: Observation) -> Action | None:
        assert observation.time is not None
        while self._index < len(self.flow):
            step = self.flow[self._index]
            move, hold = step.move * self.spec.time_scale, step.hold * self.spec.time_scale
            elapsed = observation.time - self._start_time
            if elapsed < move + hold:
                value = np.clip(elapsed / move, 0.0, 1.0)
                weight = value**3 * (10.0 - 15.0 * value + 6.0 * value**2)
                control = self._start + weight * (self._targets[self._index] - self._start)
                label = step.pose if self._announced != self._index else ""
                self._announced = self._index
                return Action(control, label)
            self._start = self._targets[self._index]
            self._start_time += move + hold
            self._index += 1
        return None


register_policy("smooth_joint_flow", SmoothJointFlowPolicy)


class PolicyServer:
    def __init__(self, config: PolicyConfig, spec: RobotSpec):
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

    def reset(self, observation: Observation) -> None:
        self.policy.reset(observation)

    def act(self, result: Observation | StepResult) -> Action | None:
        if isinstance(result, StepResult) and result.done:
            return None
        observation = result.observation if isinstance(result, StepResult) else result
        return self.policy.act(observation)
