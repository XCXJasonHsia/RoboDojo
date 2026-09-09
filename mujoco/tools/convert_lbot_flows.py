#!/usr/bin/env python3
"""Convert LBot flow exports using explicit robot calibration and gestures."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "flows_from_lbot"
DEFAULT_OUTPUT = PROJECT_ROOT / "flows"
DEFAULT_CALIBRATION = DEFAULT_INPUT / "robot_calibration.yaml"
DEFAULT_GESTURES = DEFAULT_INPUT / "left_hand_gestures.yaml"


class ConversionError(ValueError):
    """Raised when an input cannot be converted without guessing."""


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConversionError(f"cannot read {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ConversionError(f"{path}: document root must be a mapping")
    return value


def _finite(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConversionError(f"{where} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ConversionError(f"{where} must be finite")
    return result


def _vector(value: Any, length: int, where: str) -> list[float]:
    if not isinstance(value, list) or len(value) != length:
        raise ConversionError(f"{where} must contain {length} numbers")
    return [_finite(item, f"{where}[{index}]") for index, item in enumerate(value)]


def _execution_order(program: dict[str, Any], source: Path) -> list[dict[str, Any]]:
    nodes, edges = program.get("nodes"), program.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise ConversionError(f"{source}: program.nodes and program.edges must be lists")
    by_id = {node.get("id"): node for node in nodes if isinstance(node, dict)}
    starts = [node for node in by_id.values() if node.get("type") == "start"]
    if len(starts) != 1:
        raise ConversionError(f"{source}: expected exactly one start node, found {len(starts)}")
    outgoing: dict[str, list[str]] = {}
    incoming: dict[str, list[str]] = {}
    for edge in edges:
        if isinstance(edge, dict):
            start, end = edge.get("sourceCell"), edge.get("targetCell")
            if isinstance(start, str) and isinstance(end, str):
                outgoing.setdefault(start, []).append(end)
                incoming.setdefault(end, []).append(start)
    ordered, seen = [], set()
    node_id = starts[0]["id"]
    while node_id is not None:
        if node_id in seen:
            raise ConversionError(f"{source}: cycle detected at node {node_id}")
        seen.add(node_id)
        if node_id not in by_id:
            raise ConversionError(f"{source}: edge references unknown node {node_id}")
        ordered.append(by_id[node_id])
        next_ids = outgoing.get(node_id, [])
        if len(next_ids) > 1:
            raise ConversionError(f"{source}: branching at {node_id} is not a linear flow")
        node_id = next_ids[0] if next_ids else None
    unreachable = set(by_id) - seen
    if unreachable:
        print(
            f"warning: {source}: ignoring {len(unreachable)} unreachable node(s) "
            "not connected to the start execution path:",
            file=sys.stderr,
        )
        for unreachable_id in sorted(unreachable):
            node = by_id[unreachable_id]
            data = node.get("data") if isinstance(node.get("data"), dict) else {}
            details = [f"type={node.get('type')!r}"]
            for field in ("device", "motionType", "position", "gestureNumber", "remark"):
                if field in data:
                    details.append(f"{field}={data[field]!r}")
            details.append(f"predecessors={incoming.get(unreachable_id, [])!r}")
            details.append(f"successors={outgoing.get(unreachable_id, [])!r}")
            print(f"  - {unreachable_id}: {', '.join(details)}", file=sys.stderr)
    return ordered


def _load_calibration(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    raw = _read_yaml(path)
    arms, hand = raw.get("arms"), raw.get("left_hand")
    if not isinstance(arms, dict) or not isinstance(hand, dict):
        raise ConversionError(f"{path}: arms and left_hand must be mappings")
    parsed_arms: dict[str, dict[str, Any]] = {}
    for device, side in (("left", "L"), ("right", "R")):
        item = arms.get(device)
        if not isinstance(item, dict):
            raise ConversionError(f"{path}: arms.{device} must be a mapping")
        zero = _vector(item.get("zero"), 7, f"{path}: arms.{device}.zero")
        direction = _vector(item.get("direction", [1] * 7), 7,
                            f"{path}: arms.{device}.direction")
        if any(value not in (-1.0, 1.0) for value in direction):
            raise ConversionError(f"{path}: arms.{device}.direction values must be +1 or -1")
        limits = item.get("limits")
        if not isinstance(limits, list) or len(limits) != 7:
            raise ConversionError(f"{path}: arms.{device}.limits must contain 7 ranges")
        parsed_limits = []
        for index, bounds in enumerate(limits):
            pair = _vector(bounds, 2, f"{path}: arms.{device}.limits[{index}]")
            if pair[0] >= pair[1]:
                raise ConversionError(f"{path}: invalid limit for arms.{device} J{index + 1}")
            parsed_limits.append(pair)
        prefix = "arm_left" if device == "left" else "arm_right"
        parsed_arms[device] = {
            "names": [f"{prefix}_{side}{index}_Joint" for index in range(1, 8)],
            "zero": zero, "direction": direction, "limits": parsed_limits,
        }
    channels = hand.get("channels")
    if not isinstance(channels, list) or len(channels) != 6:
        raise ConversionError(f"{path}: left_hand.channels must contain 6 entries")
    parsed_channels = []
    for index, channel in enumerate(channels):
        if not isinstance(channel, dict) or not isinstance(channel.get("joint"), str):
            raise ConversionError(f"{path}: left_hand.channels[{index}] is invalid")
        input_range = _vector(channel.get("input_range"), 2,
                              f"{path}: left_hand.channels[{index}].input_range")
        angle_range = _vector(channel.get("angle_range"), 2,
                              f"{path}: left_hand.channels[{index}].angle_range")
        if input_range[0] >= input_range[1] or angle_range[0] >= angle_range[1]:
            raise ConversionError(f"{path}: left_hand.channels[{index}] has an invalid range")
        parsed_channels.append({"joint": channel["joint"],
                                "input_range": input_range, "angle_range": angle_range})
    return parsed_arms, {"channels": parsed_channels}


def _load_gestures(path: Path) -> dict[int, list[float]]:
    raw = _read_yaml(path).get("gestures")
    if not isinstance(raw, dict) or not raw:
        raise ConversionError(f"{path}: gestures must be a nonempty mapping")
    result = {}
    for key, value in raw.items():
        try:
            number = int(key)
        except (TypeError, ValueError) as exc:
            raise ConversionError(f"{path}: invalid gesture number {key!r}") from exc
        values = _vector(value, 6, f"{path}: gestures.{key}")
        if any(not item.is_integer() for item in values):
            raise ConversionError(f"{path}: gestures.{key} values must be uint8 integers")
        result[number] = values
    return result


def _hand_angles(values: list[float], hand: dict[str, Any], where: str) -> dict[str, float]:
    result = {}
    for value, channel in zip(values, hand["channels"]):
        input_low, input_high = channel["input_range"]
        angle_low, angle_high = channel["angle_range"]
        if not input_low <= value <= input_high:
            raise ConversionError(f"{where}: {value} outside [{input_low}, {input_high}]")
        ratio = (value - input_low) / (input_high - input_low)
        result[channel["joint"]] = round(angle_low + ratio * (angle_high - angle_low), 12)
    return result


def _atomic_yaml(path: Path, comment: str, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = comment + yaml.safe_dump(value, sort_keys=False, allow_unicode=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent, text=True)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(content)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def convert(source: Path, output_dir: Path, calibration_path: Path,
            gestures_path: Path, hand_move_seconds: float) -> tuple[Path, Path]:
    try:
        document = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConversionError(f"cannot read {source}: {exc}") from exc
    if document.get("format") != "lbot-flow-backup":
        raise ConversionError(f"{source}: not an lbot-flow-backup document")
    program = document.get("program")
    if not isinstance(program, dict):
        raise ConversionError(f"{source}: program must be an object")
    arms, hand = _load_calibration(calibration_path)
    gestures = _load_gestures(gestures_path)
    current: dict[str, float] = {}
    for arm in arms.values():
        current.update(zip(arm["names"], arm["zero"]))
    for channel in hand["channels"]:
        current[channel["joint"]] = channel["angle_range"][0]
    positions: dict[str, dict[str, float]] = {}
    steps: list[dict[str, float | str]] = []

    def append_pose(move: float) -> None:
        pose = f"pose_{len(steps) + 1:03d}"
        positions[pose] = current.copy()
        steps.append({"pose": pose, "move": float(move), "hold": 0.0})

    for node in _execution_order(program, source):
        node_type, data = node.get("type"), node.get("data", {})
        where = f"{source}: node {node.get('id')}"
        if not isinstance(data, dict):
            raise ConversionError(f"{where} has invalid data")
        if node_type in {"start", "end"}:
            continue
        if node_type == "wait":
            wait = _finite(data.get("waitTime"), f"{where}.waitTime")
            if wait < 0:
                raise ConversionError(f"{where}.waitTime must be nonnegative")
            if not steps:
                raise ConversionError(f"{where}: wait before the first action is unsupported")
            steps[-1]["hold"] = float(steps[-1]["hold"]) + wait
            continue
        if node_type == "dexterous_hand":
            if data.get("device") != "left":
                raise ConversionError(f"{where}: only left-hand gestures are configured")
            number = data.get("gestureNumber")
            if isinstance(number, bool) or not isinstance(number, int) or number not in gestures:
                raise ConversionError(f"{where}: undefined gesture number {number!r}")
            current.update(_hand_angles(gestures[number], hand, f"{where}.gestureNumber {number}"))
            append_pose(hand_move_seconds)
            continue
        if node_type != "motion" or data.get("motionType") != "MOVEJ":
            raise ConversionError(f"{where}: unsupported node type or motion type")
        device = data.get("device")
        if device not in arms:
            raise ConversionError(f"{where}: invalid arm {device!r}")
        offsets = _vector(data.get("position"), 7, f"{where}.position")
        velocity = _finite(data.get("velocity"), f"{where}.velocity")
        if velocity <= 0:
            raise ConversionError(f"{where}.velocity must be positive")
        arm = arms[device]
        targets = [round(zero + direction * offset, 12) for zero, direction, offset in
                   zip(arm["zero"], arm["direction"], offsets)]
        for index, (target, bounds) in enumerate(zip(targets, arm["limits"]), 1):
            if not bounds[0] <= target <= bounds[1]:
                raise ConversionError(f"{where}: {device} J{index} target {target} outside {bounds}")
        duration = round(max(abs(target - current[name])
                             for name, target in zip(arm["names"], targets)) / velocity, 12)
        current.update(zip(arm["names"], targets))
        if duration > 0:
            append_pose(duration)
    if not steps:
        raise ConversionError(f"{source}: no reachable actions found")
    flow_path = output_dir / f"{source.stem}.yaml"
    positions_path = output_dir / "positions" / f"{source.stem}.yaml"
    try:
        positions_reference = positions_path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        positions_reference = positions_path.as_posix()
    _atomic_yaml(positions_path,
                 "# Absolute actuated-joint positions in radians; passive hand joints use MJCF equality.\n",
                 {"positions": positions})
    _atomic_yaml(flow_path,
                 "# Converted from LBot using calibrated zero positions, directions, and gestures.\n",
                 {"positions": positions_reference, "steps": steps})
    return flow_path, positions_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert calibrated LBot JSON flows to YAML.")
    parser.add_argument("inputs", nargs="*", type=Path,
                        help="JSON file(s); defaults to flows_from_lbot/*.json")
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--gestures", type=Path, default=DEFAULT_GESTURES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--hand-move-seconds", type=float, default=2.0)
    args = parser.parse_args()
    if not math.isfinite(args.hand_move_seconds) or args.hand_move_seconds <= 0:
        parser.error("--hand-move-seconds must be positive and finite")
    inputs = args.inputs or sorted(DEFAULT_INPUT.glob("*.json"))
    if not inputs:
        parser.error(f"no JSON files found in {DEFAULT_INPUT}")
    failed = False
    for source in inputs:
        try:
            flow, positions = convert(source.resolve(), args.output_dir.resolve(),
                                      args.calibration.resolve(), args.gestures.resolve(),
                                      args.hand_move_seconds)
            print(f"converted {source} -> {flow}, {positions}")
        except ConversionError as exc:
            print(f"error: {exc}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
