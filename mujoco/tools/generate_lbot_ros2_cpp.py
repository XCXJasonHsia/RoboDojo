#!/usr/bin/env python3
"""Generate a ROS 2 C++ flow runner from an LBot flow backup.

Arm MOVEJ values are emitted exactly as exported by LBot (offset from the
controller zero).  L6 gestures are emitted as their original uint8 values.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any


class GenerationError(ValueError):
    pass


def execution_order(program: dict[str, Any], source: Path) -> list[dict[str, Any]]:
    nodes, edges = program.get("nodes"), program.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise GenerationError(f"{source}: program.nodes/program.edges must be arrays")
    by_id = {n.get("id"): n for n in nodes if isinstance(n, dict) and isinstance(n.get("id"), str)}
    starts = [n for n in by_id.values() if n.get("type") == "start"]
    if len(starts) != 1:
        raise GenerationError(f"{source}: expected one start node, found {len(starts)}")
    outgoing: dict[str, list[str]] = {}
    for edge in edges:
        if not isinstance(edge, dict):
            continue
        start, end = edge.get("sourceCell"), edge.get("targetCell")
        if isinstance(start, str) and isinstance(end, str):
            outgoing.setdefault(start, []).append(end)
    result, seen = [], set()
    node_id: str | None = starts[0]["id"]
    while node_id is not None:
        if node_id in seen:
            raise GenerationError(f"{source}: cycle at {node_id}")
        if node_id not in by_id:
            raise GenerationError(f"{source}: edge references unknown node {node_id}")
        seen.add(node_id)
        result.append(by_id[node_id])
        next_ids = outgoing.get(node_id, [])
        if len(next_ids) > 1:
            raise GenerationError(f"{source}: branching at {node_id} is unsupported")
        node_id = next_ids[0] if next_ids else None
    return result


def number(value: Any, where: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GenerationError(f"{where} must be a number")
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0):
        raise GenerationError(f"{where} must be {'positive and ' if positive else ''}finite")
    return result


def vector(value: Any, length: int, where: str) -> list[float]:
    if not isinstance(value, list) or len(value) != length:
        raise GenerationError(f"{where} must contain {length} values")
    return [number(item, f"{where}[{i}]") for i, item in enumerate(value)]


def gestures(document: dict[str, Any], source: Path) -> dict[tuple[str, int], list[int]]:
    raw = document.get("dependencies", {}).get("gestures", [])
    result: dict[tuple[str, int], list[int]] = {}
    if not isinstance(raw, list):
        raise GenerationError(f"{source}: dependencies.gestures must be an array")
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        device, hand_type, gesture_number = item.get("device"), str(item.get("handType", "")).lower(), item.get("number")
        if device not in {"left", "right"} or hand_type != "l6" or isinstance(gesture_number, bool) or not isinstance(gesture_number, int):
            continue
        values = vector(item.get("positions"), 6, f"{source}: dependencies.gestures[{index}].positions")
        if any(not value.is_integer() or not 0 <= value <= 255 for value in values):
            raise GenerationError(f"{source}: gesture {gesture_number} must contain uint8 values")
        result[(device, gesture_number)] = [int(value) for value in values]
    return result


def cpp_float(value: float) -> str:
    text = format(value, ".15g")
    return text if any(mark in text for mark in ".eE") else text + ".0"


def generate(source: Path, output: Path) -> tuple[int, int, int]:
    try:
        document = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GenerationError(f"cannot read {source}: {exc}") from exc
    if document.get("format") != "lbot-flow-backup":
        raise GenerationError(f"{source}: not an lbot-flow-backup document")
    program = document.get("program")
    if not isinstance(program, dict):
        raise GenerationError(f"{source}: program must be an object")
    gesture_values = gestures(document, source)
    actions: list[str] = []
    arm_count = hand_count = wait_count = 0
    used_arms: set[str] = set()
    used_hands: set[str] = set()
    for node in execution_order(program, source):
        kind, data = node.get("type"), node.get("data")
        where = f"{source}: node {node.get('id')}"
        if kind in {"start", "end"}:
            continue
        if not isinstance(data, dict):
            raise GenerationError(f"{where}.data must be an object")
        remark = str(data.get("remark", "")).replace("\n", " ")
        comment = f"  // {node.get('id')}" + (f": {remark}" if remark else "")
        if kind == "motion" and data.get("motionType") == "MOVEJ":
            device = data.get("device")
            if device not in {"left", "right"}:
                raise GenerationError(f"{where}: invalid arm {device!r}")
            joints = vector(data.get("position"), 7, f"{where}.position")
            speed = number(data.get("velocity"), f"{where}.velocity", positive=True)
            accel = number(data.get("acceleration"), f"{where}.acceleration", positive=True)
            block = "true" if data.get("blocking", True) else "false"
            values = ", ".join(cpp_float(value) for value in joints)
            actions += [comment, f'  if (!move_joint("{device}", {{{values}}}, {cpp_float(speed)}, {cpp_float(accel)}, {block})) return 1;']
            used_arms.add(device)
            arm_count += 1
        elif kind == "dexterous_hand":
            device, hand_type, gesture_number = data.get("device"), str(data.get("handType", "")).lower(), data.get("gestureNumber")
            if device not in {"left", "right"} or hand_type != "l6" or not isinstance(gesture_number, int):
                raise GenerationError(f"{where}: only numbered left/right L6 gestures are supported")
            key = (device, gesture_number)
            if key not in gesture_values:
                raise GenerationError(f"{where}: gesture {gesture_number} is absent from dependencies.gestures")
            values = ", ".join(str(value) for value in gesture_values[key])
            actions += [comment, f'  publish_hand("{device}", {{{values}}});']
            used_hands.add(device)
            hand_count += 1
        elif kind == "wait":
            seconds = number(data.get("waitTime"), f"{where}.waitTime")
            if seconds < 0:
                raise GenerationError(f"{where}.waitTime must be nonnegative")
            actions += [comment, "  rclcpp::sleep_for(std::chrono::duration_cast<std::chrono::nanoseconds>("
                       f"std::chrono::duration<double>({cpp_float(seconds)})));" ]
            wait_count += 1
        else:
            raise GenerationError(f"{where}: unsupported type {kind!r}")

    node_name = re.sub(r"[^a-zA-Z0-9_]", "_", source.stem).lower() + "_flow_runner"
    arm_clients = "\n".join(f'  auto {side}_arm = node->create_client<MoveJ>("{side}_arm/move_joint");' for side in sorted(used_arms))
    hand_pubs = "\n".join(f'  auto {side}_hand = node->create_publisher<HandMsg>("{side}_hand/set_l6_joint", 10);' for side in sorted(used_hands))
    waits = "\n".join(f'  if (!{side}_arm->wait_for_service(std::chrono::seconds(10))) {{ RCLCPP_ERROR(node->get_logger(), "{side} arm service unavailable"); return 1; }}' for side in sorted(used_arms))
    source_code = f'''// Generated from {source.name}; rerun tools/generate_lbot_ros2_cpp.py to update.
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "lbot_arm_interfaces/srv/move_j.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/u_int8_multi_array.hpp"

using MoveJ = lbot_arm_interfaces::srv::MoveJ;
using HandMsg = std_msgs::msg::UInt8MultiArray;

int main(int argc, char **argv) {{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("{node_name}");
{arm_clients}
{hand_pubs}
{waits}
  rclcpp::sleep_for(std::chrono::milliseconds(500));

  auto move_joint = [&](const std::string &side, const std::vector<float> &joints,
                        float speed, float accel, bool block) {{
    auto request = std::make_shared<MoveJ::Request>();
    request->joints = joints;  // LBot-exported controller-zero offsets, unchanged.
    request->speed = speed;
    request->acce = accel;
    request->block = block;
    auto client = side == "left" ? left_arm : right_arm;
    auto future = client->async_send_request(request);
    auto status = rclcpp::spin_until_future_complete(node, future);
    if (status != rclcpp::FutureReturnCode::SUCCESS || !future.get()->success) {{
      RCLCPP_ERROR(node->get_logger(), "%s MOVEJ failed", side.c_str());
      return false;
    }}
    return true;
  }};
  auto publish_hand = [&](const std::string &side, const std::vector<uint8_t> &values) {{
    HandMsg message;
    message.data = values;  // Raw L6 values, unchanged (0..255).
    (side == "left" ? left_hand : right_hand)->publish(message);
  }};

{chr(10).join(actions)}
  rclcpp::shutdown();
  return 0;
}}
'''
    # Declare unused-side handles so the common lambdas compile for one-sided flows.
    source_code = source_code.replace(
        "  auto move_joint =",
        ("  rclcpp::Client<MoveJ>::SharedPtr left_arm;\n" if "left" not in used_arms else "")
        + ("  rclcpp::Client<MoveJ>::SharedPtr right_arm;\n" if "right" not in used_arms else "")
        + ("  rclcpp::Publisher<HandMsg>::SharedPtr left_hand;\n" if "left" not in used_hands else "")
        + ("  rclcpp::Publisher<HandMsg>::SharedPtr right_hand;\n" if "right" not in used_hands else "")
        + "  auto move_joint =")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(source_code, encoding="utf-8")
    return arm_count, hand_count, wait_count


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a ROS 2 C++ runner from an LBot JSON flow")
    parser.add_argument("input", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="output .cpp (default: ros2_generated/<name>.cpp)")
    args = parser.parse_args()
    source = args.input.resolve()
    output = (args.output or Path("ros2_generated") / f"{source.stem}.cpp").resolve()
    try:
        arms, hands, waits = generate(source, output)
    except GenerationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"generated {output} ({arms} MOVEJ, {hands} L6 gestures, {waits} waits)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
