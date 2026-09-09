# -*- coding: utf-8 -*-
"""验证：弧顶途径点在位置-only IK（无姿态约束）下是否可达。

复现日志中的 4 个失败途径点（K2×2 左臂、K4×2 右臂），
对比两种求解的指尖残差：
  A. solve_palm_parallel（当前流程的做法，要求手掌严格平行）
  B. 位置-only：不传 orn，指尖目标按当前姿态换算 L8 目标后求解
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pybullet as p

from fivefinger_sim import scene, bimanual as bi

scene.connect("DIRECT")
ws = bi.load_workstation()
bi.hang(ws)
for side in ("left", "right"):
    bi.set_hand_flat(ws, side)
for _ in range(60):
    p.stepSimulation()
ws["tip_offset_local"] = {}
ws["base_offset_local"] = {}
ws["tip_index"] = {}
for side in ("left", "right"):
    local, tip_idx = bi.local_offset(ws, side, "index_distal")
    ws["tip_offset_local"][side] = local
    ws["tip_index"][side] = tip_idx
    base_local, _ = bi.local_offset(ws, side, "hand_base_link")
    ws["base_offset_local"][side] = base_local

CASES = [
    ("left",  [0.287, 0.2, 0.979]),   # K2 wp0
    ("left",  [0.293, 0.1, 0.972]),   # K2 wp1
    ("right", [0.293, -0.1, 0.975]),  # K4 wp0
    ("right", [0.287, -0.2, 0.985]),  # K4 wp1
]

def tip_pos(side):
    return np.asarray(p.getLinkState(ws["id"], ws["tip_index"][side])[0], float)

print(f"{'case':<16}{'A:平放残差mm':>12}{'B:位置-only残差mm':>16}")
for side, wp in CASES:
    tag = f"{side} {wp}"
    # A: 当前做法
    _, err_a = bi.solve_palm_parallel(ws, side, list(wp), tol_mm=3.0)
    # B: 位置-only（模拟 fingertip_step 不带 orn 的迭代）
    tip_t = np.asarray(wp, float)
    err_b = float("inf")
    for _ in range(3):
        R = bi._quat_to_mat(p.getLinkState(ws["id"], ws["ee_link"][side])[1])
        ee_goal = tip_t - R @ ws["tip_offset_local"][side]
        sol = bi.arm_ik(ws, side, list(ee_goal), orn=None)
        for j, v in zip(ws["arm_idx"][side], sol):
            p.resetJointState(ws["id"], j, v)
        err_b = float(np.linalg.norm(tip_pos(side) - tip_t))
    print(f"{tag:<16}{err_a*1000:>12.1f}{err_b*1000:>16.1f}")
p.disconnect()
