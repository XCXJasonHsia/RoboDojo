# -*- coding: utf-8 -*-
"""验证 6：主代码修复后的 solve_palm_parallel（yaw 维 + scipy 兜底）。

对 4 个曾经失败的弧顶途径点调用 pybullet/fivefinger_pybullet/bimanual.py 的
solve_palm_parallel（deep=True），应全部 ≤3mm。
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
    ("left",  [0.287, 0.2, 0.979]),
    ("left",  [0.293, 0.1, 0.972]),
    ("right", [0.293, -0.1, 0.975]),
    ("right", [0.287, -0.2, 0.985]),
]

print(f"{'case':<22}{'修复后偏差mm':>12}{'倾角mm':>8}")
for side, wp in CASES:
    tip_t = np.asarray(wp, float)
    orn, err = bi.solve_palm_parallel(ws, side, list(wp), tol_mm=3.0)
    # 倾角复核：返回 orn 下 tip-base 连线 z 差
    R = bi._quat_to_mat(list(orn))
    tilt = abs((R @ ws["tip_offset_local"][side])[2]
               - (R @ ws["base_offset_local"][side])[2])
    print(f"{side} {wp}".ljust(22)
          + f"{err*1000:>12.1f}{tilt*1000:>8.1f}")
p.disconnect()
