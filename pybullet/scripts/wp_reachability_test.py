# -*- coding: utf-8 -*-
"""验证 2：弧顶途径点的真实可达性（与求解器强弱无关）。

对每个失败途径点，用 scipy least_squares（bounds=URDF 限位）+ 多起点
仅位置约束求解——这是可行域的上确界测试：如果多起点 scipy 都到不了，
才是真的不可达（限位硬约束）；如果能到，说明只是 DLS 局部极小问题。

同时打印到肩挂装点的距离（球面预筛）与"末端在挂装点下方"的几何关系。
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

def tip_pos(side):
    return np.asarray(p.getLinkState(ws["id"], ws["tip_index"][side])[0], float)

rng = np.random.default_rng(7)
print(f"{'case':<16}{'球距m':>7}{'scipy位置-only最佳mm':>20}  限位命中关节")
for side, wp in CASES:
    tip_t = np.asarray(wp, float)
    mount = {"left": [0, 0.164, 1.2], "right": [0, -0.164, 1.2]}[side]
    d = float(np.linalg.norm(tip_t - np.asarray(mount)))
    best_err, best_q = float("inf"), None
    lo_up = ws["arm_limits"][side]
    lo7 = np.array([lo for lo, hi in lo_up])
    hi7 = np.array([hi for lo, hi in lo_up])
    for trial in range(12):
        if trial == 0:
            # 起点1：当前状态（零位附近）
            x0 = np.array([p.getJointState(ws["id"], j)[0]
                           for j in ws["arm_idx"][side]])
        else:
            # 起点2~12：限位内随机
            x0 = rng.uniform(lo7, hi7)
        for j, v in zip(ws["arm_idx"][side], x0):
            p.resetJointState(ws["id"], j, v)
        R = bi._quat_to_mat(p.getLinkState(ws["id"], ws["ee_link"][side])[1])
        ee_goal = list(tip_t - R @ ws["tip_offset_local"][side])
        # scipy 优化的是指尖位置本身：改用直接以指尖为目标的残差
        idxs = ws["arm_idx"][side]
        tip_idx_l = ws["tip_index"][side]
        from scipy.optimize import least_squares
        def resid(x):
            for j, v in zip(idxs, x):
                p.resetJointState(ws["id"], j, v)
            tp = np.asarray(p.getLinkState(ws["id"], tip_idx_l)[0], float)
            return tp - tip_t
        r = least_squares(resid, np.clip(x0, lo7, hi7),
                          bounds=(lo7, hi7), max_nfev=200)
        err = float(np.linalg.norm(resid(r.x)))
        if err < best_err:
            best_err, best_q = err, r.x
    # 看最优解撞了哪些限位
    at_lim = [f"J{i+1}" for i, v in enumerate(best_q)
              if v < lo7[i] + 0.01 or v > hi7[i] - 0.01]
    print(f"{side} {wp}".ljust(16) + f"{d:>7.3f}{best_err*1000:>20.1f}"
          + "  " + ",".join(at_lim))
p.disconnect()
