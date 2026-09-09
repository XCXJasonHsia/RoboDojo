# -*- coding: utf-8 -*-
"""验证 3：弧顶途径点"位置 + 手掌平行"联合约束的真实可行域。

用 scipy 同时优化【指尖位置误差 + 掌面倾斜】（多起点），
绕开 solve_palm_parallel 里 DLS 求解器的局部极小问题：
  - 若 scipy 能同时做到 位置≈0 且 倾斜≈0 → 根因是求解器弱，
    方案：solve_palm_parallel 内部换/加 scipy 兜底（姿态约束不用放开）；
  - 若 scipy 也做不到 → 组合真的不可达，
    方案：途径点放开姿态（文档方案 1）成立。

倾斜定义：(R@local_tip).z - (R@local_base).z（m，0=手掌平行）。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pybullet as p
from scipy.optimize import least_squares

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

rng = np.random.default_rng(7)
W_TILT = 30.0   # 倾斜残差权重：1mm 位置 ≈ 0.033mm 倾斜，先粗探可行域

print(f"{'case':<22}{'最佳位置mm':>10}{'同解倾斜mm':>10}  限位命中")
for side, wp in CASES:
    tip_t = np.asarray(wp, float)
    idxs = ws["arm_idx"][side]
    tip_idx = ws["tip_index"][side]
    local_tip = ws["tip_offset_local"][side]
    local_base = ws["base_offset_local"][side]
    lo_up = ws["arm_limits"][side]
    lo7 = np.array([lo for lo, hi in lo_up])
    hi7 = np.array([hi for lo, hi in lo_up])

    def pos_tilt(x):
        for j, v in zip(idxs, x):
            p.resetJointState(ws["id"], j, v)
        st = p.getLinkState(ws["id"], ws["ee_link"][side])
        R = bi._quat_to_mat(st[1])
        tp = np.asarray(p.getLinkState(ws["id"], tip_idx)[0], float)
        tilt = (R @ local_tip)[2] - (R @ local_base)[2]
        return np.concatenate([tp - tip_t, [W_TILT * tilt]])

    best_err, best_x = float("inf"), None
    for trial in range(12):
        if trial == 0:
            x0 = np.array([p.getJointState(ws["id"], j)[0] for j in idxs])
        else:
            x0 = rng.uniform(lo7, hi7)
        r = least_squares(pos_tilt, np.clip(x0, lo7, hi7),
                          bounds=(lo7, hi7), max_nfev=300)
        e = float(np.linalg.norm(pos_tilt(r.x)))
        if e < best_err:
            best_x, best_err = r.x.copy(), e
    res = pos_tilt(best_x)
    pos_mm = float(np.linalg.norm(res[:3])) * 1000
    tilt_mm = abs(res[3]) / W_TILT * 1000
    at_lim = [f"J{i+1}" for i, v in enumerate(best_x)
              if v < lo7[i] + 0.01 or v > hi7[i] - 0.01]
    print(f"{side} {wp}".ljust(22) + f"{pos_mm:>10.1f}{tilt_mm:>10.1f}"
          + "  " + ",".join(at_lim))
p.disconnect()
