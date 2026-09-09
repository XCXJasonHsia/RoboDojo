# -*- coding: utf-8 -*-
"""验证 5（PoC）：修改版 solve_palm_parallel —— orn 搜索加入 yaw 维。

拟推荐修法（不改动主代码，本脚本独立验证）：
  solve_palm_parallel 的 tilt 解析解保持 [roll, pitch] 不变，
  对 yaw ∈ ±60° 扫描（yaw 不改变 tilt，因为 Rz 绕世界 z 轴不改变
  向量的 z 分量——脚本内会逐点验证这一点），
  每档 orn 用 scipy（少量起点）做位置+四元数 IK，取最优。

对 4 个失败途径点输出：位置残差 / 倾角残差 / 选中的 yaw。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pybullet as p
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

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


def solve_palm_parallel_v2(ws_table, side, tip_target, tol_mm=3.0,
                           yaw_range_deg=60, yaw_step_deg=10):
    """修改版：同 solve_palm_parallel，但 orn 搜索加 yaw 维。

    tilt 解析解只定 (roll, pitch)；yaw 扫描不破坏 tilt（逐档验证），
    每档用 scipy 位置+四元数 IK 验证可达性，取最优解。
    返回 (orn, 指尖偏差 m, tilt m, 选中 yaw deg)。
    """
    local_tip = ws_table["tip_offset_local"][side]
    local_base = ws_table["base_offset_local"][side]
    idxs = ws_table["arm_idx"][side]
    lo_up = ws_table["arm_limits"][side]
    lo7 = np.array([lo for lo, hi in lo_up])
    hi7 = np.array([hi for lo, hi in lo_up])
    tip_t = np.asarray(tip_target, float)

    def tilt_of(orn):
        R = bi._quat_to_mat(list(orn))
        return abs((R @ local_tip)[2] - (R @ local_base)[2])

    # 1) 与原版相同：解析解 (roll, pitch) 使 tilt=0（yaw=0）
    best = None
    for roll in (0.0, math.pi):
        for pd in range(-110, 111, 5):
            orn = p.getQuaternionFromEuler(
                [roll, math.radians(pd), 0.0])
            t = tilt_of(orn)
            if best is None or t < best[0]:
                best = (t, roll, pd)
    t0, roll, pd0 = best
    for pd in np.arange(pd0 - 4, pd0 + 4.1, 1.0):
        orn = p.getQuaternionFromEuler([roll, math.radians(pd), 0.0])
        t = tilt_of(orn)
        if t < best[0]:
            best = (t, roll, pd)
    _, roll, pd = best

    # 2) yaw 扫描（原版缺失的维度）：每档 scipy 验证
    result = None
    for yaw in range(-yaw_range_deg, yaw_range_deg + 1, yaw_step_deg):
        orn = p.getQuaternionFromEuler(
            [roll, math.radians(pd), math.radians(yaw)])
        t = tilt_of(orn)
        if t > 0.0005:      # yaw 意外破坏 tilt 则跳过（理论上不会）
            continue
        R_t = bi._quat_to_mat(list(orn))

        def resid(x):
            for j, v in zip(idxs, x):
                p.resetJointState(ws_table["id"], j, v)
            st = p.getLinkState(ws_table["id"], ws_table["ee_link"][side])
            R_c = bi._quat_to_mat(st[1])
            r_pos = np.asarray(st[0], float) - (tip_t - R_c @ local_tip)
            r_orn = Rot.from_matrix(R_t.T @ R_c).as_rotvec() * 0.3
            return np.concatenate([r_pos, r_orn])

        best_e = float("inf")
        for trial in range(4):
            x0 = (np.array([p.getJointState(ws_table["id"], j)[0]
                            for j in idxs]) if trial == 0
                  else rng.uniform(lo7, hi7))
            r = least_squares(resid, np.clip(x0, lo7, hi7),
                              bounds=(lo7, hi7), max_nfev=200)
            best_e = min(best_e, float(np.linalg.norm(resid(r.x)[:3])))
        if result is None or best_e < result[1]:
            result = (list(orn), best_e, t, yaw)
        if result[1] <= tol_mm / 1000.0:
            break
    return result


import math
print(f"{'case':<22}{'位置mm':>8}{'倾角mm':>8}{'选中yaw°':>9}")
for side, wp in CASES:
    orn, err, tilt, yaw = solve_palm_parallel_v2(ws, side, list(wp))
    print(f"{side} {wp}".ljust(22)
          + f"{err*1000:>8.1f}{tilt*1000:>8.1f}{yaw:>9d}")
p.disconnect()
