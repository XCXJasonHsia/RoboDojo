# -*- coding: utf-8 -*-
"""验证 4：分辨"求解器弱"还是"姿态参数化过约束"。

solve_palm_parallel 的做法：解析算出一个固定 [roll, pitch, 0] 欧拉角
姿态 orn，然后要求 IK 精确达到这个完整四元数（4 约束）。
但"手掌平行"本身只是 1 个约束（tilt=0），该参数化额外锁死了 yaw 等
自由度——若锁死后的 orn 恰好超腕限位，即使"某手掌平行姿态"可达，
它也解不出来。

测试：对每个途径点
  C1. 取 solve_palm_parallel 想要的 orn，用 scipy（多起点）做
      位置+完整四元数 IK → 若能到 0：纯粹 DLS 弱（加 scipy 兜底即可）
  C2. 若 C1 到不了：过约束实锤 → 正确修法是放开 yaw/roll 搜索
      （或直接用 tilt 残差做 IK），而不是放开手掌平行。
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

print(f"{'case':<22}{'DLS带orn mm':>12}{'scipy同orn mm':>13}"
      f"{'scipy放开yaw mm':>15}")
for side, wp in CASES:
    tip_t = np.asarray(wp, float)
    idxs = ws["arm_idx"][side]
    tip_idx = ws["tip_index"][side]
    local_tip = ws["tip_offset_local"][side]
    lo_up = ws["arm_limits"][side]
    lo7 = np.array([lo for lo, hi in lo_up])
    hi7 = np.array([hi for lo, hi in lo_up])

    # solve_palm_parallel 的 orn（它内部会把臂摆到尝试位形，取返回 orn）
    orn, err_dls = bi.solve_palm_parallel(ws, side, list(wp), tol_mm=3.0)
    R_t = bi._quat_to_mat(list(orn))

    def solve_quat(x0):
        def resid(x):
            for j, v in zip(idxs, x):
                p.resetJointState(ws["id"], j, v)
            st = p.getLinkState(ws["id"], ws["ee_link"][side])
            r_pos = np.asarray(st[0], float) - (
                tip_t - bi._quat_to_mat(st[1]) @ local_tip)
            r_orn = Rot.from_matrix(
                R_t.T @ bi._quat_to_mat(st[1])).as_rotvec() * 0.3
            return np.concatenate([r_pos, r_orn])
        r = least_squares(resid, np.clip(x0, lo7, hi7),
                          bounds=(lo7, hi7), max_nfev=300)
        return float(np.linalg.norm(resid(r.x)[:3]))

    # C1：多起点 scipy 达到该 orn
    best_c1 = float("inf")
    for trial in range(10):
        x0 = (np.array([p.getJointState(ws["id"], j)[0] for j in idxs])
              if trial == 0 else rng.uniform(lo7, hi7))
        best_c1 = min(best_c1, solve_quat(x0))

    # C2：orn 的 yaw 扫描（tilt=0 的其它手掌平行姿态），每档做位置 IK
    best_c2 = float("inf")
    roll0, pitch0, _ = p.getEulerFromQuaternion(list(orn))
    for yaw in np.radians(np.arange(-60, 61, 10)):
        orn_y = p.getQuaternionFromEuler([roll0, pitch0, yaw])
        R_t[:] = bi._quat_to_mat(list(orn_y))
        for trial in range(3):
            x0 = (np.array([p.getJointState(ws["id"], j)[0] for j in idxs])
                  if trial == 0 else rng.uniform(lo7, hi7))
            best_c2 = min(best_c2, solve_quat(x0))
        R_t[:] = bi._quat_to_mat(list(orn))
    print(f"{side} {wp}".ljust(22)
          + f"{err_dls*1000:>12.1f}{best_c1*1000:>13.1f}{best_c2*1000:>15.1f}")
p.disconnect()
