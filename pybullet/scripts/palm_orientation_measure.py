# -*- coding: utf-8 -*-
"""测量 1：solve_palm_parallel 解出的姿态下，手掌到底是平行还是
垂直于桌面？

方法：解 K1 悬停姿态后，取手部 4 个关键 link（hand_base、
index_distal、pinky_distal、thumb_distal）的世界坐标：
  - 掌面内两个方向：v_finger = index_tip - hand_base（判据约束的
    "连线"）、v_spread = pinky_tip - index_tip（手指展开方向）；
  - 掌面法向 n = v_finger × v_spread（归一化）；
  - n·ẑ 接近 ±1 → 掌面水平（平行桌面）；接近 0 → 掌面竖直。

同时打印 EE rpy、各 link z 坐标、判据连线 v_finger 的 z 分量。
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

side = "left"
tip_k1 = [0.28, 0.30, 0.92]   # 与流程日志相同的悬停点
orn, err = bi.solve_palm_parallel(ws, side, tip_k1, tol_mm=3.0)
rpy = [round(np.degrees(a), 1) for a in p.getEulerFromQuaternion(list(orn))]
print(f"[solve] 指尖偏差={err*1000:.1f}mm  L8 rpy={rpy}°")

ln = {s: bi.hand_link(ws, side, s) for s in
      ("hand_base_link", "index_distal", "pinky_distal", "thumb_distal")}
pos = {s: np.asarray(p.getLinkState(ws["id"], j)[0], float)
       for s, j in ln.items()}
for s in pos:
    print(f"  {s:<18} z={pos[s][2]*1000:7.1f}mm  pos={np.round(pos[s], 3)}")

v_finger = pos["index_distal"] - pos["hand_base_link"]
v_spread = pos["pinky_distal"] - pos["index_distal"]
v_thumb = pos["thumb_distal"] - pos["hand_base_link"]
print(f"\n[判据连线] v_finger = index_tip - hand_base "
      f"(len={np.linalg.norm(v_finger)*1000:.1f}mm)  z分量="
      f"{v_finger[2]*1000:+.1f}mm  ← 判据要求≈0")
n = np.cross(v_finger, v_spread)
n /= np.linalg.norm(n)
print(f"[掌面法向] n = v_finger × v_spread  n·ẑ={n[2]:+.3f}  "
    f"({'掌面水平' if abs(n[2]) > 0.9 else '掌面竖直' if abs(n[2]) < 0.1 else '斜向'})")
n2 = np.cross(v_finger, v_thumb)
n2 /= np.linalg.norm(n2)
print(f"[交叉复核] n2 = v_finger × v_thumb   n2·ẑ={n2[2]:+.3f}")

# 摊平手型下这些方向在 EE 坐标系的常量表示（供修正判据用）
ee_state = p.getLinkState(ws["id"], ws["ee_link"][side])
R_ee = bi._quat_to_mat(ee_state[1])
ee_pos = np.asarray(ee_state[0], float)
print("\n[EE 系常量] 摊平手型下各方向（EE 坐标系，单位 mm）:")
for name, v_world in (("v_finger", v_finger), ("v_spread", v_spread),
                      ("v_thumb", v_thumb)):
    v_local = R_ee.T @ v_world
    print(f"  {name:<9} local={np.round(v_local*1000, 1)}")
print(f"  判据连线 local_tip - local_base = "
      f"{np.round((ws['tip_offset_local'][side] - ws['base_offset_local'][side])*1000, 1)}")
p.disconnect()
