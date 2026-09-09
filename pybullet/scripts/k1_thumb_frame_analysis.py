# -*- coding: utf-8 -*-
"""分析增量跟踪版的 K1 拇指擦框：路径哪一段经过框上方？

复现 K1_lift→K1_hover 的指尖路径（hang指尖→lift→target悬停），
逐点检查拇指 distal 与框壁的 x 距离，定位进入/离开框上方的区段。
框近壁 x = table_edge_x + frame_center_x - frame_size_x/2。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pybullet as p

from fivefinger_sim import scene, bimanual as bi

scene.connect("DIRECT")
ws = bi.load_workstation()
bi.load_table(bi.LAYOUT)
frame_ids = bi.load_frame(bi.LAYOUT)
L = bi.LAYOUT
fx0 = L["table_edge_x"] + L["frame_center"][0] - L["frame_size"][0] / 2
fx1 = L["table_edge_x"] + L["frame_center"][0] + L["frame_size"][0] / 2
fy0 = L["frame_center"][1] - L["frame_size"][1] / 2
fy1 = L["frame_center"][1] + L["frame_size"][1] / 2
print(f"框 x[{fx0:.3f},{fx1:.3f}] y[{fy0:.3f},{fy1:.3f}] "
      f"壁高 0.75~0.78")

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
tip = lambda: np.asarray(
    p.getLinkState(ws["id"], ws["tip_index"][side])[0], float)
th = bi.hand_link(ws, side, "thumb_distal")

# 三段指尖路径：hang→lift→hover（同 flow）
hang_t = tip().copy()
lift_t = np.array([hang_t[0], hang_t[1], 0.90])
hover_t = np.array([0.28, 0.30, 0.92])
orn, _ = bi.solve_palm_parallel(ws, side, list(hover_t), tol_mm=3.0)

for name, a, b in (("lift", hang_t, lift_t), ("hover", lift_t, hover_t)):
    n = 30
    for k in range(n + 1):
        t = a + (b - a) * (k / n)
        bi.fingertip_step(ws, side, list(t), list(orn), tol=0.003)
        p.stepSimulation()
        tp = tip()
        th_pos = np.asarray(p.getLinkState(ws["id"], th)[0], float)
        over_frame = (fx0 <= tp[0] <= fx1 and fy0 <= tp[1] <= fy1)
        if over_frame or (k % 6 == 0):
            in_x = fx0 <= th_pos[0] <= fx1
            in_y = fy0 <= th_pos[1] <= fy1
            flag = "!!拇指在框xy范围" if (in_x and in_y
                                            and th_pos[2] < 0.78) else ""
            if k % 6 == 0 or flag:
                print(f"  {name} k={k:2d} tip={np.round(tp,3)} "
                      f"thumb={np.round(th_pos,3)} z_th={th_pos[2]:.3f} "
                      f"{'框上方' if over_frame else ''}{flag}")
p.disconnect()
