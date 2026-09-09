# -*- coding: utf-8 -*-
"""探测：掌心朝下约束下双臂共同可达域（快速版）。

第 1 遍：粗网格 × deep=False（纯 DLS、yaw 步进 20°）——秒级/格；
第 2 遍：对"快速模式双臂 ≤30mm"的格子用 deep=True 精查。
逐行打印进度（flush），避免长静默。
z = 桌面 + 悬停 0.15。
"""
import sys
import time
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

Z = bi.LAYOUT["table_height"] + 0.15
xs = np.arange(0.24, 0.51, 0.06)
ys = np.arange(0.30, -0.31, -0.10)
print(f"[probe] z={Z:.2f} 粗网格 {len(xs)}x{len(ys)}，快速模式",
      flush=True)

t0 = time.time()
grid = {}
for iy, y in enumerate(ys):
    for x in xs:
        errs = {}
        for side in ("left", "right"):
            _, e = bi.solve_palm_parallel(ws, side,
                                          [float(x), float(y), Z],
                                          tol_mm=5.0, deep=False)
            errs[side] = e * 1000
        grid[(float(x), float(y))] = errs
    print(f"[row {iy+1}/{len(ys)}] y={y:+.2f} "
          f"({time.time()-t0:.0f}s)", flush=True)

print("\n[粗网格结果] 单元格 = max(Lmm, Rmm)，* = 双臂≤30mm（待精查）")
print("      " + "".join(f"{x:>7.2f}" for x in xs))
for y in ys:
    row = f"y={y:+.2f}"
    for x in xs:
        e = grid[(float(x), float(y))]
        m = max(e["left"], e["right"])
        row += f"{m:>6.1f}" + ("*" if m <= 30 else " ")
    print(row, flush=True)

# 精查边界格
cands = [k for k, e in grid.items() if max(e.values()) <= 30]
print(f"\n[deep 精查] {len(cands)} 个候选格", flush=True)
for (x, y) in cands:
    errs = {}
    for side in ("left", "right"):
        _, e = bi.solve_palm_parallel(ws, side, [x, y, Z], tol_mm=3.0)
        errs[side] = round(e * 1000, 1)
    ok = max(errs.values()) <= 3.0
    print(f"  ({x:.2f}, {y:+.2f}) L={errs['left']}mm "
          f"R={errs['right']}mm {'✓可行' if ok else '✗'}", flush=True)
p.disconnect()
