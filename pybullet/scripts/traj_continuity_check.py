# -*- coding: utf-8 -*-
"""验证 7：稠密轨迹 CSV 连续性检查。

逐行检查相邻两帧的关节角变化：执行期电机限速 3 rad/s @240Hz
→ 每帧 ≤0.0125 rad（smoothstep 峰值）。报告最大帧间跳变与
出现位置；>0.02 rad 即视为传送/跳变。
"""
import csv
import sys

path = sys.argv[1] if len(sys.argv) > 1 else \
    "data/bimanual_flow_trajectory.csv"

rows = list(csv.DictReader(open(path, encoding="utf-8")))
cols = [c for c in rows[0] if c.endswith("joints_rad_0")
        or "_joints_rad_" in c]
print(f"rows={len(rows)} joint_cols={len(cols)}")

worst = (0.0, None, None)   # (delta, phase, row_idx)
prev = None
for i, r in enumerate(rows):
    q = [float(r[c]) for c in cols]
    if prev is not None:
        d = max(abs(a - b) for a, b in zip(q, prev))
        if d > worst[0]:
            worst = (d, r["phase"], i)
    prev = q
print(f"最大帧间关节跳变: {worst[0]*1000:.2f} mrad "
      f"(phase={worst[1]}, row={worst[2]})")
# 指尖跳变（任意指尖坐标分量）
tip_cols = [c for c in rows[0] if "index_tip_m_" in c]
worst_t = (0.0, None)
prev = None
for i, r in enumerate(rows):
    v = [float(r[c]) for c in tip_cols]
    if prev is not None:
        d = max(abs(a - b) for a, b in zip(v, prev))
        if d > worst_t[0]:
            worst_t = (d, r["phase"])
    prev = v
print(f"最大帧间指尖跳变: {worst_t[0]*1000:.2f} mm (phase={worst_t[1]})")
print("PASS" if worst[0] < 0.02 else "FAIL: 存在关节跳变")
