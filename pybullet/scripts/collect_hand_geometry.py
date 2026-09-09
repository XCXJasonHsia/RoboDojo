# -*- coding: utf-8 -*-
"""采集 O6 手运动学几何数据集（无物理，毫秒级）。

对"拇指两个关节 × 四指同步弯曲量"做网格采样，每次设置关节后记录
五根指尖在**手本体坐标系**（手腕根部为原点、手指伸直朝 +z）的位置，
并计算拇指↔各手指的 3D 开口距与平面距。

用途：
  - 判断某尺寸螺母（M27 对边41mm / M45 对边~70mm）用"拇指-手指对捏"
    是否几何可行、需要哪种手指组合；
  - 输出 data/hand_geometry_<时间戳>.csv（--out 可指定固定名），
    供后续搜索/可视化复用；GUI 预设自动读其中最新一份。

用法：
  python -X utf8 pybullet/scripts/collect_hand_geometry.py
  python -X utf8 pybullet/scripts/collect_hand_geometry.py --ty-steps 8 --tp-steps 7 --frac-steps 10
"""
import argparse
import csv
import math
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pybullet as p

from fivefinger_sim import config, scene

TIP_ORDER = ["index_distal", "middle_distal", "ring_distal",
             "pinky_distal", "thumb_distal"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ty-steps", type=int, default=8)    # 拇指 cmc_yaw
    ap.add_argument("--tp-steps", type=int, default=7)    # 拇指 cmc_pitch
    ap.add_argument("--frac-steps", type=int, default=10)  # 四指弯曲占比 0.25~1.0
    ap.add_argument("--out", default=None,
                help="输出路径；缺省按时间戳命名，避免覆盖旧数据")
    args = ap.parse_args()

    # 本体坐标系：手基在原点、不旋转 -> 指尖坐标即局部坐标
    scene.connect("DIRECT")
    hand = scene.load_o6_hand(base_position=(0.0, 0.0, 0.0),
                              base_orientation=[0.0, 0.0, 0.0])
    scene.hand_open(hand)
    for _ in range(10):
        p.stepSimulation()

    ty_vals = np.linspace(0.0, 1.36, args.ty_steps)
    tp_vals = np.linspace(0.02, 0.58, args.tp_steps)
    fr_vals = np.linspace(0.25, 1.00, args.frac_steps)

    rows = []
    for ty in ty_vals:
        for tp in tp_vals:
            for fr in fr_vals:
                mcp = fr * 1.60
                ang = [float(ty), float(tp), mcp, mcp, mcp, mcp]
                scene.set_hand_joints(hand, ang, forces=2.0)
                for _ in range(8):
                    p.stepSimulation()
                tips = scene.get_fingertip_poses(hand)
                pfx = "rh_" if hand["side"] == "right" else "lh_"
                loc = {n.replace(pfx, ""): tips[pfx + n] for n in TIP_ORDER}

                tmb = loc["thumb_distal"]
                d3 = {}
                dpl = {}
                for nm in ["index_distal", "middle_distal",
                           "ring_distal", "pinky_distal"]:
                    v = loc[nm]
                    d = float(np.linalg.norm(v - tmb))
                    dz = abs(v[2] - tmb[2])
                    d3[nm] = d
                    dpl[nm] = math.sqrt(max(d * d - dz * dz, 0.0))

                # 四指行侧向宽度（小指到食指 y 跨距，用于"一排手指包住一侧"）
                ys = [loc[n][1] for n in
                      ["index_distal", "middle_distal", "ring_distal",
                       "pinky_distal"]]
                row_w = max(ys) - min(ys)

                row = {
                    "ty": round(float(ty), 4), "tp": round(float(tp), 4),
                    "frac": round(float(fr), 4),
                    "ty_deg": round(math.degrees(ty), 2),
                    "tp_deg": round(math.degrees(tp), 2),
                    "mcp_rad": round(float(mcp), 4),
                }
                for nm in TIP_ORDER:
                    row[f"tip_{nm}_x"] = round(float(loc[nm][0]) * 1000, 2)
                    row[f"tip_{nm}_y"] = round(float(loc[nm][1]) * 1000, 2)
                    row[f"tip_{nm}_z"] = round(float(loc[nm][2]) * 1000, 2)
                for nm in ["index", "middle", "ring", "pinky"]:
                    row[f"d3_thumb_{nm}"] = round(d3[nm + "_distal"] * 1000, 2)
                    row[f"dpl_thumb_{nm}"] = round(dpl[nm + "_distal"] * 1000,
                                                   2)
                row["row_width_4f_mm"] = round(row_w * 1000, 2)
                rows.append(row)

    p.disconnect()

    out = (Path(args.out) if args.out else
           Path("data") / f"hand_geometry_{datetime.now():%Y%m%d_%H%M%S}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"[saved] {out}  rows={len(rows)}", flush=True)

    # ---------------- 可行性摘要 ----------------
    print("\n-- 拇指对指 3D 开口距统计 (mm) --", flush=True)
    for nm in ["index", "middle", "ring", "pinky"]:
        vals = [r[f"d3_thumb_{nm}"] for r in rows]
        print(f"  thumb-{nm:6s} min={min(vals):6.1f} "
              f"max={max(vals):6.1f}  (p10={np.percentile(vals,10):.1f})",
              flush=True)

    targets = {"M27": 41.0, "M45": 70.0}
    print("\n-- 侧捏可行性：拇指↔指 3D 距 ≥ 对边距(留 2mm 余量)，"
          "指尖高度差 ≤ 15mm --", flush=True)
    for name, w_mm in targets.items():
        hits = []
        for r in rows:
            for nm in ["index", "middle", "ring", "pinky"]:
                d = r[f"d3_thumb_{nm}"]
                # 近似平面距（同一捏合面内）
                dz = (abs(r["tip_thumb_distal_z"] -
                          r[f"tip_{nm}_distal_z"]))
                if w_mm + 2.0 <= d <= w_mm + 30.0 and dz <= 15.0:
                    hits.append((r, nm, d, dz))
                    break
        print(f"  {name} (对边 {w_mm:.0f}mm): 可行样本 {len(hits)}/{len(rows)}",
              flush=True)
        for r, nm, d, dz in hits[:3]:
            print(f"    ty={r['ty_deg']:.0f}° tp={r['tp_deg']:.0f}° "
                  f"frac={r['frac']:.2f} -> thumb-{nm} 3D={d:.1f}mm "
                  f"dz={dz:.1f}mm", flush=True)


if __name__ == "__main__":
    main()
