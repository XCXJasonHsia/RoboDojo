# -*- coding: utf-8 -*-
"""接触探针：固定一套手指姿态 + 手腕欧拉角，从高处沿 Z 缓缓下探，
逐步记录"螺母-手"接触、指尖高度与螺母状态，输出 CSV。

用途：回答"某个姿态下，腕基座降到多低才开始碰到螺母、先碰到哪根手指、
      nut 何时被推/被捏"。可快速验证 GUI 里试出的姿势到底够不够深。

参数说明：
  --euler R P Y   手基座绝对欧拉角（弧度或度，GUI 滑块含义一致，默认 3.14159 0 0）
  --finger TY TP FR  拇指yaw, 拇指pitch, 四指弯曲占比（mcp = FR*1.6 rad）
  --z0 --z1 --dz   下探范围（腕基座 z，米）与步长
  --size           螺母规格 M27/M45/M8

用法示例：
  python -X utf8 pybullet/scripts/collect_contact_probes.py \
      --euler 180 0 0 --finger 0 0.4 0.7 --z0 0.20 --z1 0.06 --dz 0.004
输出：data/contact_probe_<size>.csv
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

_ANG = math.pi / 180.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--euler", type=float, nargs=3,
                    default=[math.pi, 0.0, 0.0])
    ap.add_argument("--finger", type=float, nargs=3, default=[0.0, 0.4, 0.7])
    ap.add_argument("--z0", type=float, default=0.20)
    ap.add_argument("--z1", type=float, default=0.06)
    ap.add_argument("--dz", type=float, default=0.004)
    ap.add_argument("--size", default="M27")
    args = ap.parse_args()

    euler = [e if abs(e) > 2.0 else e * _ANG for e in args.euler]  # >2 视为度
    ty, tp, fr = args.finger
    mcp = fr * 1.60
    spec = config.nut_spec(args.size)
    size = spec["name"] if "name" in spec else args.size.upper()

    scene.connect("DIRECT")
    scene.load_ground()
    hand = scene.load_o6_hand(base_position=(0.0, 0.0, args.z0 + 0.05),
                              base_orientation=euler)
    scene.set_hand_joints(hand, [ty, tp, mcp, mcp, mcp, mcp], forces=8.0)
    for _ in range(30):
        p.stepSimulation()

    nut = scene.load_nut(position=[0.0, 0.0, spec["height"] / 2 + 0.004],
                         yaw=0.0, size=args.size)
    scene.set_nut_friction(nut)
    for _ in range(120):
        p.stepSimulation()
    z_nut0 = p.getBasePositionAndOrientation(nut)[0][2]

    rows = []
    z = args.z0
    steps = max(1, int(round((args.z0 - args.z1) / max(args.dz, 1e-5))))
    try:
        for i in range(steps + 1):
            zz = args.z0 - i * args.dz
            p.resetBasePositionAndOrientation(
                hand["id"], [0.0, 0.0, zz],
                p.getQuaternionFromEuler(list(euler)))
            # 每步让关节追上目标（小步物理）
            scene.set_hand_joints(hand, [ty, tp, mcp, mcp, mcp, mcp],
                                  forces=8.0)
            for _ in range(6):
                p.stepSimulation()
            cs = scene.finger_contacts_with(hand, nut, tip_only=False)
            nut_z = p.getBasePositionAndOrientation(nut)[0][2]
            nut_xy = np.asarray(p.getBasePositionAndOrientation(nut)[0][:2])
            tips = scene.get_fingertip_poses(hand)
            pfx = "rh_" if hand["side"] == "right" else "lh_"
            tip_z = {k: round(float(tips[pfx + k][2]) * 1000, 2)
                     for k in ("index_distal", "middle_distal",
                               "thumb_distal") if pfx + k in tips}
            links = sorted({c["link"] for c in cs})
            rows.append({
                "z_base_m": round(zz, 4),
                "nut_z_mm": round(nut_z * 1000, 2),
                "nut_drift_mm": round(float(np.linalg.norm(nut_xy)) * 1000, 2),
                "n_contact": len(cs),
                "links": "|".join(links),
                "tip_index_z_mm": tip_z.get("index_distal", ""),
                "tip_middle_z_mm": tip_z.get("middle_distal", ""),
                "tip_thumb_z_mm": tip_z.get("thumb_distal", ""),
            })
            if i % 5 == 0 or len(cs) > 0:
                print(f"z={zz*1000:6.1f}mm nut_z={nut_z*1000:6.2f}mm "
                      f"contact={len(cs)} {links}", flush=True)
    finally:
        p.disconnect()

    out = (Path("data") /
           f"contact_probe_{args.size}_{datetime.now():%Y%m%d_%H%M%S}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    first = next((r for r in rows if r["n_contact"] > 0), None)
    print(f"\n[saved] {out}")
    if first:
        print(f"[first contact] z={first['z_base_m']*1000:.1f}mm "
              f"links={first['links']} "
              f"(nut 顶部约 {(z_nut0 + spec['height']/2)*1000:.0f}mm)")
    else:
        print("[first contact] 无接触：手腕需再降低或换手指姿态/欧拉角")


if __name__ == "__main__":
    main()
