# -*- coding: utf-8 -*-
"""双臂冒烟测试：整机载入、零位下垂、IK 精度、可达性、道具与手。

用法：
  python -X utf8 pybullet/scripts/bimanual_smoke_test.py          # 无头
  python -X utf8 pybullet/scripts/bimanual_smoke_test.py --gui    # 可视化
"""
import sys
import math
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pybullet as p

from fivefinger_sim import scene, bimanual as bi

assert "--gui" in sys.argv or True
GUI = "--gui" in sys.argv


def main():
    scene.connect("GUI" if GUI else "DIRECT")
    ws = bi.load_workstation()
    ground = scene.load_ground()
    table = bi.load_table(bi.LAYOUT)
    frame = bi.load_frame(bi.LAYOUT)
    basket = bi.load_basket(bi.LAYOUT)

    # 1) 零位 = 自然下垂
    bi.hang(ws)
    for _ in range(10):
        p.stepSimulation()
    pl, pr = bi.ee_pose(ws, "left"), bi.ee_pose(ws, "right")
    print(f"[1] 零位末端  left z={pl[0][2]:.3f}  right z={pr[0][2]:.3f} "
          f"(挂装高 1.2m，下垂应显著更低)")
    assert pl[0][2] < 0.75 and pr[0][2] < 0.75, "零位不是下垂姿态"

    # 2) IK 精度：两侧各到一个目标点（桌面高度）
    print("[2] IK 精度")
    targets = {
        "left": [bi.LAYOUT["table_edge_x"] + 0.08,
                 bi.LAYOUT["frame_center"][1] + 0.05,
                 bi.LAYOUT["table_height"] + 0.10],
        "right": [bi.LAYOUT["table_edge_x"] + 0.08,
                  bi.LAYOUT["basket_center"][1] - 0.05,
                  bi.LAYOUT["table_height"] + 0.10],
    }
    for side, tgt in targets.items():
        sol = bi.arm_ik(ws, side, tgt)   # 纯位置：接近段的到位精度
        for j, v in zip(ws["arm_idx"][side], sol):
            p.resetJointState(ws["id"], j, v)
        pos, _ = bi.ee_pose(ws, side)
        err = float(np.linalg.norm(pos - np.asarray(tgt)))
        lo_up = ws["arm_limits"][side]
        in_limit = all(lo - 1e-6 <= v <= hi + 1e-6
                       for v, (lo, hi) in zip(sol, lo_up))
        print(f"  {side}: 目标={[round(v,3) for v in tgt]} "
              f"误差={err*1000:.2f}mm 限位内={in_limit}")
        assert err < 0.005 and in_limit, f"{side} IK 误差过大"

    # 2b) 姿态可达性扫描：M27 抓取姿态（侧倾 91°）在不同偏航下能否实现
    print("[2b] 抓取姿态（rpy=180/91/yaw）偏航扫描 @ 左臂框中心上方")
    for yaw_deg in range(0, 360, 45):
        orn = p.getQuaternionFromEuler(
            [math.pi, 1.5873, math.radians(yaw_deg)])
        sol = bi.arm_ik(ws, "left", targets["left"], orn)
        for j, v in zip(ws["arm_idx"]["left"], sol):
            p.resetJointState(ws["id"], j, v)
        pos, _ = bi.ee_pose(ws, "left")
        err = float(np.linalg.norm(pos - np.asarray(targets["left"])))
        print(f"  yaw={yaw_deg:3d}°: 位置误差 {err*1000:6.1f}mm"
              f"{'  可用' if err < 0.02 else ''}")

    # 3) 可达性：黑框 / 暂放点 / 蓝筐（抓取接近高度 = 桌面上方 5cm；
    #    贴桌面高度在占位布局下处于可达边界，见测试尾注）
    print("[3] 可达性（桌面上方 5cm，占位布局）")
    L = bi.LAYOUT

    # 语义坐标：桌面点 = 桌近沿 + 沿桌长偏移
    def table_pt(dx_along, y, dz=0.05):
        return [L["table_edge_x"] + dx_along, y, L["table_height"] + dz]

    pts = {
        "黑框中心(left)": table_pt(L["frame_center"][0], L["frame_center"][1]),
        "暂放点(left)": table_pt(L["staging"][0], L["staging"][1]),
        "暂放点(right)": table_pt(L["staging"][0], L["staging"][1]),
        "蓝筐中心(right)": table_pt(L["basket_center"][0], L["basket_center"][1]),
        "边界参考:贴桌面暂放点(left)":
            table_pt(L["staging"][0], L["staging"][1], dz=0.0),
    }
    for label, tgt in pts.items():
        side = "left" if "left" in label else "right"
        sol = bi.arm_ik(ws, side, tgt)
        for j, v in zip(ws["arm_idx"][side], sol):
            p.resetJointState(ws["id"], j, v)
        pos, _ = bi.ee_pose(ws, side)
        err = float(np.linalg.norm(pos - np.asarray(tgt)))
        reach = err < 0.01
        print(f"  {label}: 目标xy=({tgt[0]:.2f},{tgt[1]:+.2f}) "
              f"误差={err*1000:5.1f}mm -> {'可达' if reach else '不可达'}")

    # 4) 手：张开/半闭（sim 从简）
    for side in ("left", "right"):
        bi.set_hand(ws, side, [0.0] * 6)
    for _ in range(60):
        p.stepSimulation()
    bi.set_hand(ws, "right", bi.hand_sdk_to_rad([120, 120, 120, 120, 120, 120]))
    for _ in range(120):
        p.stepSimulation()
    print("[4] 手开合指令执行无异常")

    # 5) 物理稳定性：回零位再跑一段，整机（固定基座）不动
    bi.hang(ws)
    z0 = p.getBasePositionAndOrientation(ws["id"])[0]
    for _ in range(240):
        p.stepSimulation()
    z1 = p.getBasePositionAndOrientation(ws["id"])[0]
    assert np.allclose(z0, z1, atol=1e-6), "基座漂移"
    print("[5] 基座固定无漂移")

    print("\n=== 双臂冒烟测试通过 ===")
    if GUI:
        input("GUI 演示中，回车退出...")
    p.disconnect()


if __name__ == "__main__":
    main()
