# -*- coding: utf-8 -*-
"""M1 冒烟测试（无头 DIRECT）：验证场景加载、关节表、mimic 联动、物理稳定。

用法：python pybullet/scripts/m1_smoke_test.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pybullet as p

from fivefinger_sim import config
from fivefinger_sim import scene


def main():
    print("=== M1 冒烟测试开始 ===")
    s = scene.build_m1_scene(mode="DIRECT",
                             hand_pose=(0.0, 0.0, 0.22),
                             nut_xy=(0.0, 0.0), nut_z=0.015)
    hand = s["hand"]
    nut = s["nut"]

    # 1) 关节表完整性
    print("\n[1] 关节映射检查")
    print("  手 side:", hand["side"])
    print("  主动关节:", hand["names"])
    lo, up = scene.actuated_limits(hand)
    print("  限位 lower:", lo)
    print("  限位 upper:", up)
    print("  mimic 计划数:", len(hand["mimic_plan"]))
    tip_missing = [t for t in hand["tip_by_name"]
                   if hand["tip_by_name"].get(t) is None]
    assert not tip_missing, f"缺少指尖 link: {tip_missing}"
    print("  指尖 link:", hand["tip_by_name"])

    # 2) 螺母下落稳定（桌面 z=0，螺母半高 ≈0.00325）
    print("\n[2] 物理：螺母下落")
    for _ in range(240 * 2):
        p.stepSimulation()
    nut_pos = np.asarray(p.getBasePositionAndOrientation(nut)[0])
    print(f"  螺母静止 z = {nut_pos[2]:.4f} m（期望 ≈0.0033）")
    assert abs(nut_pos[2] - config.NUT_SPEC["height"] / 2) < 0.002, "螺母未落稳"

    # 3) 手固定底座：位置恒定不动
    print("\n[3] 手固定底座检查")
    z1 = p.getBasePositionAndOrientation(hand["id"])[0][2]
    for _ in range(240):
        p.stepSimulation()
    z2 = p.getBasePositionAndOrientation(hand["id"])[0][2]
    print(f"  底座 z 两次采样: {z1:.4f} -> {z2:.4f}（应不变）")
    assert abs(z2 - z1) < 1e-6, "手底座仍在移动（固定失败）"

    # 4) 关节动作 + mimic 联动
    print("\n[3] mimic 随动检查（发主动关节，看 dip 是否跟随）")
    mid = [0.6, 0.3, 0.8, 0.8, 0.8, 0.8]  # 各主动关节中位
    scene.set_hand_joints(hand, mid)
    for _ in range(240):
        p.stepSimulation()

    states = p.getJointStates(hand["id"],
                              [hand["joint_by_name"][n] for n in hand["names"]])
    print("  主动关节目标:", mid)
    print("  主动关节实际:", [round(st[0], 4) for st in states])

    mimic_map = config.o6_mimic_map(hand["side"])
    for dip, (parent, mult, off) in mimic_map.items():
        pid = hand["joint_by_name"][parent]
        did = hand["joint_by_name"][dip]
        pv = p.getJointState(hand["id"], pid)[0]
        dv = p.getJointState(hand["id"], did)[0]
        expect = mult * pv + off
        print(f"  {dip}: 实际 {dv:.4f}, 期望 {expect:.4f}, 差 {abs(dv-expect):.4f}")
        assert abs(dv - expect) < 0.05, f"{dip} 未跟随 mimic"

    # 5) 指尖位置
    print("\n[4] 指尖世界坐标（检查手指朝下）")
    tips = scene.get_fingertip_poses(hand)
    for name, pos in tips.items():
        print(f"  {name:24s} xyz=({pos[0]:+.3f},{pos[1]:+.3f},{pos[2]:+.3f})")

    # 6) 接触接口（此时应无接触）
    print("\n[5] 接触接口")
    cs = scene.finger_contacts_with(hand, nut)
    print("  手指-螺母接触点数:", len(cs))

    # 7) 多规格：M27 螺母加载与落稳（资产按 spec 标记自动生成/更新）
    print("\n[6] M27 规格：加载与落稳")
    spec27 = config.nut_spec("M27")
    nut27 = scene.load_nut(position=[0.05, 0,
                                    spec27["height"] / 2 + 0.002],
                           size="M27")
    for _ in range(240):
        p.stepSimulation()
    z27 = p.getBasePositionAndOrientation(nut27)[0][2]
    print(f"  M27 静止 z = {z27:.4f} m（期望 ≈{spec27['height']/2:.4f}）")
    assert abs(z27 - spec27["height"] / 2) < 0.002, "M27 未落稳"
    assert not scene.finger_contacts_with(hand, nut27)
    print("  M27 OK")

    p.disconnect()
    print("\n=== M1 冒烟测试通过 ===")


if __name__ == "__main__":
    main()
