# -*- coding: utf-8 -*-
"""双臂交互调试界面：滑块遥控左右臂末端位姿（IK）+ 手闭合度。

入口：python -X utf8 pybullet/tools/bimanual_tune.py   （或 run_bimanual_tune.bat）

滑块（左侧面板）：
  - L/R Arm X/Y/Z (mm)：末端目标位置，相对整机基座 base_torso_root（地面原点）
  - L/R Arm Roll/Pitch/Yaw (deg)：末端目标姿态
  - L/R Hand Close %：手闭合度（0=全开，100=按官方固件范围全闭）
末端位姿走 IK（方位瞄准 + 反馈迭代），滑块变化时才重算。

按键（先点击 3D 窗口获得焦点）：
  Z  双臂回自然下垂（零位）    S  保存当前双臂姿态    Q  退出

场景：桌面 + 黑框（内有三颗螺母 M45/M27/M8，固定不动便于练习抓取轨迹）
      + 蓝筐三格。布置尺寸均为占位值，见 bimanual.LAYOUT。
"""
import sys
import time
import math
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pybullet as p
import yaml

from fivefinger_sim import config, scene, bimanual as bi
from tools.interactive_tune import _Slider, _Button, Hud, _HUD_PX, _HUD_PX_TITLE

_OUT_CFG = config.PROJECT_ROOT / "config" / "bimanual_pose.yaml"

# 末端滑块范围（mm，相对 base_torso_root）：按臂长 0.59m 的实测可达域
# 收紧，超出域的目标会导致卡顿/跳变
_X_RANGE = (100.0, 400.0)
_Y_RANGE = (-380.0, 380.0)
_Z_RANGE = (500.0, 1100.0)


def _nut_specs_in_frame():
    """黑框内三颗螺母的摆放（练习用；占位，不压线不接触）。"""
    fx = bi.LAYOUT["table_edge_x"] + bi.LAYOUT["frame_center"][0]
    fy = bi.LAYOUT["frame_center"][1]
    return [("M45", (fx - 0.07, fy + 0.02)),
            ("M27", (fx + 0.08, fy + 0.05)),
            ("M8", (fx + 0.08, fy - 0.06))]


def main():
    scene.connect("GUI")
    ws = bi.load_workstation()
    scene.load_ground()
    bi.load_table(bi.LAYOUT)
    bi.load_frame(bi.LAYOUT)
    bi.load_basket(bi.LAYOUT)

    nut_ids = {}
    for size, pos in _nut_specs_in_frame():
        spec = config.nut_spec(size)
        nid = scene.load_nut(position=[pos[0], pos[1],
                                       spec["height"] / 2 + 0.002],
                             size=size)
        scene.set_nut_friction(nid)
        p.changeDynamics(nid, -1, mass=0.0)   # 练习模式：螺母固定
        nut_ids[size] = nid

    bi.hang(ws)
    p.setRealTimeSimulation(1)
    p.resetDebugVisualizerCamera(cameraDistance=1.4, cameraYaw=135,
                                 cameraPitch=-30,
                                 cameraTargetPosition=[0.35, 0, 0.75])

    # ---- 滑块 ----
    S = {}
    defaults = {"left": (280, 350, 850), "right": (280, -350, 850)}
    for side, pre in (("left", "L"), ("right", "R")):
        dx, dy, dz = defaults[side]
        S[f"{side}_x"] = _Slider(f"{pre} Arm X (mm)", *_X_RANGE, dx)
        S[f"{side}_y"] = _Slider(f"{pre} Arm Y (mm)", *_Y_RANGE, dy)
        S[f"{side}_z"] = _Slider(f"{pre} Arm Z (mm)", *_Z_RANGE, dz)
        S[f"{side}_r"] = _Slider(f"{pre} Arm Roll (deg)", -180, 180, 180)
        S[f"{side}_p"] = _Slider(f"{pre} Arm Pitch (deg)", -120, 120, 0)
        S[f"{side}_w"] = _Slider(f"{pre} Arm Yaw (deg)", -180, 180, 0)
    for side, pre in (("left", "L"), ("right", "R")):
        S[f"{side}_h"] = _Slider(f"{pre} Hand Close %", 0, 100, 0)

    hud = Hud()
    last_ee = {"left": None, "right": None}
    last_hand = {"left": None, "right": None}
    err_disp = {"left": None, "right": None}
    nut_drift = {}

    print(__doc__)
    print("[info] 滑块拖动即走 IK；Z 归零 / S 保存 / Q 退出。"
          "螺母固定（练习模式）。", flush=True)

    def ee_target(side):
        return [S[f"{side}_x"].read() / 1000.0,
                S[f"{side}_y"].read() / 1000.0,
                S[f"{side}_z"].read() / 1000.0]

    def ee_orn(side):
        return p.getQuaternionFromEuler([
            math.radians(S[f"{side}_r"].read()),
            math.radians(S[f"{side}_p"].read()),
            math.radians(S[f"{side}_w"].read())])

    # 滑块给出"目标点"；arm_ik_step 内部把末端向目标每帧最多推进 2cm，
    # 无传送、电机限速（≤3 rad/s，官方范围 0~20 内），不可达时停在边界
    def apply_arm(side):
        err_m = bi.arm_ik_step(ws, side, ee_target(side), ee_orn(side))
        return err_m * 1000.0   # mm

    def apply_hand(side):
        pct = S[f"{side}_h"].read() / 100.0
        vals = [pct * r for r in config.O6_SDK_RAD_MAX_SEQ]
        bi.set_hand(ws, side, vals, forces=60.0)

    keys_prev = set()
    try:
        while True:
            # ---- 控制循环：路径点持续向滑块目标推进 ----
            for side in ("left", "right"):
                vals = tuple(S[f"{side}_{k}"].read()
                             for k in ("x", "y", "z", "r", "p", "w"))
                last_ee[side] = vals
                err_disp[side] = apply_arm(side)
                hp = S[f"{side}_h"].read()
                if last_hand[side] is None or abs(hp - last_hand[side]) > 0.5:
                    last_hand[side] = hp
                    apply_hand(side)

            # ---- 数据 ----
            for size, nid in nut_ids.items():
                nz = p.getBasePositionAndOrientation(nid)[0]
                nut_drift[size] = (round(nz[0] * 1000, 1),
                                   round(nz[1] * 1000, 1))

            # ---- HUD ----
            hud.draw("hdr", "[Z]zero [S]save [Q]quit   BIMANUAL TUNE",
                     0.012, 0.015, (0, 0, 0), _HUD_PX_TITLE)
            for i, side in enumerate(("left", "right")):
                pos, _ = bi.ee_pose(ws, side)
                col = (0, 0.45, 0) if err_disp[side] < 5 else (0.75, 0.3, 0)
                hud.draw(f"arm{i}",
                         f"{side[:1].upper()}EE x{pos[0]*1000:+7.1f} "
                         f"y{pos[1]*1000:+7.1f} z{pos[2]*1000:+7.1f} "
                         f"err{err_disp[side]:5.1f}mm",
                         0.012, 0.055 + 0.04 * i, col, _HUD_PX)
            hud.draw("nuts",
                     "nuts: " + "  ".join(
                         f"{k}@({v[0]},{v[1]})" for k, v in nut_drift.items()),
                     0.012, 0.14, (0, 0.25, 0.6), _HUD_PX)

            # ---- 键盘 ----
            keys = p.getKeyboardEvents()
            pressed = {k for k, st in keys.items()
                       if st & p.KEY_WAS_TRIGGERED}
            if ord("q") in pressed:
                break
            if ord("z") in pressed and "z" not in keys_prev:
                bi.hang(ws)
                last_ee["left"] = last_ee["right"] = None
                print("[zero] 双臂归零", flush=True)
            if ord("s") in pressed and "s" not in keys_prev:
                data = {"note": "bimanual_tune 保存的双臂姿态",
                        "arms": {}}
                for side in ("left", "right"):
                    sol = [round(p.getJointState(ws["id"], j)[0], 4)
                           for j in ws["arm_idx"][side]]
                    data["arms"][side] = {
                        "ee_target_mm": [round(S[f"{side}_{k}"].read(), 1)
                                         for k in ("x", "y", "z")],
                        "rpy_deg": [round(S[f"{side}_{k}"].read(), 1)
                                    for k in ("r", "p", "w")],
                        "joints_rad": sol,
                        "hand_close_pct": round(S[f"{side}_h"].read(), 1),
                    }
                _OUT_CFG.parent.mkdir(parents=True, exist_ok=True)
                _OUT_CFG.write_text(
                    yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
                    encoding="utf-8")
                print(f"[saved] {_OUT_CFG}", flush=True)
            keys_prev = pressed

            time.sleep(0.016)
    except KeyboardInterrupt:
        pass
    finally:
        p.disconnect()
        print("exit.")


if __name__ == "__main__":
    main()
