# -*- coding: utf-8 -*-
"""自动搜姿：为指定螺母尺寸（默认 M27）批量搜索 O6 手稳定抓取姿态。

思路（黑盒 + 物理判定，替代 GUI 手拖滑块）：
  1) 随机采样一组"手腕位姿(下探 x,y,z + 绕竖直轴偏航) + 六指闭合量"；
  2) 物理仿真：张开手从上方接近 → 手指闭合 → 停顿 → 手腕上提 6cm；
  3) 判定成功 = 螺母随手上移 ≥3cm 且不掉、不侧翻，结束仍有手指接触；
  4) 输出所有成功姿态（按接触质量排序），最佳保存为
     config/grasp_o6_{SIZE}_auto.yaml。

无 GUI、可后台跑。用法：
  python -X utf8 pybullet/scripts/search_grasp.py --size M27 --tries 600 --seed 1
"""
import argparse
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pybullet as p
import pybullet_data
import yaml

from fivefinger_sim import config, scene

# 各尺寸对应的关节力上限（N）：手必须有足够力夹紧螺母才能提起
_FORCE_BY_SIZE = {"M8": 1.5, "M27": 8.0, "M45": 20.0}
_LIFT_DZ = 0.06          # 上提距离 m
_SUCCESS_RISE = 0.03     # 螺母需随手上抬的米数
_OPEN_Z_ABOVE = 0.025    # 接近时手比目标高出的余量

# 采样范围（连续随机）
_DX_RANGE = (-0.010, 0.010)
_DY_RANGE = (-0.010, 0.010)
_WZ_RANGE = (0.140, 0.190)   # 腕基座 z（张开时指尖下垂约 0.13~0.155m，起始须离桌面留余量）
_YAW_RANGE = (0.0, math.pi * 5 / 6.0)   # 绕竖直轴 0~150°
_TY_RANGE = (0.0, 1.36)      # 拇指 cmc_yaw
_TP_RANGE = (0.05, 0.58)     # 拇指 cmc_pitch
_FRAC_RANGE = (0.30, 1.00)   # 四指 mcp = frac * 上限(1.6)


def _rng_lo_hi(rng, r):
    return rng.uniform(r[0], r[1])


def _close_anim(hand, target, force, steps=70):
    """从当前角平滑闭合到 target。"""
    cur = scene.get_joint_positions(hand)
    for k in range(1, steps + 1):
        a = k / steps
        # 先快后慢的 ease
        s = a * a * (3 - 2 * a)
        scene.set_hand_joints(hand, cur + (np.asarray(target) - cur) * s,
                              forces=force)
        p.stepSimulation()


def _move_hand(hand, pos, orn_euler, n_steps=1):
    """把腕基座（fixed）移动到 pos；n_steps>1 时分段小步移动。"""
    xyz = np.asarray(pos, float)
    for k in range(1, n_steps + 1):
        cur = xyz * (k / n_steps) + np.asarray(hand["base_position"]) * \
            (1 - k / n_steps)
        p.resetBasePositionAndOrientation(
            hand["id"], list(cur), p.getQuaternionFromEuler(list(orn_euler)))
        if n_steps > 1:
            p.stepSimulation()
    hand["base_position"] = xyz.copy()


def run_trial(size: str, cand: dict, force: float, log=print):
    """执行一次采样：返回评估字典。"""
    spec = config.nut_spec(size)
    nut_h = spec["height"]
    z_hand = cand["z"]
    yaw = cand["yaw"]

    # 螺母放桌面，先自然落稳
    nut = scene.load_nut(position=[0.0, 0.0, nut_h / 2 + 0.004],
                         yaw=0.0, size=size)
    scene.set_nut_friction(nut)
    for _ in range(120):
        p.stepSimulation()
    z0 = p.getBasePositionAndOrientation(nut)[0][2]

    # 手张开，从上方接近
    scene.hand_open(scene.HAND, force)
    _move_hand(scene.HAND,
               [cand["x"], cand["y"], z_hand + _OPEN_Z_ABOVE],
               [math.pi, 0.0, yaw], n_steps=1)
    for _ in range(20):
        p.stepSimulation()

    # 下探到目标高度（同时开始缓慢闭合）
    target = [cand["ty"], cand["tp"],
              cand["frac"] * 1.60, cand["frac"] * 1.60,
              cand["frac"] * 1.60, cand["frac"] * 1.60]
    cur = scene.get_joint_positions(scene.HAND)
    total = 90
    for k in range(1, total + 1):
        a = k / total
        s = a * a * (3 - 2 * a)
        zz = (z_hand + _OPEN_Z_ABOVE) + (z_hand - (z_hand + _OPEN_Z_ABOVE)) * s
        p.resetBasePositionAndOrientation(
            scene.HAND["id"], [cand["x"], cand["y"], zz],
            p.getQuaternionFromEuler([math.pi, 0.0, yaw]))
        scene.set_hand_joints(scene.HAND, cur + (np.asarray(target) - cur) * s,
                              forces=force)
        p.stepSimulation()
    scene.HAND["base_position"] = np.array([cand["x"], cand["y"], z_hand],
                                           float)

    # 停顿，让接触稳定
    for _ in range(100):
        p.stepSimulation()
    nut_before = p.getBasePositionAndOrientation(nut)[0]
    nut_rise_before = nut_before[2] - z0
    contacts_any = scene.finger_contacts_with(scene.HAND, nut, tip_only=False)
    contacts_tip = scene.finger_contacts_with(scene.HAND, nut, tip_only=True)

    # 上提
    for k in range(1, 13):
        zz = z_hand + _LIFT_DZ * (k / 12)
        p.resetBasePositionAndOrientation(
            scene.HAND["id"], [cand["x"], cand["y"], zz],
            p.getQuaternionFromEuler([math.pi, 0.0, yaw]))
        for _ in range(6):
            p.stepSimulation()
    scene.HAND["base_position"] = np.array([cand["x"], cand["y"],
                                            z_hand + _LIFT_DZ], float)
    for _ in range(120):
        p.stepSimulation()

    nut_end = p.getBasePositionAndOrientation(nut)[0]
    hand_xy = np.array([cand["x"], cand["y"]])
    nut_xy = np.array(nut_end[:2])
    rise = nut_end[2] - z0
    drift = float(np.linalg.norm(nut_xy - hand_xy))
    contact_end = scene.finger_contacts_with(scene.HAND, nut, tip_only=False)
    ok = (rise > _SUCCESS_RISE) and (len(contact_end) >= 1) and (drift < 0.04)

    p.removeBody(nut)

    return {
        "ok": ok,
        "rise": rise,
        "drift": drift,
        "tip_contacts": len(contacts_tip),
        "any_contacts": len(contacts_any),
        "contact_end": len(contact_end),
        "nut_rise_before": nut_rise_before,
        "cand": cand,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="M27")
    ap.add_argument("--tries", type=int, default=600)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    size = args.size.upper()
    spec = config.nut_spec(size)
    force = _FORCE_BY_SIZE.get(size, 8.0)

    scene.connect("DIRECT")
    ground = scene.load_ground()
    scene.HAND = scene.load_o6_hand(base_position=(0, 0, 0.2),
                                    base_orientation=[math.pi, 0, 0])
    scene.hand_open(scene.HAND, force)
    for _ in range(30):
        p.stepSimulation()

    rng = random.Random(args.seed)
    ok_list = []
    all_res = []
    t0 = time.time()
    print(f"[search] size={size} spec={spec} tries={args.tries} "
          f"force={force}N seed={args.seed}", flush=True)

    for i in range(args.tries):
        cand = {
            "x": _rng_lo_hi(rng, _DX_RANGE),
            "y": _rng_lo_hi(rng, _DY_RANGE),
            "z": _rng_lo_hi(rng, _WZ_RANGE),
            "yaw": _rng_lo_hi(rng, _YAW_RANGE),
            "ty": _rng_lo_hi(rng, _TY_RANGE),
            "tp": _rng_lo_hi(rng, _TP_RANGE),
            "frac": _rng_lo_hi(rng, _FRAC_RANGE),
        }
        try:
            res = run_trial(size, cand, force)
        except Exception as e:  # 单次失败不影响整体
            print(f"[trial {i}] 异常: {type(e).__name__}: {e}")
            res = None
        all_res.append(res)
        if res and res["ok"]:
            ok_list.append(res)
            print(f"[OK #{len(ok_list)}] trial={i} "
                  f"rise={res['rise']*1000:.0f}mm drift={res['drift']*1000:.0f}mm "
                  f"tip={res['tip_contacts']} contact={res['any_contacts']} "
                  f"cand={ {k: round(v,4) for k,v in cand.items()} }",
                  flush=True)
        if (i + 1) % 50 == 0:
            el = time.time() - t0
            rate = (i + 1) / el
            print(f"[prog] {i+1}/{args.tries}  elapsed={el:.0f}s "
                  f"({rate:.1f} trial/s) ok={len(ok_list)}", flush=True)

    p.disconnect()
    print(f"[done] tries={args.tries} ok={len(ok_list)} "
          f"({100*len(ok_list)/max(args.tries,1):.1f}%)", flush=True)

    # ---- 诊断统计：手够到螺母了吗 / 差多少 ----
    valid = [r for r in all_res if r]
    n_close_contact = sum(1 for r in valid if r["any_contacts"] > 0)
    n_hold_then_drop = sum(1 for r in valid
                           if r["contact_end"] > 0 and not r["ok"])
    n_pushed = sum(1 for r in valid
                   if r["nut_rise_before"] < -0.003)  # 闭合阶段就被往下/旁顶
    rises = sorted((r["rise"] for r in valid), reverse=True)
    top_rise = rises[0] if rises else 0.0
    med_rise = rises[len(rises) // 2] if rises else 0.0
    print(f"[stat] 有效={len(valid)} 闭合有接触={n_close_contact} "
          f"提起后又掉={n_hold_then_drop} 闭合期顶飞/压下={n_pushed}", flush=True)
    print(f"[stat] rise 最大={top_rise*1000:.0f}mm 中位={med_rise*1000:.0f}mm",
          flush=True)
    near = sorted((r for r in valid if r["contact_end"] > 0),
                  key=lambda r: -r["rise"])[:3]
    if near:
        print("[near-miss] 提起阶段仍有接触但未达标的候选:", flush=True)
        for r in near:
            print("   ",
                  {k: round(v, 4) for k, v in r["cand"].items()},
                  f"rise={r['rise']*1000:.0f}mm tip={r['tip_contacts']} "
                  f"contact_end={r['contact_end']}", flush=True)

    if not ok_list:
        print("[结果] 未找到成功姿态。建议：提高 --tries 或放宽 z/frac 范围。",
              flush=True)
        return

    # 按质量排序：接触多、漂移小优先
    ok_list.sort(key=lambda r: (-r["tip_contacts"], -r["any_contacts"],
                                r["drift"], r["rise"]))
    print(f"[top5]", flush=True)
    for r in ok_list[:5]:
        print("   ", {k: round(v, 4) for k, v in r["cand"].items()},
              f"tip={r['tip_contacts']} any={r['any_contacts']} "
              f"drift={r['drift']*1000:.1f}mm", flush=True)

    best = ok_list[0]
    save(size, best, force)
    print(f"[saved] config/grasp_o6_{size}_auto.yaml", flush=True)


def save(size: str, res: dict, force: float):
    """保存最佳姿态（含仿真关节角 + 近似 SDK 0-255）。"""
    cand = res["cand"]
    spec = config.nut_spec(size)
    joints = [
        {"joint": "thumb_cmc_yaw", "rad": cand["ty"]},
        {"joint": "thumb_cmc_pitch", "rad": cand["tp"]},
        {"joint": "index_mcp_pitch", "rad": cand["frac"] * 1.60},
        {"joint": "middle_mcp_pitch", "rad": cand["frac"] * 1.60},
        {"joint": "ring_mcp_pitch", "rad": cand["frac"] * 1.60},
        {"joint": "pinky_mcp_pitch", "rad": cand["frac"] * 1.60},
    ]
    # SDK 换算按官方 L6 固件范围（mapping.py l6_r_max），0=张开
    seq = config.O6_SDK_RAD_MAX_SEQ
    names = [j["joint"] for j in joints]
    upper = {"thumb_cmc_yaw": seq[0], "thumb_cmc_pitch": seq[1],
             "index_mcp_pitch": seq[2], "middle_mcp_pitch": seq[3],
             "ring_mcp_pitch": seq[4], "pinky_mcp_pitch": seq[5]}
    for j in joints:
        j["sdk_0_255_approx"] = int(round(
            min(1.0, j["rad"] / upper.get(j["joint"], 1.57)) * 255))
    data = {
        "size": size,
        "nut": {"across_flats_m": spec["across_flats"],
                "height_m": spec["height"]},
        "wrist_pose": {"x_m": round(cand["x"], 4), "y_m": round(cand["y"], 4),
                       "z_m": round(cand["z"], 4),
                       "yaw_rad": round(cand["yaw"], 4),
                       "roll_pitch": [math.pi, 0.0]},
        "force_N": force,
        "eval": {"rise_m": round(res["rise"], 4),
                 "drift_m": round(res["drift"], 4),
                 "tip_contacts": res["tip_contacts"],
                 "any_contacts": res["any_contacts"]},
        "joints": joints,
        "note": "自动搜姿结果；roll/pitch 手朝下。sdk 值为近似换算，"
                "真机映射待校核。",
    }
    out = config.PROJECT_ROOT / "config" / f"grasp_o6_{size}_auto.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
                   encoding="utf-8")


if __name__ == "__main__":
    main()
