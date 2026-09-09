# -*- coding: utf-8 -*-
"""姿态精修：把 GUI 里"差一点"的抓取姿态用数值搜索收敛到真解。

场景：你在 GUI 里调出一个接近成功的姿态（存了 YAML 或手抄了角度），
但下探深度/水平偏移没对准——螺母被拨动但抓不起来。本脚本对该姿态做
**模式搜索**（Hooke-Jeeves 风格坐标下降 + 步长收缩）：

  1. 先用开手快速下探找首接触高度，作为 z 的搜索起点；
  2. 以"验抓得分"为目标做坐标轮换搜索：z → x → y → z ...，
     每个坐标尝试 ±步长，有改进就移动；整轮无改进则步长减半；
  3. 目标得分 = 上提 6cm 后螺母升幅(mm)（主）+ 末端接触数（次），
     成功判据与 GUI 验抓一致（rise ≥ 20mm 且保持接触）；
  4. 收敛后把最优姿态写入 config/grasp_o6_<规格>_refined.yaml。

目标函数是接触动力学（不可微、不连续），因此用免梯度的模式搜索；
运动学/动力学全部复用 sim.scene，试验流程与 search_grasp 一致。

用法（在项目根目录）：
  python -X utf8 pybullet/scripts/refine_grasp.py --size M27 \
      --pose config/grasp_o6_interactive_m27.yaml
  python -X utf8 pybullet/scripts/refine_grasp.py --size M27 \
      --angles "0.26,0.15,1.44,1.6,1.6,0.96"   # 直接给 6 关节弧度
可选：--x0 --y0 --z0 指定腕部起点（米）；--max-trials 限制评估次数。
"""
import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pybullet as p
import yaml

from fivefinger_sim import config, scene

_LIFT = 0.06            # 验抓上抬高度 m
_MIN_RISE = 0.02        # 成功判据：螺母升幅
_DESCENT = 0.03         # 从起点到目标深度的下探行程 m


def load_pose(args, size):
    """返回 (angles_rad, wrist0)。来源优先级：YAML > --angles > 尝试记录。"""
    spec = config.nut_spec(size)
    if args.pose:
        data = yaml.safe_load(Path(args.pose).read_text(encoding="utf-8"))
        wp = data["wrist_pose"]
        wrist0 = [wp["x_m"], wp["y_m"], wp["z_m"],
                  wp.get("roll_rad", math.pi), wp.get("pitch_rad", 0.0),
                  wp.get("yaw_rad", 0.0)]
        angles = [j["rad"] for j in data["joints"]]
        return angles, wrist0
    if args.angles:
        angles = [float(v) for v in args.angles.split(",")]
        assert len(angles) == 6, "--angles 需要 6 个弧度值"
        orn = [float(v) for v in args.orn.split(",")]
        assert len(orn) == 3, "--orn 需要 3 个弧度值"
        return angles, [args.x0, args.y0, args.z0, *orn]
    # 从 GUI 验抓尝试记录读（失败的尝试也记录了姿态）：
    # 取 rise 最高的那次尝试，转换为弧度与腕部位姿
    attempts = (config.PROJECT_ROOT / "data"
                / f"gui_attempts_{size}.csv")
    if attempts.exists():
        import csv as _csv
        rows = list(_csv.DictReader(attempts.open(encoding="utf-8")))
        if rows:
            best = max(rows, key=lambda r: float(r["rise_max_mm"]))
            lo6 = [0.0] * 6
            up6 = [1.36, 0.58, 1.6, 1.6, 1.6, 1.6]
            angles = [lo6[i] + float(best[f"f{i+1}_pct"]) / 100.0
                      * (up6[i] - lo6[i]) for i in range(6)]
            wrist0 = [float(best["x_mm"]) / 1000.0,
                      float(best["y_mm"]) / 1000.0,
                      float(best["z_base_mm"]) / 1000.0,
                      math.pi, 0.0, 0.0]
            print(f"[pose] 来自尝试记录 {attempts.name}："
                  f"rise={best['rise_max_mm']}mm 那次", flush=True)
            return angles, wrist0
    raise SystemExit("需要 --pose <yaml>、--angles 或 data/gui_attempts_"
                     f"{size}.csv 中至少一条记录")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="M27")
    ap.add_argument("--side", default=None, choices=["left", "right"],
                    help="左手/右手（默认按 --pose 记录或右手）")
    ap.add_argument("--pose", default=None, help="GUI 保存的 YAML 路径")
    ap.add_argument("--angles", default=None, help="6 关节弧度，逗号分隔")
    ap.add_argument("--x0", type=float, default=0.0)
    ap.add_argument("--y0", type=float, default=0.0)
    ap.add_argument("--z0", type=float, default=None,
                help="腕部起始高度（米）；缺省时用开手探针自动定")
    ap.add_argument("--orn", default="3.14159,0,0",
                    help="手姿态 rpy 弧度（--angles 模式用），逗号分隔")
    ap.add_argument("--nut-yaw", type=float, default=0.0,
                    help="螺初始偏航（度）；捏合轴需对齐螺母平面")
    ap.add_argument("--max-trials", type=int, default=420,
                    help="总评估次数预算（粗网格 336 + 模式搜索）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    size = args.size.upper()
    spec = config.nut_spec(size)
    force = {"M8": 1.5, "M27": 8.0, "M45": 20.0}.get(size, 8.0)

    angles, wrist0 = load_pose(args, size)
    x, y, z = wrist0[0], wrist0[1], wrist0[2]
    orn = wrist0[3:]
    yaw_nut = args.nut_yaw

    scene.connect("DIRECT")
    scene.load_ground()
    side = args.side
    if side is None and args.pose:
        try:
            side = yaml.safe_load(Path(args.pose).read_text(
                encoding="utf-8")).get("side")
        except Exception:
            side = None
    side = (side or "right").lower()
    hand = scene.load_o6_hand(base_position=(x, y, z + 0.1),
                              base_orientation=orn, side=side)
    print(f"[refine] side={side}", flush=True)
    lo, up = scene.actuated_limits(hand)

    nut = None

    def reset_world():
        """清掉旧螺母，重新放一颗并落稳；返回初始螺母 z。"""
        nonlocal nut
        if nut is not None:
            p.removeBody(nut)
        nut = scene.load_nut(position=[0, 0, spec["height"]/2 + 0.004],
                             yaw=math.radians(yaw_nut), size=size)
        scene.set_nut_friction(nut)
        for _ in range(120):
            p.stepSimulation()
        return p.getBasePositionAndOrientation(nut)[0][2]

    def trial(z_t, dx, dy):
        """完整试验：张开→下探闭合→停顿→上提。返回 (rise, n_contact_end)。"""
        z_nut0 = reset_world()
        scene.hand_open(hand, force)
        p.resetBasePositionAndOrientation(
            hand["id"], [x + dx, y + dy, z_t + _DESCENT],
            p.getQuaternionFromEuler(list(orn)))
        for _ in range(20):
            p.stepSimulation()
        cur = scene.get_joint_positions(hand)
        target = np.asarray(angles, float)
        for k in range(1, 91):
            s = (k / 90) ** 2 * (3 - 2 * k / 90)
            zz = (z_t + _DESCENT) + (z_t - (z_t + _DESCENT)) * s
            p.resetBasePositionAndOrientation(
                hand["id"], [x + dx, y + dy, zz],
                p.getQuaternionFromEuler(list(orn)))
            scene.set_hand_joints(hand, cur + (target - cur) * s, forces=force)
            p.stepSimulation()
        for _ in range(100):
            p.stepSimulation()
        for k in range(1, 13):
            zz = z_t + _LIFT * k / 12
            p.resetBasePositionAndOrientation(
                hand["id"], [x + dx, y + dy, zz],
                p.getQuaternionFromEuler(list(orn)))
            for _ in range(6):
                p.stepSimulation()
        for _ in range(120):
            p.stepSimulation()
        nz = p.getBasePositionAndOrientation(nut)[0][2]
        rise = nz - z_nut0
        n_end = len(scene.finger_contacts_with(hand, nut, tip_only=False))
        return rise, n_end

    n_trials = 0
    reset_world()   # probe 需要螺母在场

    def score(z_t, dx, dy, ny):
        nonlocal n_trials, yaw_nut
        yaw_nut = ny
        n_trials += 1
        rise, n_end = trial(z_t, dx, dy)
        print(f"  [{n_trials:3d}] z={z_t*1000:6.1f} x={dx*1000:+5.1f} "
              f"y={dy*1000:+5.1f} yaw={ny:+6.1f} -> rise={rise*1000:+7.1f}mm "
              f"contact={n_end}{'  ***' if rise >= _MIN_RISE else ''}",
              flush=True)
        return rise + 0.01 * n_end, rise, n_end

    # ---- 阶段 0：开手快速找首接触高度，定 z 起点 ----
    print(f"[refine] size={size} angles={[round(a, 3) for a in angles]}",
          flush=True)
    z_probe = None
    scene.hand_open(hand, force)
    z_top = max(args.z0 or 0.0, z, wrist0[2]) + 0.04
    for zz in np.arange(z_top, 0.03, -0.002):
        p.resetBasePositionAndOrientation(
            hand["id"], [x, y, float(zz)],
            p.getQuaternionFromEuler(list(orn)))
        for _ in range(6):
            p.stepSimulation()
        cs = scene.finger_contacts_with(hand, nut, tip_only=False)
        if cs:
            z_probe = float(zz)
            print(f"[probe] 开手首接触 z={z_probe*1000:.1f}mm "
                  f"links={sorted({c['link'] for c in cs})}", flush=True)
            break
    if z_probe is None:
        z_probe = args.z0
        print("[probe] 开手未接触，用 --z0 作为起点", flush=True)
    # 优先级：显式 --z0 > YAML 里的腕高 > 开手探针首接触上方 1.5cm
    z = (args.z0 if args.z0 is not None
         else (wrist0[2] if args.pose else z_probe + 0.015))
    print(f"[refine] 搜索起点 z={z*1000:.1f}mm", flush=True)

    # ---- 阶段 1：粗网格系统覆盖邻域（接触动力学有噪声，纯贪心
    #      会被 ±0.5mm 的评分波动带偏，先用网格保证覆盖） ----
    t0 = time.time()
    best_pos = None
    best_score = best_rise = best_n = -1.0
    for dz_mm in (-9, -6, -3, 0, 3, 6, 9):
        for gx_mm in (-9, -6, -3, 0, 3, 6, 9, 12):
            for gy_mm in (-9, -6, -3, 0, 3, 6):
                if n_trials >= args.max_trials:
                    break
                sc, rise, n_end = score(z + dz_mm / 1000.0,
                                        gx_mm / 1000.0, gy_mm / 1000.0,
                                        yaw_nut)
                if sc > best_score:
                    best_score, best_rise, best_n = sc, rise, n_end
                    best_pos = [z + dz_mm / 1000.0,
                                gx_mm / 1000.0, gy_mm / 1000.0, yaw_nut]
    print(f"[refine] 网格完成 {n_trials} 次，best rise="
          f"{best_rise*1000:.1f}mm @ z={best_pos[0]*1000:.1f} "
          f"x={best_pos[1]*1000:+.1f} y={best_pos[2]*1000:+.1f}", flush=True)
    if best_rise >= _MIN_RISE:
        print("[refine] 网格阶段已达成功判据", flush=True)

    # ---- 阶段 2：从网格最优点做模式搜索（坐标轮换 + 步长收缩） ----
    steps = [0.0015, 0.00075, 0.00075, 7.5]   # z, x, y, nut_yaw
    while n_trials < args.max_trials and steps[0] >= 0.00025:
        improved = False
        for axis in range(3):
            for sgn in (+1, -1):
                if n_trials >= args.max_trials:
                    break
                cand = list(best_pos)
                cand[axis] += sgn * steps[axis]
                sc, rise, n_end = score(*cand)
                if sc > best_score:
                    best_score, best_rise, best_n = sc, rise, n_end
                    best_pos = cand
                    improved = True
                    break   # 沿该轴继续用同方向扩展
            else:
                continue
            # 同方向成功后沿同轴再推进一步（线性搜索）
            while n_trials < args.max_trials:
                cand = list(best_pos)
                cand[axis] += sgn * steps[axis]
                sc, rise, n_end = score(*cand)
                if sc > best_score:
                    best_score, best_rise, best_n = sc, rise, n_end
                    best_pos = cand
                else:
                    break
        if not improved:
            steps = [s / 2 for s in steps]
            print(f"[refine] 无改进，步长收缩 -> "
                  f"{[round(s*1e6, 1) for s in steps[:3]]}um, "
                  f"{round(steps[3], 2)}deg", flush=True)
        if best_rise >= _MIN_RISE:
            print(f"[refine] 达成成功判据（rise {best_rise*1000:.1f}mm），"
                  "继续精修至步长用尽", flush=True)

    ok = best_rise >= _MIN_RISE
    verdict = ("SUCCESS" if ok else
                "FAIL: 邻域内无可行解，建议换手指姿态"
                "或加大 --max-trials")
    print(f"\n[refine] 完成：trials={n_trials} 用时 {time.time()-t0:.0f}s",
          flush=True)
    print(f"[refine] best z={best_pos[0]*1000:.2f}mm "
          f"x={best_pos[1]*1000:+.2f}mm y={best_pos[2]*1000:+.2f}mm "
          f"rise={best_rise*1000:+.1f}mm contact={best_n} -> {verdict}",
          flush=True)

    # ---- 保存精修结果 ----
    out = (Path(args.out) if args.out else
           config.PROJECT_ROOT / "config"
           / f"grasp_o6_{size}_{side}_refined.yaml")
    wp_x, wp_y, wp_z = (x + best_pos[1], y + best_pos[2], best_pos[0])
    # 姿态描述（人可读）+ 参数（机器可读）
    joints_desc = [{"joint": nm, "rad": round(float(a), 4),
                    "deg": round(math.degrees(a), 1)}
                   for nm, a in zip(hand["names"], angles)]
    desc = (
        f"腕部 ({wp_x*1000:.1f}, {wp_y*1000:.1f}, {wp_z*1000:.1f}) mm，"
        f"姿态 rpy ({math.degrees(orn[0]):.0f}, {math.degrees(orn[1]):.0f}, "
        f"{math.degrees(orn[2]):.0f}) deg；螺母偏航 {best_pos[3]:.1f} deg；"
        f"关节角见 joints；验抓 rise {best_rise*1000:.1f} mm、"
        f"末端接触 {best_n} 个 link（pattern search {n_trials} 次评估）")
    data = {
        "size": size,
        "description": desc,
        "nut": {"across_flats_m": spec["across_flats"],
                "height_m": spec["height"]},
        "wrist_pose": {"x_m": round(wp_x, 4),
                       "y_m": round(wp_y, 4),
                       "z_m": round(wp_z, 4),
                       "roll_rad": round(orn[0], 4),
                       "pitch_rad": round(orn[1], 4),
                       "yaw_rad": round(orn[2], 4)},
        "joints": joints_desc,
        "nut_yaw_deg": round(best_pos[3], 1),
        "eval": {"rise_m": round(best_rise, 4),
                 "contact_end": best_n,
                 "trials": n_trials},
        "note": "refine_grasp 模式搜索收敛结果；在 GUI 保存的姿态基础上"
                "数值精修 z/x/y",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
                   encoding="utf-8")
    print(f"[saved] {out}", flush=True)
    p.disconnect()


if __name__ == "__main__":
    main()
