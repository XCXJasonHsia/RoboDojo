# -*- coding: utf-8 -*-
"""双臂三螺母任务流程仿真：大→中→小 全链路（规划/执行分离）。

任务（docs/任务描述.txt）：盒内三颗螺母随机平放，按大→中→小顺序
抓取，经暂放点交接（左臂取→暂放，右臂暂放→入筐对应格）。

架构（2026-09-07 定型）：
  规划期：逐关键帧解"掌心朝下 + 指尖位置"IK（内部含 reset 传送，
          允许；上一帧的解作下一帧暖启动）。关键帧含每颗螺母的
          取-运-放循环（含抬升帧、弧线途径点）。
  执行期：清回 K0 后指尖沿规划路径逐帧增量跟踪（无传送、无逐帧
          多重起点），路径安全由构造保证，对任意坐标泛化。
  抓/放：constraint 附着占位（指尖到抓取高度→FIXED 约束把螺母
          刚性挂到手上；悬停高度解除约束→螺母落入格内，手不进筐）。
          真实手型抓取解（M27 已有，M45/M8 待做）后续替换。

CLI：--hover（默认 0.18，保证附着螺母飞越筐壁余量）、--gui、
     --out-prefix、--pace-fps。

输出：关键帧 YAML + 稠密轨迹 CSV + 运行日志（含每段到位误差、
接触汇总、入格判定、违规检测）。
"""
import argparse
import csv
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pybullet as p
import yaml

from fivefinger_sim import config, scene, bimanual as bi

DT = 1.0 / 240.0
GRASP_GAP = 0.09   # 抓取时指尖在螺母顶上方的高度（拇指清盒壁用）


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hover", type=float, default=0.18,
                    help="悬停高度（m，默认 0.18：附着螺母飞越筐壁"
                         "顶 0.81m 需要的余量）")
    ap.add_argument("--pace-fps", type=int, default=None,
                    help="回放限速（帧/秒）；--gui 缺省 30，无头缺省 0")
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--out-prefix", default="data/bimanual_flow")
    return ap.parse_args()


def main():
    args = parse_args()
    hover = args.hover
    log_path = Path(args.out_prefix + "_last_run.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = log_path.open("w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_f.write(str(msg) + chr(10))
        log_f.flush()

    pace_fps = args.pace_fps if args.pace_fps is not None else (
        30 if args.gui else 0)
    L = bi.LAYOUT
    table_z = L["table_height"]
    box_x = L["table_edge_x"] + L["frame_center"][0]   # 盒中心 x（绝对）
    log(f"[task] hover={hover}m 布局：盒 x={box_x} 格y={L['frame_cells_y']} "
        f"筐格y={L['basket_cells_y']} 暂放={L['staging']}")

    scene.connect("GUI" if args.gui else "DIRECT")
    ws = bi.load_workstation()
    scene.load_ground()
    prop_ids = {}
    prop_ids[bi.load_table(L)] = "table"
    for bid in bi.load_frame(L):
        prop_ids[bid] = "frame"
    for bid in bi.load_basket(L):
        prop_ids[bid] = "basket"

    # 三颗螺母：大→中→小；演示摆位 M45/M27/M8 对应盒格/筐格
    NUT_ORDER = ["M45", "M27", "M8"]
    nuts = []
    for i, size in enumerate(NUT_ORDER):
        spec = config.nut_spec(size)
        cell_y = L["frame_cells_y"][i]
        nut_id = scene.load_nut(position=[box_x, cell_y,
                                          table_z + spec["height"] / 2],
                                size=size)
        scene.set_nut_friction(nut_id)
        prop_ids[nut_id] = f"nut_{size}"
        nuts.append({"size": size, "id": nut_id, "h": spec["height"],
                     "target": [box_x, cell_y], "final": [box_x,
                                                          L["basket_cells_y"][i]]})
        log(f"[nut] {size} 盒格 y={cell_y} → 筐格 y={L['basket_cells_y'][i]}")

    # 双臂自然下垂 + 手掌摊平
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

    state = {"step": 0}

    def snapshot():
        snap = {}
        for side in ("left", "right"):
            pos, quat = bi.ee_pose(ws, side)
            rpy = p.getEulerFromQuaternion(list(quat))
            joints = [round(p.getJointState(ws["id"], j)[0], 5)
                      for j in ws["arm_idx"][side]]
            tip = np.asarray(p.getLinkState(
                ws["id"], ws["tip_index"][side])[0], float)
            snap[side] = {
                "ee_pos_m": [round(float(v), 5) for v in pos],
                "ee_rpy_rad": [round(float(v), 5) for v in rpy],
                "joints_rad": [float(v) for v in joints],
                "index_tip_m": [round(float(v), 5) for v in tip],
            }
        return snap

    def dense_row(phase):
        snap = snapshot()
        row = {"t": round(state["step"] * DT, 4), "phase": phase}
        for side in ("left", "right"):
            for field, vec in snap[side].items():
                for i, v in enumerate(vec):
                    row[f"{side}_{field}_{i}"] = v
        csv_rows.append(row)

    keyframes, csv_rows = [], []

    def record_kf(name, action=None):
        kf = {"name": name, "step": state["step"], "arms": snapshot()}
        if action:
            kf["action"] = action
        keyframes.append(kf)
        if pace_fps > 0:   # 关键帧停留：抓/放动作加长，方便观察
            time.sleep(1.5 if action else 0.6)
        log(f"[kf] {name}" + (f"  action={action}" if action else ""))

    # ---- 规划阶段 ----
    # 要点同单螺母版：IK 传送集中在规划期（求解后恢复关节状态，
    # GUI 中双臂保持静止）；暖启动保证解序列连续；规划前 hang()
    # 复位（清掉可能的探测传送）。
    t_plan0 = time.perf_counter()
    log("[plan] 规划期开始（GUI 中双臂保持静止，执行期才开始运动）")
    bi.hang(ws)
    for side in ("left", "right"):
        bi.set_hand_flat(ws, side)
    for _ in range(60):
        p.stepSimulation()
    ws["palm_warm"] = {}

    hover_z = table_z + hover
    stg = [L["table_edge_x"] + L["staging"][0], L["staging"][1]]
    stg_hover = [stg[0], stg[1], hover_z]
    # 左臂停靠点：盒与筐之间的高处（y 取两者间隙中部，无碰撞物；
    # 若停盒近侧壁上方，携大螺母（M45 半径 32.5mm）飞越时会被
    # 筐上壁挡住拖拽，间接把手顶到筐壁——2026-09 实测 46.7N）
    park_L = [stg[0], 0.16, hover_z + 0.05]
    lift_z = table_z + 0.15

    def plan_solve(side, tip_pt, label):
        # 规划期的 IK 传送不进 GUI 视野：解前保存、解后恢复关节
        # 状态——否则 GUI 实时渲染会把 68 帧求解的中间瞬移全部播
        # 出来（两臂高速乱舞数分钟，看不出在干什么）。
        idxs = ws["arm_idx"][side]
        saved = [p.getJointState(ws["id"], j)[0] for j in idxs]
        orn, err = bi.solve_palm_parallel(ws, side, list(tip_pt), tol_mm=3.0)
        q7 = [p.getJointState(ws["id"], j)[0] for j in idxs]
        for j, v in zip(idxs, saved):
            p.resetJointState(ws["id"], j, v)
        log(f"[plan] {label} arm={side} 指尖偏差={err*1000:.1f}mm")
        return {"side": side, "q7": q7, "tip": list(tip_pt), "err": err,
                "orn": list(orn)}

    plan = [{"name": "K0_start_hang", "side": None, "q7": None,
             "action": None, "tip": None, "err": 0.0, "orn": None}]

    def add(side, tip, name, action=None, nut=None, wps_from=None):
        """加一个关键帧；wps_from 给定时先加弧线途径点。"""
        if wps_from is not None:
            for j, wp in enumerate(bi.auto_waypoints(wps_from, tip)):
                plan.append({"name": f"{name}_wp{j}", "action": None,
                             **plan_solve(side, wp, f"{name} 弧点{j}")})
        plan.append({"name": name, "action": action, "nut": nut,
                     **plan_solve(side, tip, name)})

    # 初始：双臂抬升，左臂进暂放点（右臂留在抬升点待命）
    hang_tip = {sd: np.asarray(p.getLinkState(
        ws["id"], ws["tip_index"][sd])[0], float)
        for sd in ("left", "right")}
    add("left", [hang_tip["left"][0], hang_tip["left"][1],
                 max(lift_z, hover_z)], "K1_lift")
    add("left", stg_hover, "L_enter_staging", wps_from=[
        hang_tip["left"][0], hang_tip["left"][1], max(lift_z, hover_z)])
    add("right", [hang_tip["right"][0], hang_tip["right"][1],
                  max(lift_z, hover_z)], "K3_lift")

    # 三螺母循环：左臂 盒格→暂放点，右臂 暂放点→筐格
    for i, nut in enumerate(nuts):
        n = i + 1
        tgt_hover = [nut["target"][0], nut["target"][1], hover_z]
        tgt_grasp = [nut["target"][0], nut["target"][1],
                     table_z + nut["h"] + GRASP_GAP]
        fin_hover = [nut["final"][0], nut["final"][1], hover_z]
        # 暂放放置/抓取高度分开（两者要求相反，2026-09 实测）：
        # L_place 抬高 3cm——左拇指 z 须高于筐壁顶 0.81，否则 M27/M8
        #   放置时拇指尖落在筐壁高度带内刮壁；
        # R_grasp 贴附着高度（rest+9cm）——附着偏移必须=GRASP_GAP，
        #   若在更高处附着静止螺母，偏移>9cm，飞行中螺母挂到筐壁顶
        #   (0.81) 以下，拖 M45 刮壁（到位误差 200mm+ 连锁全崩）。
        stg_place = [stg[0], stg[1],
                     table_z + nut["h"] + GRASP_GAP + 0.03]
        stg_grasp = [stg[0], stg[1],
                     table_z + nut["h"] / 2 + GRASP_GAP]
        # 左臂：进盒格取螺母 → 送暂放点放下 → 退到停靠点
        add("left", tgt_hover, f"N{n}_L_hover_target",
            wps_from=park_L if i > 0 else stg_hover)
        add("left", tgt_grasp, f"N{n}_L_grasp", action="GRASP", nut=nut)
        add("left", tgt_hover, f"N{n}_L_lift")
        add("left", stg_hover, f"N{n}_L_to_staging", wps_from=tgt_hover)
        add("left", stg_place, f"N{n}_L_place", action="RELEASE", nut=nut)
        add("left", park_L, f"N{n}_L_park")
        # 右臂：进暂放点取螺母 → 送筐格上方 → 下探 4cm 释放（螺母
        # 轻落格内，避免 6cm 高空投 bounced 到壁上）→ 回撤悬停
        r_from = ([hang_tip["right"][0], hang_tip["right"][1],
                   max(lift_z, hover_z)] if i == 0 else
                  [nuts[i - 1]["final"][0], nuts[i - 1]["final"][1], hover_z])
        add("right", stg_hover, f"N{n}_R_to_staging", wps_from=r_from)
        add("right", stg_grasp, f"N{n}_R_grasp", action="GRASP", nut=nut)
        add("right", stg_hover, f"N{n}_R_lift")
        fin_hover = [nut["final"][0], nut["final"][1], hover_z]
        fin_desc = [nut["final"][0], nut["final"][1],
                    table_z + 0.008 + nut["h"] / 2 + 0.04 + GRASP_GAP]
        add("right", fin_hover, f"N{n}_R_to_final", wps_from=stg_hover)
        add("right", fin_desc, f"N{n}_R_descend")
        add("right", fin_desc, f"N{n}_R_release", action="RELEASE", nut=nut)
        add("right", fin_hover, f"N{n}_R_retreat")

    log(f"[plan] 规划期完成：{len(plan)} 个关键帧，"
        f"用时 {time.perf_counter() - t_plan0:.1f}s")

    # ---- 执行阶段 ----
    MAX_VEL = 3.0
    clock = {"last": time.perf_counter()}
    arm_hand_idx = set()
    for sd in ("left", "right"):
        arm_hand_idx.update(ws["arm_idx"][sd])
        arm_hand_idx.update(ws["hand_act_idx"][sd])
        arm_hand_idx.update(ws["hand_mimic_idx"][sd])
    contacts = {}

    def sim_step(phase):
        p.stepSimulation()
        state["step"] += 1
        dense_row(phase)
        for c in p.getContactPoints(bodyA=ws["id"]):
            if c[2] in prop_ids and c[3] in arm_hand_idx:
                jn = p.getJointInfo(ws["id"], c[3])[12].decode()
                key = (jn, prop_ids[c[2]])
                rec = contacts.setdefault(phase, {})
                rec[key] = max(rec.get(key, 0.0), c[9])
        if pace_fps > 0:
            wait = 1.0 / pace_fps - (time.perf_counter() - clock["last"])
            if wait > 0:
                time.sleep(wait)
            clock["last"] = time.perf_counter()

    def hold(side, target):
        for j, v in zip(ws["arm_idx"][side], target):
            p.setJointMotorControl2(ws["id"], j, p.POSITION_CONTROL,
                                    targetPosition=v, force=20.0,
                                    maxVelocity=MAX_VEL)

    def attach_nut(nut):
        """FIXED 约束把螺母刚性挂到该侧手 base（保持当前相对位姿）。"""
        link = bi.hand_link(ws, side_now, "hand_base_link")
        hs = p.getLinkState(ws["id"], link)
        npo, nquat = p.getBasePositionAndOrientation(nut["id"])
        R_h = bi._quat_to_mat(hs[1])
        pos_local = R_h.T @ (np.asarray(npo) - np.asarray(hs[0]))
        orn_local = bi._mat_to_quat(R_h.T @ bi._quat_to_mat(nquat))
        cid = p.createConstraint(nut["id"], -1, ws["id"], link,
                                 p.JOINT_FIXED, jointAxis=[0, 0, 0],
                                 parentFramePosition=[0, 0, 0],
                                 parentFrameOrientation=[0, 0, 0, 1],
                                 childFramePosition=list(pos_local),
                                 childFrameOrientation=list(orn_local))
        p.changeConstraint(cid, maxForce=1000)
        nut["cid"] = cid
        log(f"[grasp] {nut['size']} 已附着（constraint {cid}）")

    def release_nut(nut):
        p.removeConstraint(nut.pop("cid"))
        log(f"[release] {nut['size']} 已释放，等待落定")

    bi.hang(ws)
    hold("left", [0.0] * 7)
    hold("right", [0.0] * 7)
    for _ in range(60):
        p.stepSimulation()
    record_kf("K0_start_hang")

    # 执行：指尖沿规划路径逐帧增量跟踪（无传送），姿态 slerp 过渡
    TIP_STEP = 0.005
    prev_orn = {sd: list(p.getLinkState(ws["id"], ws["ee_link"][sd])[1])
                for sd in ("left", "right")}
    side_now = None
    for kf in plan[1:]:
        side_now = side = kf["side"]
        orn_to = list(kf["orn"])
        phase = kf["name"]
        tip_idx = ws["tip_index"][side]
        tip_from = np.asarray(p.getLinkState(ws["id"], tip_idx)[0], float)
        tip_to = np.asarray(kf["tip"], float)
        dist = float(np.linalg.norm(tip_to - tip_from))
        n = max(30, min(720, int(math.ceil(dist / TIP_STEP))))
        for k in range(1, n + 1):
            u = k / n
            s = u * u * (3 - 2 * u)
            tip_t = tip_from + (tip_to - tip_from) * s
            orn_t = list(p.getQuaternionSlerp(prev_orn[side], orn_to, s))
            bi.fingertip_step(ws, side, list(tip_t), orn_t, tol=0.003)
            sim_step(phase)
        err, best, stall = float("inf"), float("inf"), 0
        for _ in range(300):
            err = bi.fingertip_step(ws, side, list(tip_to), orn_to,
                                    tol=0.003)
            sim_step(phase)
            if err < 0.003:
                break
            if err < best - 0.0005:
                best, stall = err, 0
            else:
                stall += 1
                if stall >= 60:
                    break
        prev_orn[side] = orn_to
        tip_now = np.asarray(p.getLinkState(ws["id"], tip_idx)[0], float)
        log(f"  [done] {phase} arm={side} 规划={kf['err']*1000:.1f}mm "
            f"到位={err*1000:.1f}mm "
            f"指尖止={np.round(tip_now*1000, 1)}")
        if kf["action"] == "GRASP":
            attach_nut(kf["nut"])
        elif kf["action"] == "RELEASE":
            release_nut(kf["nut"])
            for _ in range(150):   # 螺母落定（稠密记录）
                sim_step(f"{phase}_settle")
        for (jn, ob), f_max in sorted(contacts.pop(phase, {}).items()):
            log(f"  [contact] {phase} {jn}↔{ob} maxForce={f_max:.1f}N")
        record_kf(kf["name"], kf["action"])

    # ---- 判定 ----
    log("[verdict] 入格判定（螺母中心在格内 + 静止）：")
    all_ok = True
    for i, nut in enumerate(nuts):
        pos, orn_q = p.getBasePositionAndOrientation(nut["id"])
        vel = p.getBaseVelocity(nut["id"])
        cy = L["basket_cells_y"][i]
        cell_half = L["basket_size"][1] / 6 - 0.01
        ok = (abs(pos[0] - box_x) <= L["basket_size"][0] / 2 - 0.01
              and abs(pos[1] - cy) <= cell_half
              and abs(pos[2] - (table_z + 0.008 + nut["h"] / 2)) < 0.01
              and np.linalg.norm(vel[0]) < 0.01)
        all_ok &= ok
        log(f"  {nut['size']}: pos={np.round(pos, 3)} "
            f"v={np.linalg.norm(vel[0]):.3f}m/s "
            f"{'✓ 入格' if ok else '✗ 未入格'}")
    viol = {ph: rec for ph, rec in contacts.items()}
    if viol:
        log("[verdict] ⚠ 违规接触（臂/手 ↔ 桌/框/筐）：")
        for ph, rec in viol.items():
            for (jn, ob), f_max in rec.items():
                log(f"  {ph} {jn}↔{ob} maxForce={f_max:.1f}N")
    else:
        log("[verdict] ✓ 全程无臂/手与桌/框/筐接触")
    log(f"[verdict] 总结: 入格 {'全部通过' if all_ok else '存在失败'}，"
        f"违规接触 {'无' if not viol else '有'}")

    # ---- 输出 ----
    out_kf = Path(args.out_prefix + "_keyframes.yaml")
    out_csv = Path(args.out_prefix + "_trajectory.csv")
    out_kf.parent.mkdir(parents=True, exist_ok=True)
    yaml_out = {
        "meta": {
            "hover_m": hover, "grasp_gap_m": GRASP_GAP,
            "nut_order": NUT_ORDER,
            "layout_snapshot": L,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "note": "抓取为 constraint 附着占位（真手型抓取解后续替换）；"
                    "joints_rad 为实际到位构型",
        },
        "keyframes": keyframes,
    }
    out_kf.write_text(
        yaml.safe_dump(yaml_out, allow_unicode=True, sort_keys=False),
        encoding="utf-8")
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    log(f"[saved] {out_kf}  keyframes={len(keyframes)}")
    log(f"[saved] {out_csv}  rows={len(csv_rows)}")
    log(f"[log] {log_path}")

    if args.gui:
        input("GUI 演示中，回车退出...")
    p.disconnect()


if __name__ == "__main__":
    main()
