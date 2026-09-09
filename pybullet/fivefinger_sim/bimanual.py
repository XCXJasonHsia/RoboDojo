# -*- coding: utf-8 -*-
"""双臂工作站仿真层：整机载入 + 左/右臂语义接口 + IK + 简易道具。

基于官方整机模型 models/lbot_assets/workstations/lkls73_i1_o6_bimanual/
workstation.urdf（躯干 + 2×LKLS73 七轴臂 + 2×O6 手，含网格）。

要点：
  - 零位（全 0 关节角）即"双臂自然下垂"（已 FK 验证：末端位于挂装点
    正下方 ≈0.6m），任务要求的起始姿态就是零位；
  - 世界坐标系基准 = base_torso_root（官方约定）；
  - 所有赛场布置尺寸集中在 LAYOUT（⚠️ 占位值，待现场实测回填，
    见 reference/真机现场确认数据清单.md），禁止在调用方写死；
  - 手：整机 URDF 关节名带 hand_left_/hand_right_ 前缀，本模块按后缀
    复用 config 的主动/mimic 表；仿真中手参数从简（0=张开）。

本模块沿用 scene.py 的单连接假设（先 scene.connect 再使用本模块）。
"""
import math
from pathlib import Path

import numpy as np
import pybullet as p

from . import config

WORKSTATION_URDF = (Path(__file__).resolve().parent.parent.parent / "models"
                    / "lbot_assets" / "workstations"
                    / "lkls73_i1_o6_bimanual" / "workstation.urdf")

# ⚠️ 赛场布置占位值（单位 m），全部待 reference/真机现场确认数据清单.md
# 回填后修正。坐标约定：整机 base_torso_root 在原点、面向 +x（桌子方向）。
ARM_LIMIT_MARGIN = 0.05   # rad ≈ 2.9°，IK 规划限位内收余量（真机安全）
LAYOUT = {
    "table_height": 0.75,      # 桌面高度（待实测）
    "table_size": (1.6, 1.4),  # 桌面长(x) × 宽(y)（⚠️ 占位加宽：盒+筐
                                # 真实布局按"50cm 间距"需 ≥1.4m 桌宽且
                                # 远格超臂展，待现场图确认后修正）
    "table_edge_x": 0.20,      # 桌近沿到整机原点的水平距离（待实测；臂全长~0.59m，此值过大会导致桌面不可达）
    # 机器人面向 +x：机器人视角的"左"= +y（左臂挂装 y=+0.164 侧）
    # 任务描述：盒(黑框)与筐(蓝筐)近沿均与桌边齐平、边线平行。
    # 盒 20×30 隔成 3 格（每格 20×10，沿 y 分隔）；筐 3 格（每格
    # 20×20，沿 y 分隔）。x 均为"桌近沿起算"。
    "frame_center": (0.10, 0.40),    # 盒中心（近沿齐平 → 盒 x∈[0.20,0.40]）
    "frame_size": (0.20, 0.30),      # 盒外长×宽
    "frame_cells_y": [0.30, 0.40, 0.50],   # 三格中心 y（演示摆位：M27/M45/M8）
    "basket_center": (0.10, -0.36),  # 筐中心。⚠️ 筐上壁内沿(y=-0.056)
                                     # 须让开暂放点 (y=0) 的 M45 半径
                                     # 32.5mm+余量，否则暂放时螺母嵌壁
    "basket_size": (0.20, 0.60),     # 筐外长×宽（3 格沿 y）
    "basket_cells_y": [-0.21, -0.36, -0.51],   # 三格中心 y（演示：M45/M27/M8）
    "staging": (0.10, 0.0),          # 暂放点（x=桌近沿起算，y 绝对）。
                                     # y=0 双臂掌心朝下均 0.5mm 可达
                                     # （yaw ∓90° 镜像交汇）；两侧留出
                                     # 螺母半径的间隙才可移动本点
}

_ARM_JOINT_SUFFIX = ["L1", "L2", "L3", "L4", "L5", "L6", "L7"]
_HAND_ACTUATED_SUFFIX = ["thumb_cmc_yaw", "thumb_cmc_pitch", "index_mcp_pitch",
                         "middle_mcp_pitch", "ring_mcp_pitch",
                         "pinky_mcp_pitch"]


def load_workstation(base_xy=(0.0, 0.0), base_z=0.0):
    """载入双臂整机，返回接口 table（结构同 scene 的手 table 风格）。"""
    ws_id = p.loadURDF(str(WORKSTATION_URDF),
                       basePosition=[base_xy[0], base_xy[1], base_z],
                       useFixedBase=True)

    arm_idx = {"left": [], "right": []}
    hand_act = {"left": [], "right": []}
    hand_mimic = {"left": [], "right": []}
    ee_link = {"left": None, "right": None}
    movable = []          # 全部可动关节索引（IK 辅助表用）
    for j in range(p.getNumJoints(ws_id)):
        info = p.getJointInfo(ws_id, j)
        jn = info[1].decode()
        jtype = info[2]
        if jtype == p.JOINT_FIXED:
            continue
        movable.append(j)
        if jn.endswith("_Joint"):
            # 机械臂：arm_left_L1_Joint ... arm_right_R7_Joint
            side = "left" if "_left_" in jn else "right"
            num = jn.split("_")[2][1:]   # L1..L7 / R1..R7
            if num in ("1", "2", "3", "4", "5", "6", "7"):
                arm_idx[side].append(j)
        # 手：hand_left_lh_thumb_cmc_yaw 等，剥前缀后按 config 后缀匹配
        for side in ("left", "right"):
            pre = f"hand_{side}_"
            if jn.startswith(pre):
                suffix = jn[len(pre):]           # lh_thumb_cmc_yaw ...
                if any(suffix.endswith(sfx)
                       for sfx in _HAND_ACTUATED_SUFFIX):
                    hand_act[side].append(j)
                else:
                    hand_mimic[side].append(j)
    for j in range(p.getNumJoints(ws_id)):
        info = p.getJointInfo(ws_id, j)
        ln = info[12].decode()
        if ln.endswith("L8_Link"):
            ee_link["left"] = j
        elif ln.endswith("R8_Link"):
            ee_link["right"] = j

    missing = [k for k, v in ee_link.items() if v is None]
    if missing:
        raise RuntimeError(f"workstation 缺少末端 link: {missing}")
    if any(len(v) != 7 for v in arm_idx.values()):
        raise RuntimeError(f"臂关节数异常: {dict(arm_idx)}")

    limits = {}
    for side in ("left", "right"):
        limits[side] = [(p.getJointInfo(ws_id, j)[8], p.getJointInfo(ws_id, j)[9])
                        for j in arm_idx[side]]

    # 关节限位安全余量：URDF/官方文档（机器人基础参数.txt，两者一致）
    # 是硬限位——IK 直接贴边求解会把余量吃光（实测 6/11 关键帧饱和、
    # 4 帧精确压在 J2/J4/J6/J7 限位上），真机上标定偏差或挡块即报错。
    # 规划/IK 统一内收 ARM_LIMIT_MARGIN；原始 URDF 限位保留在
    # arm_limits_urdf 供需要时参考。
    limits_margin = {
        side: [(lo + ARM_LIMIT_MARGIN, hi - ARM_LIMIT_MARGIN)
               for lo, hi in lims]
        for side, lims in limits.items()}

    # IK 辅助表：PyBullet 的 calculateInverseKinematics 按"全机可动关节
    # 顺序"返回解与辅助表（实测长度 = len(movable)），辅助表长度必须一致。
    # 静止位=零位=自然下垂。解的提取见 arm_ik()。
    ik_lower, ik_upper, ik_ranges, ik_rest = [], [], [], []
    for j in movable:
        info = p.getJointInfo(ws_id, j)
        lo, hi = info[8], info[9]
        if hi <= lo:
            lo, hi = -3.15, 3.15
        ik_lower.append(lo)
        ik_upper.append(hi)
        ik_ranges.append(hi - lo)
        ik_rest.append(0.0)

    table = {
        "id": ws_id,
        "arm_idx": arm_idx,
        "hand_act_idx": hand_act,
        "hand_mimic_idx": hand_mimic,
        "ee_link": ee_link,
        "movable": movable,
        "ik_lower": ik_lower, "ik_upper": ik_upper,
        "ik_ranges": ik_ranges, "ik_rest": ik_rest,
        "arm_limits": limits_margin,
        "arm_limits_urdf": limits,
        "base_xy": list(base_xy),
    }

    # 探测每侧 J2 摆动方向的方位角：肩关节 J2 在 J1=0 时沿侧向(y±)摆动，
    # J1(±2.91) 负责把摆动平面旋到目标方位。求解时按目标方位角设 J1。
    swing_probe = {}
    for side in ("left", "right"):
        idxs = arm_idx[side]
        probe = {}
        for sgn in (+1.0, -1.0):
            for j, v in zip(idxs, [0.0, sgn * 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]):
                p.resetJointState(ws_id, j, v)
            pos = np.asarray(p.getLinkState(ws_id, ee_link[side])[0])
            probe[sgn] = math.atan2(pos[1] - base_xy[1], pos[0] - base_xy[0])
        swing_probe[side] = probe
        for j in idxs:
            p.resetJointState(ws_id, j, 0.0)
    table["swing_probe"] = swing_probe
    return table


def hang(ws_table: dict, side: str = None):
    """双臂/单臂回到自然下垂（全零关节角）。"""
    sides = [side] if side else ["left", "right"]
    for sd in sides:
        for j in ws_table["arm_idx"][sd]:
            p.resetJointState(ws_table["id"], j, 0.0)
        for j in ws_table["hand_act_idx"][sd] + ws_table["hand_mimic_idx"][sd]:
            p.resetJointState(ws_table["id"], j, 0.0)


def ee_pose(ws_table: dict, side: str):
    """末端 (L8/R8_Link) 世界位姿 (pos[3], quat[4])。"""
    st = p.getLinkState(ws_table["id"], ws_table["ee_link"][side])
    return np.asarray(st[0], float), np.asarray(st[1], float)


def _wrap_pi(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _aim_start(ws_table: dict, side: str, pos):
    """方位瞄准启发式：J1 把摆动平面对准目标方位，J2 预弯，肘微屈。"""
    idxs = ws_table["arm_idx"][side]
    mx, my = ws_table["base_xy"]
    alpha = math.atan2(pos[1] - my, pos[0] - mx)
    probe = ws_table["swing_probe"][side]
    sgn = min(probe, key=lambda k: abs(_wrap_pi(alpha - probe[k])))
    j1 = _wrap_pi(alpha - probe[sgn])
    lo1, hi1 = ws_table["arm_limits"][side][0]
    j1 = max(lo1, min(hi1, j1))
    j2 = sgn * 1.2
    return [j1, j2, 0.0, -0.6 * sgn, 0.0, 0.3 * sgn, 0.0]


def arm_ik(ws_table: dict, side: str, pos, orn=None, max_iters=300,
           tol=0.002, restarts=3, warm_start=None):
    """臂末端 IK：返回该侧 7 关节解（弧度）。orn=None 时只约束位置。

    求解策略：方位瞄准启发式起点 + 反馈迭代（解先按限位裁剪再回填，
    保证误差反映限位内的真实可达位形），未达 tol 再随机重启。
    返回历史最优解（保证在限位内）。注意：带姿态约束时若目标姿态
    超出腕关节能力，会返回限位内误差最小的解，调用方应自行校验。
    warm_start：上一个关键帧的解 [7]——插到起点列表最前面。
    关键帧序列逐帧传入可让解留在同一构型分支上，使相邻关键帧
    的关节距离最小（关节空间插值的中间路径不再大幅偏离规划位形，
    否则会出现指尖下探刮桌——2026-09 执行期实测）。
    """
    ee = ws_table["ee_link"][side]
    target = np.asarray(pos, float)
    rng = np.random.default_rng(12345)
    mov = ws_table["movable"]
    idxs = ws_table["arm_idx"][side]
    lo_up = ws_table["arm_limits"][side]

    starts = [_aim_start(ws_table, side, pos)]
    if warm_start is not None:
        starts.insert(0, list(warm_start))
    for _ in range(restarts):
        starts.append([rng.uniform(lo, hi) for lo, hi in lo_up])

    lo7 = [lo for lo, hi in lo_up]
    hi7 = [hi for lo, hi in lo_up]

    def ik_from_current():
        kwargs = dict(maxNumIterations=max_iters, residualThreshold=1e-6,
                      lowerLimits=lo7, upperLimits=hi7,
                      jointRanges=[b - a for a, b in zip(lo7, hi7)],
                      restPoses=[0.0] * 7)
        if orn is None:
            return list(p.calculateInverseKinematics(
                ws_table["id"], ee, list(target), **kwargs))
        return list(p.calculateInverseKinematics(
            ws_table["id"], ee, list(target), targetOrientation=list(orn),
            **kwargs))

    def clip(sol7):
        return [max(lo, min(hi, v)) for v, (lo, hi) in zip(sol7, lo_up)]

    best_sol, best_err = None, float("inf")
    for start in starts:
        for j, v in zip(idxs, clip(start)):
            p.resetJointState(ws_table["id"], j, v)
        for _ in range(4):   # 反馈迭代：裁剪后的解回填为新的迭代起点，
            sol = ik_from_current()   # 使误差反映限位内真实可达位形
            if len(sol) != len(mov):
                raise RuntimeError("IK 返回长度异常")
            arm_sol = clip([sol[mov.index(j)] for j in idxs])
            for j, v in zip(idxs, arm_sol):
                p.resetJointState(ws_table["id"], j, v)
            err = float(np.linalg.norm(
                np.asarray(p.getLinkState(ws_table["id"], ee)[0]) - target))
            if err < best_err:
                best_err, best_sol = err, arm_sol
            if err < tol:
                return best_sol
    return best_sol


def move_arm_ik(ws_table: dict, side: str, pos, orn=None, forces=8.0):
    """IK + 关节控制落位；返回 (位置误差 m, 关节解)。"""
    sol = arm_ik(ws_table, side, pos, orn)
    p.setJointMotorControlArray(
        ws_table["id"], ws_table["arm_idx"][side], p.POSITION_CONTROL,
        targetPositions=sol, forces=[forces] * 7)
    return sol


def set_hand(ws_table: dict, side: str, values, forces=60.0):
    """手控制：values 为 6 关节弧度（0=张开），mimic 随动。"""
    act = ws_table["hand_act_idx"][side]
    mim = ws_table["hand_mimic_idx"][side]
    p.setJointMotorControlArray(
        ws_table["id"], act, p.POSITION_CONTROL,
        targetPositions=list(values), forces=[forces] * len(act))
    if mim:
        # mimic 比例与 config.O6_MIMIC 一致（thumb_ip=2.29×pitch，dip=0.89×mcp）
        mult = {"thumb_ip": 2.29, "index_dip": 0.89, "middle_dip": 0.89,
                "ring_dip": 0.89, "pinky_dip": 0.89}
        targets = []
        for j in mim:
            info = p.getJointInfo(ws_table["id"], j)
            jn = info[1].decode()
            for sfx, m in mult.items():
                if jn.endswith(sfx):
                    if sfx == "thumb_ip":
                        targets.append(m * values[1])
                    else:
                        which = {"index_dip": 2, "middle_dip": 3,
                                 "ring_dip": 4, "pinky_dip": 5}[sfx]
                        targets.append(m * values[which])
                    break
        p.setJointMotorControlArray(
            ws_table["id"], mim, p.POSITION_CONTROL,
            targetPositions=targets, forces=[forces] * len(mim))


def hand_sdk_to_rad(values_0_255):
    """SDK 0-255（0=张开）→ 6 关节弧度（按官方 L6 固件范围）。"""
    return [v / 255.0 * r for v, r in zip(values_0_255,
                                          config.O6_SDK_RAD_MAX_SEQ)]


# ------------------------------------------------------------------
# 简易道具（占位几何，尺寸见 LAYOUT，待实测后修正）
# ------------------------------------------------------------------

def load_table(layout: dict, color=(0.55, 0.4, 0.25, 1)):
    """桌面：一个盒子，顶面高度 = layout['table_height']。"""
    lx, ly = layout["table_size"]
    h = layout["table_height"]
    half = [lx / 2, ly / 2, h / 2]
    cx = layout["table_edge_x"] + lx / 2   # 近沿在 table_edge_x 处
    shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half,
                              rgbaColor=color)
    return p.createMultiBody(0, shape, vis, basePosition=[cx, 0, h / 2])


def load_frame(layout: dict, color=(0.1, 0.1, 0.1, 1)):
    """盒（黑框）：四条边 + 两道沿 y 分隔板（3 格，每格 size_x × size_y/3）。

    螺母放格内桌面上（无底）。中心 xy 见 LAYOUT['frame_center']。"""
    fx = layout["table_edge_x"] + layout["frame_center"][0]
    fy = layout["frame_center"][1]
    z = layout["table_height"]
    lx, ly = layout["frame_size"]
    t, wall_h = 0.012, 0.03
    ids = []
    # 外框四壁
    specs = [(lx + 2 * t, t, (0, (ly + t) / 2)), (lx + 2 * t, t, (0, -(ly + t) / 2)),
             (t, ly, ((lx + t) / 2, 0)), (t, ly, (-(lx + t) / 2, 0))]
    # 沿 y 分隔的两道隔板（每格 ly/3）
    for oy in (ly / 6, -ly / 6):
        specs.append((lx, t, (0, oy)))
    for w, d, (ox, oy) in specs:
        shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[w / 2, d / 2, wall_h / 2])
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[w / 2, d / 2, wall_h / 2],
                                  rgbaColor=color)
        ids.append(p.createMultiBody(0, shape, vis,
                                     basePosition=[fx + ox, fy + oy,
                                                   z + wall_h / 2]))
    return ids


def load_basket(layout: dict, color=(0.15, 0.3, 0.9, 1)):
    """蓝筐：底 + 四壁 + 两道沿 y 分隔板（3 格，每格 size_x × size_y/3）。"""
    bx = layout["table_edge_x"] + layout["basket_center"][0]
    by = layout["basket_center"][1]
    z = layout["table_height"]
    lx, ly = layout["basket_size"]
    t, wall_h = 0.008, 0.06
    ids = []
    floor = p.createCollisionShape(p.GEOM_BOX, halfExtents=[lx / 2, ly / 2, t / 2])
    ids.append(p.createMultiBody(0, floor,
                                 p.createVisualShape(p.GEOM_BOX,
                                                     halfExtents=[lx / 2, ly / 2, t / 2],
                                                     rgbaColor=color),
                                 basePosition=[bx, by, z + t / 2]))
    walls = [(lx + 2 * t, t, (0, (ly + t) / 2)), (lx + 2 * t, t, (0, -(ly + t) / 2)),
             (t, ly, ((lx + t) / 2, 0)), (t, ly, (-(lx + t) / 2, 0))]
    for oy in (ly / 6, -ly / 6):   # 沿 y 分隔（每格 ly/3）
        walls.append((lx, t, (0, oy)))
    for w, d, (ox, oy) in walls:
        shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[w / 2, d / 2, wall_h / 2])
        ids.append(p.createMultiBody(0, shape,
                                     p.createVisualShape(p.GEOM_BOX,
                                                         halfExtents=[w / 2, d / 2, wall_h / 2],
                                                         rgbaColor=color),
                                     basePosition=[bx + ox, by + oy,
                                                   z + wall_h / 2]))
    return ids


def arm_ik_step(ws_table: dict, side: str, goal_pos, orn=None,
                max_step=0.02, forces=12.0, max_vel=3.0, tol=0.002):
    """滑块调试用的单步 IK：无 reset 传送，电机平滑跟随。

    - 内部路径点每帧最多向 goal 前进 max_step（米）：目标不可达时
      臂停在限位边界，不会跳变；
    - 从当前关节状态单次求解（DLS），解按限位裁剪后经电机控制
      应用，maxVelocity 按官方范围限幅（≤20 rad/s）；
    - 返回应用后的末端位置误差（m），调用方据此显示"可达/边界"。
    """
    ee = ws_table["ee_link"][side]
    idxs = ws_table["arm_idx"][side]
    lo_up = ws_table["arm_limits"][side]
    goal = np.asarray(goal_pos, float)
    cur = np.asarray(p.getLinkState(ws_table["id"], ee)[0])
    delta = goal - cur
    dist = float(np.linalg.norm(delta))
    if dist < 1e-9:
        return 0.0
    waypoint = cur + delta * min(1.0, max_step / dist)
    kw = dict(maxNumIterations=50, residualThreshold=1e-4,
              lowerLimits=[lo for lo, hi in lo_up],
              upperLimits=[hi for lo, hi in lo_up],
              jointRanges=[hi - lo for lo, hi in lo_up])
    if orn is not None:
        kw["targetOrientation"] = list(orn)
    sol = list(p.calculateInverseKinematics(ws_table["id"], ee,
                                            list(waypoint), **kw))
    mov = ws_table["movable"]
    for j, (lo, hi) in zip(idxs, lo_up):
        v = sol[mov.index(j)]
        v = max(lo, min(hi, v))
        p.setJointMotorControl2(
            ws_table["id"], j, p.POSITION_CONTROL, targetPosition=v,
            force=forces, maxVelocity=max_vel)
    pos = np.asarray(p.getLinkState(ws_table["id"], ee)[0])
    return float(np.linalg.norm(pos - goal))


# ------------------------------------------------------------------
# 食指指尖级运动（流程仿真用）
# ------------------------------------------------------------------

def hand_link(ws_table: dict, side: str, suffix: str):
    """按部件后缀找手部 link 索引，如 suffix="index_distal"。

    整机 URDF 中手部 link 名为 hand_{side}_{lh|rh}_<part>。
    """
    pre = f"hand_{side}_{'lh' if side == 'left' else 'rh'}_"
    for j in range(p.getNumJoints(ws_table["id"])):
        info = p.getJointInfo(ws_table["id"], j)
        if info[12].decode() == pre + suffix:
            return j
    raise RuntimeError(f"找不到手部 link {pre}{suffix}")


def set_hand_flat(ws_table: dict, side: str, forces=40.0):
    """手掌摊平（全部主动关节 0，mimic 随动 0）——"手掌平行桌面"的手型。"""
    act = ws_table["hand_act_idx"][side]
    mim = ws_table["hand_mimic_idx"][side]
    p.setJointMotorControlArray(ws_table["id"], act, p.POSITION_CONTROL,
                                targetPositions=[0.0] * len(act),
                                forces=[forces] * len(act))
    p.setJointMotorControlArray(ws_table["id"], mim, p.POSITION_CONTROL,
                                targetPositions=[0.0] * len(mim),
                                forces=[forces] * len(mim))


def _quat_to_mat(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def local_offset(ws_table: dict, side: str, suffix: str):
    """任意手部 link 相对末端 L8/R8 的偏移（末端坐标系表示）。

    依赖当前手型（调用前先 set_hand_flat）。返回 (local[3], link_idx)。
    """
    ee_idx = ws_table["ee_link"][side]
    ee_state = p.getLinkState(ws_table["id"], ee_idx)
    link_idx = hand_link(ws_table, side, suffix)
    pos = np.asarray(p.getLinkState(ws_table["id"], link_idx)[0], float)
    ee_pos = np.asarray(ee_state[0], float)
    R = _quat_to_mat(ee_state[1])
    return R.T @ (pos - ee_pos), link_idx


def _mat_to_quat(m):
    """旋转矩阵 → 四元数 [x,y,z,w]（pybullet targetOrientation 用）。"""
    m = np.asarray(m, float)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    return [x, y, z, w]


def _palm_normal_local(ws_table: dict, side: str):
    """掌面法向（摊平手型下 EE 系常量），方向 = 从掌心指向手背。

    几何：n = normalize(cross(手指方向, 手指展开方向))，
    手指方向 = local(index_distal) − local(hand_base)，
    展开方向 = local(pinky_distal) − local(index_distal)。
    符号自校准（构造性判据）：驱动食指 mcp 弯一小角——手指闭合
    的定义即指尖扫向掌心——指尖位移在 n 上的投影必为负，据此
    把 n 定向成"从掌心指向手背"。结果按 side 缓存。
    注意：实测摊平手型下手指沿 EE −z、展开沿 EE −x，掌面法向
    ≈ ±EE y——旧判据用的"指尖−手背基准连线"是手指方向而非
    掌面法向（这是掌面竖直 bug 的根源）。
    """
    cache = ws_table.setdefault("palm_normal_local", {})
    if side in cache:
        return cache[side]

    local_tip, _ = local_offset(ws_table, side, "index_distal")
    local_base, _ = local_offset(ws_table, side, "hand_base_link")
    local_pinky, _ = local_offset(ws_table, side, "pinky_distal")
    v_finger = local_tip - local_base
    v_spread = local_pinky - local_tip
    n = np.cross(v_finger, v_spread)
    n = n / np.linalg.norm(n)

    # 符号校准：食指 mcp 弯 0.35rad，指尖应扫向掌心（−n 半空间）
    j_mcp = ws_table["hand_act_idx"][side][2]   # index_mcp_pitch
    tip_idx = hand_link(ws_table, side, "index_distal")
    old = p.getJointState(ws_table["id"], j_mcp)[0]
    p0 = np.asarray(p.getLinkState(ws_table["id"], tip_idx)[0], float)
    p.resetJointState(ws_table["id"], j_mcp, old + 0.35)
    p1 = np.asarray(p.getLinkState(ws_table["id"], tip_idx)[0], float)
    p.resetJointState(ws_table["id"], j_mcp, old)
    R = _quat_to_mat(p.getLinkState(ws_table["id"],
                                    ws_table["ee_link"][side])[1])
    if float(np.dot(p1 - p0, R @ n)) > 0:
        n = -n
    cache[side] = n
    return n


def solve_palm_parallel(ws_table: dict, side: str, tip_target,
                        tol_mm=3.0, yaw_range_deg=100, yaw_step_deg=10,
                        deep=True):
    """求解"掌面平行桌面（掌心朝下）"的末端姿态，并验证指尖可达。

    判据（2026-09-07 二次修正）：掌面法向 n_local（EE 系常量，
    自校准为"从掌心指向手背"）映射到世界 +z，即 R@n_local = +ẑ
    （2 个约束）——掌面水平、手背朝上。绕世界 z 的旋转（yaw）
    不破坏该约束 → yaw 自由，由近及远扫描兜腕限位。
    旧判据"指尖−手背基准连线水平"约束的是手指方向，掌面可绕
    手指轴翻成竖直（GUI 实测确认），已废弃。

    候选序：tilt=0 × yaw 扫描 → tilt ±8°（严格平放不可达时的
    放宽档）。每候选先 arm_ik（DLS 多起点），deep=True 且未达标
    时再 _arm_ik_scipy 兜底。deep=False 为快速模式（yaw 步进
    加倍、无 scipy、无放宽档），供 find_staging_point 批量探测。
    返回 (orn, 指尖偏差 m)；返回时臂 reset 在历史最优解上。
    """
    local_tip = ws_table["tip_offset_local"][side]
    n_local = _palm_normal_local(ws_table, side)
    tip_target = np.asarray(tip_target, float)
    idxs = ws_table["arm_idx"][side]
    tol = tol_mm / 1000.0
    # 关键帧序列暖启动：上一帧的解作为首选 IK 起点，保证相邻帧
    # 解在同一构型分支（关节空间插值路径可控）
    warm = ws_table.setdefault("palm_warm", {}).get(side)

    # 基础旋转 R0：把 n_local 最小旋转到 +z（掌心朝下、手背朝上）
    a = n_local / np.linalg.norm(n_local)
    ez = np.array([0.0, 0.0, 1.0])
    cos_a = float(np.clip(a @ ez, -1.0, 1.0))
    if cos_a > 0.999999:
        R0 = np.eye(3)
    elif cos_a < -0.999999:
        R0 = _quat_to_mat(p.getQuaternionFromEuler([math.pi, 0.0, 0.0]))
    else:
        axis = np.cross(a, ez)
        axis = axis / np.linalg.norm(axis)
        R0 = _quat_to_mat(p.getQuaternionFromAxisAngle(
            list(axis), math.acos(cos_a)))

    def orn_of(yaw_deg, tilt_deg):
        R = _quat_to_mat(p.getQuaternionFromEuler(
            [0.0, 0.0, math.radians(yaw_deg)]))
        if tilt_deg:
            R = R @ _quat_to_mat(p.getQuaternionFromEuler(
                [math.radians(tilt_deg), 0.0, 0.0]))
        return R @ R0

    step = yaw_step_deg if deep else yaw_step_deg * 2
    yaws = [0.0]
    for aa in range(step, yaw_range_deg + 1, step):
        yaws += [-aa, aa]
    tilts = [0.0] + ([8.0, -8.0] if deep else [])

    def reach_with(yaw_try, tilt_try):
        R = orn_of(yaw_try, tilt_try)
        orn = _mat_to_quat(R)
        ee_goal = tip_target - R @ local_tip
        sol = arm_ik(ws_table, side, list(ee_goal), list(orn),
                     warm_start=warm)
        for j, v in zip(idxs, sol):
            p.resetJointState(ws_table["id"], j, v)
        tip_pos = np.asarray(p.getLinkState(
            ws_table["id"], ws_table["tip_index"][side])[0], float)
        err = float(np.linalg.norm(tip_pos - tip_target))
        if err > tol and deep:
            sol_s, err_s = _arm_ik_scipy(ws_table, side,
                                         list(ee_goal), list(orn))
            if err_s < err:
                sol = sol_s
                err = err_s
                for j, v in zip(idxs, sol):
                    p.resetJointState(ws_table["id"], j, v)
        return list(orn), list(sol), err

    best_orn, best_sol, best_err = None, None, float("inf")
    for tilt_try in tilts:
        for yaw_try in yaws:
            orn, sol, err = reach_with(yaw_try, tilt_try)
            if err < best_err:
                best_orn, best_sol, best_err = orn, sol, err
            if err <= tol:
                break
        if best_err <= tol:
            break
    ws_table["palm_warm"][side] = best_sol   # 供下一关键帧暖启动
    for j, v in zip(idxs, best_sol):
        p.resetJointState(ws_table["id"], j, v)
    if best_err > tol:
        print(f"[palm] ⚠ {side} 掌面平放下指尖偏差 {best_err*1000:.1f}mm"
              "（受限位）")
    return best_orn, best_err


def fingertip_step(ws_table: dict, side: str, tip_target, orn,
                   forces=12.0, max_step=0.02, tol=0.002,
                   allow_multi_start=False):
    """一帧：食指指尖向 tip_target 推进（内部修正 L8 目标）。

    常规：L8 目标 = 指尖目标 - 当前姿态下的指尖偏移，走 arm_ik_step
    （无传送、限速、限位裁剪）。卡住（超 tol）且 allow_multi_start
    时，用多重起点 arm_ik（内部含 reset，仅用于收尾段）兜底。
    返回指尖误差（m）。
    """
    idxs = ws_table["arm_idx"][side]
    lo_up = ws_table["arm_limits"][side]
    tip_target = np.asarray(tip_target, float)

    def tip_pos():
        return np.asarray(p.getLinkState(
            ws_table["id"], ws_table["tip_index"][side])[0], float)

    for _ in range(3):
        ee_state = p.getLinkState(ws_table["id"], ws_table["ee_link"][side])
        R = _quat_to_mat(ee_state[1])
        local = ws_table["tip_offset_local"][side]
        ee_goal = tip_target - R @ local
        arm_ik_step(ws_table, side, list(ee_goal), orn,
                    max_step=max_step, forces=forces)
        err = float(np.linalg.norm(tip_pos() - tip_target))
        if err < tol:
            break
    # scipy 兜底仅在收尾段启用（运动途中的大误差是正常的，
    # 不能每帧都跑最小二乘——那会卡住整个流程）。目标用
    # "当前姿态下的 L8 等效位置"：scipy 直接优化关节角到指尖目标。
    if err >= tol and allow_multi_start:
        ee_state = p.getLinkState(ws_table["id"], ws_table["ee_link"][side])
        R = _quat_to_mat(ee_state[1])
        ee_goal = tip_target - R @ ws_table["tip_offset_local"][side]
        x_scipy, err_s = _arm_ik_scipy(ws_table, side, list(ee_goal), orn)
        if err_s < err:
            err = err_s   # scipy 已把解 reset 到关节角，无需再应用

    if err >= tol and allow_multi_start:
        best_j, best_e = None, err
        for _ in range(2):   # 兜底：多重起点 IK（含 reset，会跳变）
            ee_state = p.getLinkState(ws_table["id"], ws_table["ee_link"][side])
            R = _quat_to_mat(ee_state[1])
            ee_goal = tip_target - R @ ws_table["tip_offset_local"][side]
            sol7 = arm_ik(ws_table, side, list(ee_goal), orn)
            for j, v in zip(idxs, sol7):
                p.resetJointState(ws_table["id"], j, v)
            e = float(np.linalg.norm(tip_pos() - tip_target))
            if e < best_e:
                best_e, best_j = e, list(sol7)
            if e < tol:
                break
        if best_j is not None:   # 回放最优解（避免停在更差的最后一次尝试）
            for j, v in zip(idxs, best_j):
                p.resetJointState(ws_table["id"], j, v)
            err = best_e
    return err


# ------------------------------------------------------------------
# 自动路径规划（暂放点 + 途径点）
# ------------------------------------------------------------------

def find_staging_point(ws_table: dict, p1, p2, hover: float,
                       nut_half_h: float, arm_reach=0.586,
                       margin=0.10):
    """在两臂共同可达域内自动搜索暂放点（螺母中心坐标）。

    候选：p1→p2 连线中点附近的网格（沿桌向 ±8cm × 侧向 ±12cm）；
    预筛：候选指尖点（z+hover）到两肩挂装点的距离 ≤ 臂长-余量；
    验证：双臂分别做手掌平行可行解（solve_palm_parallel，位置不可
    达的候选自动无效）；
    评分：两臂中较紧的那侧距离越小越好。返回 (点[3], score) 或 (None, None)。
    """
    p1 = np.asarray(p1, float)
    p2 = np.asarray(p2, float)
    mounts = {"left": np.array([0.0, 0.164, 1.2]),
              "right": np.array([0.0, -0.164, 1.2])}
    mid = (p1[:2] + p2[:2]) / 2.0
    table_z = LAYOUT["table_height"]   # 桌面高度（占位值，待实测）
    best, best_score = None, None
    tried = valid = 0
    for ox in np.linspace(-0.08, 0.08, 5):
        for oy in np.linspace(-0.12, 0.12, 5):
            cand = [mid[0] + ox, mid[1] + oy, table_z + nut_half_h]
            tried += 1
            tip_pt = [cand[0], cand[1], cand[2] + hover]
            # 预筛：到两肩距离（指尖点）
            d = {sd: float(np.linalg.norm(np.asarray(tip_pt) - m))
                 for sd, m in mounts.items()}
            if max(d.values()) > arm_reach - margin:
                continue
            # 双臂手掌平行可行验证
            ok = True
            for side in ("left", "right"):
                try:
                    orn, f = solve_palm_parallel(ws_table, side, tip_pt,
                                                 tol_mm=3.0, deep=False)
                    if f is None or f > 3.0 / 1000.0:
                        ok = False
                        break
                except RuntimeError:
                    ok = False
                    break
            if not ok:
                continue
            valid += 1
            score = max(d.values())
            if best_score is None or score < best_score:
                best, best_score = [float(v) for v in cand], float(score)
    print(f"[staging] 候选 {tried}，双臂可行 {valid}，"
          f"选定 {best} (score={best_score and round(best_score, 3)})",
          flush=True)
    return best, best_score


def auto_waypoints(a, b, max_gap=0.18, arc_ratio=0.25, arc_max=0.12,
                   count=None):
    """A→B 段的自动途径点：数量=count，缺省按间距 ≈max_gap 决定；
    位置沿抬弧线分布（拱高 = min(arc_max, arc_ratio×段长)）。

    返回世界坐标途径点列表（不含 A、B 端点）。
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    dist = float(np.linalg.norm(b - a))
    n = max(1, int(count)) if count else max(1, int(round(dist / max_gap)))
    h = min(arc_max, arc_ratio * dist)
    wps = []
    for k in range(1, n + 1):
        u = k / (n + 1)
        pt = a + (b - a) * u
        pt[2] += h * math.sin(math.pi * u)
        wps.append([float(v) for v in pt])
    return wps


def _arm_ik_scipy(ws_table: dict, side: str, pos, orn=None):
    """带限位的最小二乘 IK（位置 + 姿态联合），DLS 卡住时的兜底。

    姿态误差用旋转矩阵差（粗但稳）；bounds=各关节 URDF 限位。
    返回 (关节解[7], 末端误差 m)。
    """
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation as Rot

    idxs = ws_table["arm_idx"][side]
    lo_up = ws_table["arm_limits"][side]
    ee = ws_table["ee_link"][side]
    target = np.asarray(pos, float)
    q_t = None
    if orn is not None:
        q_t = np.asarray(p.getQuaternionFromEuler(list(orn))
                         if len(orn) == 3 else orn, float)
    R_t = _quat_to_mat(q_t) if q_t is not None else None

    def residual(x):
        for j, v in zip(idxs, x):
            p.resetJointState(ws_table["id"], j, v)
        st = p.getLinkState(ws_table["id"], ee)
        r_pos = np.asarray(st[0], float) - target
        if R_t is None:
            return r_pos
        R_c = _quat_to_mat(st[1])
        r_orn = Rot.from_matrix(R_t.T @ R_c).as_rotvec() * 0.3
        return np.concatenate([r_pos, r_orn])

    x0 = np.array([p.getJointState(ws_table["id"], j)[0] for j in idxs])
    x0 = np.clip(x0, [lo for lo, hi in lo_up], [hi for lo, hi in lo_up])   # 初始点裁剪进限位
    r = least_squares(residual, x0,
                      bounds=([lo for lo, hi in lo_up],
                              [hi for lo, hi in lo_up]),
                      max_nfev=80)
    for j, v in zip(idxs, r.x):
        p.resetJointState(ws_table["id"], j, v)
    pos_a = np.asarray(p.getLinkState(ws_table["id"], ee)[0], float)
    return list(r.x), float(np.linalg.norm(pos_a - target))
