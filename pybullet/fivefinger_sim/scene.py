# -*- coding: utf-8 -*-
"""场景构建：地面 + 参数化螺母（M8/M27/M45）+ O6 灵巧手（左手/右手）。

本模块只依赖全局 pybullet 连接（每进程一个连接，满足 M1~RL 需求；
connect() 二次调用会显式报错）。若未来需要多客户端，再重构为
显式 client 传参。
"""
import math
import os

import numpy as np
import pybullet as p
import pybullet_data

from . import config
from . import nut as nut_mod

# ------------------------------------------------------------------
# 连接与基础场景
# ------------------------------------------------------------------

_CONNECTED = False   # 本模块所有 p.* 调用都打到默认 client 0，只允许一个连接


def connect(mode: str = "DIRECT", time_step: float = 1.0 / 240.0) -> int:
    """建立 pybullet 连接并初始化场景参数。mode: 'DIRECT' | 'GUI'

    每进程只允许一个连接（本模块的 p.* 调用默认打到 client 0）；
    重复调用会抛错，避免第二次连接后所有调用静默打错客户端。
    """
    global _CONNECTED
    if _CONNECTED:
        raise RuntimeError(
            "scene.connect: 本模块已假设每进程一个 pybullet 连接，"
            "重复调用会导致调用错客户端；如需第二个连接请显式使用 "
            "physicsClientId 并重构本模块")
    mode = mode.upper()
    cid = p.connect(p.GUI if mode == "GUI" else p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(time_step)
    p.setRealTimeSimulation(0)  # 统一用固定步长手动 step
    # 官方 linkerhand-sim 的做法：禁用文件缓存，保证重新生成的
    # 螺母 OBJ/URDF 立即生效（避免陈旧资产被缓存）
    p.setPhysicsEngineParameter(enableFileCaching=0)
    if mode == "GUI":
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1)
        p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)
        # 关闭左上角 RGB/深度/分割预览小图，避免遮挡 HUD 与 3D 视图
        p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0)
        p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 0)
        p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0)
    _CONNECTED = True
    return cid


def disconnect():
    """断开连接并复位连接标记（与 connect 配对使用）。"""
    global _CONNECTED
    p.disconnect()
    _CONNECTED = False


def load_ground(z: float = 0.0):
    """加载地面平面，表面位于 z=0（视为桌面）。"""
    return p.loadURDF("plane.urdf", basePosition=[0, 0, z], useFixedBase=True)


# ------------------------------------------------------------------
# O6 手
# ------------------------------------------------------------------

def _joint_table(hand_id: int, side: str):
    """枚举关节，构建 side 对应的映射表。"""
    actuated_names = config.o6_actuated_names(side)
    mimic_map = config.o6_mimic_map(side)
    tip_names = config.o6_fingertip_names(side)

    name2idx = {}
    link_by_name = {}
    n = p.getNumJoints(hand_id)
    for j in range(n):
        info = p.getJointInfo(hand_id, j)
        jname = info[1].decode()
        link_name = info[12].decode()
        name2idx[jname] = j
        # PyBullet 规则：base link=-1，joint j 的 child link 编号 = j
        link_by_name[link_name] = j
    if not set(actuated_names).issubset(name2idx):
        raise RuntimeError(
            f"URDF 缺少主动关节: {set(actuated_names) - set(name2idx)}")

    # mimic 计划：每个 dip -> (dip_idx, mult, off, parent在动作向量中的位置)
    mimic_plan = []
    for dip, (parent, mult, off) in mimic_map.items():
        mimic_plan.append({
            "dip_idx": name2idx[dip],
            "mult": mult,
            "off": off,
            "parent_pos": actuated_names.index(parent),
        })

    tip_by_name = {t: link_by_name.get(t) for t in tip_names}
    missing_tips = [t for t, idx in tip_by_name.items() if idx is None]
    if missing_tips:
        raise RuntimeError(f"URDF 缺少指尖 link: {missing_tips}")
    return {
        "side": side,
        "joint_by_name": name2idx,
        "names": actuated_names,
        "actuated_idx": [name2idx[nm] for nm in actuated_names],
        "mimic_plan": mimic_plan,
        "link_by_name": link_by_name,
        "tip_by_name": tip_by_name,
        "idx2name": {idx: nm for nm, idx in link_by_name.items()},
    }


def load_o6_hand(base_position=(0, 0, 0.25),
                 base_orientation=None,
                 side: str = None,
                 use_fixed_base: bool = True):
    """加载 O6 手。默认：手指指向 -z（朝向桌面，适合 GUI 微调）。

    base_orientation: None -> 手坐标 +z 旋转 pi 指向世界 -z。
    """
    side = (side or config.HAND_SIDE_DEFAULT).lower()
    urdf = str(config.o6_urdf_path(side))
    if not os.path.exists(urdf):
        raise FileNotFoundError(f"O6 URDF 不存在: {urdf}")
    if base_orientation is None:
        base_orientation = p.getQuaternionFromEuler([math.pi, 0, 0])
    elif len(base_orientation) == 3:
        base_orientation = p.getQuaternionFromEuler(list(base_orientation))
    hand_id = p.loadURDF(urdf, basePosition=list(base_position),
                         baseOrientation=list(base_orientation),
                         useFixedBase=use_fixed_base)
    table = _joint_table(hand_id, side)
    table["id"] = hand_id
    table["urdf"] = urdf
    table["base_position"] = np.asarray(base_position, float)
    return table


def actuated_limits(table: dict):
    """返回主动关节 (lower, upper) 数组（按动作顺序）。"""
    lo, up = [], []
    for j in table["actuated_idx"]:
        info = p.getJointInfo(table["id"], j)
        lo.append(info[8])
        up.append(info[9])
    return np.asarray(lo, float), np.asarray(up, float)


def set_hand_joints(table: dict, angles_rad, forces=0.5):
    """下发主动关节目标角（弧度），并显式驱动 mimic 随动关节。"""
    hand_id = table["id"]
    angles_rad = np.asarray(angles_rad, float).reshape(-1)
    if len(angles_rad) != len(table["actuated_idx"]):
        raise ValueError(
            f"需要 {len(table['actuated_idx'])} 个关节角，收到 {len(angles_rad)}")

    p.setJointMotorControlArray(
        hand_id, table["actuated_idx"], p.POSITION_CONTROL,
        targetPositions=list(angles_rad),
        forces=[forces] * len(table["actuated_idx"]))

    if table["mimic_plan"]:
        dip_ids = [m["dip_idx"] for m in table["mimic_plan"]]
        targets = [m["mult"] * angles_rad[m["parent_pos"]] + m["off"]
                   for m in table["mimic_plan"]]
        p.setJointMotorControlArray(
            hand_id, dip_ids, p.POSITION_CONTROL,
            targetPositions=targets, forces=[forces] * len(dip_ids))


def move_hand(table: dict, pos, orn_euler):
    """移动手腕基座，并同步 table["base_position"]（位置契约收敛到此函数）。

    orn_euler: 3 个欧拉角（弧度），或直接给 4 元数列表。
    """
    orn = (p.getQuaternionFromEuler(list(orn_euler))
           if len(orn_euler) == 3 else list(orn_euler))
    p.resetBasePositionAndOrientation(table["id"], list(pos), orn)
    table["base_position"] = np.asarray(pos, float)


def hand_open(table: dict, forces=0.5):
    """全张开（主动关节全 0）。"""
    set_hand_joints(table, [0.0] * len(table["actuated_idx"]), forces)


def get_joint_positions(table: dict):
    """返回主动关节当前角度（弧度）。"""
    states = p.getJointStates(table["id"], table["actuated_idx"])
    return np.array([s[0] for s in states], float)


def get_fingertip_poses(table: dict):
    """返回指尖 link 世界坐标 {名称: pos}。"""
    out = {}
    for name, idx in table["tip_by_name"].items():
        if idx is None:
            continue
        ls = p.getLinkState(table["id"], idx)
        out[name] = np.asarray(ls[0], float)
    return out


def finger_contacts_with(table: dict, other_body: int, tip_only: bool = True):
    """手指与 other_body 的接触列表 [{link, pos, normal_force}, ...]。"""
    idx2name = table["idx2name"]
    tip_idx = {idx for idx in table["tip_by_name"].values() if idx is not None}
    out = []
    for pt in p.getContactPoints(table["id"], other_body):
        link_a = pt[3]
        if tip_only and link_a not in tip_idx:
            continue
        if link_a in idx2name:
            name = idx2name[link_a]
        else:
            name = f"link{link_a}"
        out.append({"link": name, "pos": np.asarray(pt[6]),
                    "normal_force": pt[9]})
    return out


# ------------------------------------------------------------------
# 螺母
# ------------------------------------------------------------------

def load_nut(position=(0.0, 0.0, 0.02), yaw: float = 0.0, fixed=False,
             size: str = None):
    """桌面上方生成螺母（尺寸由 size 指定，None=默认 M8）；yaw 为绕 z 轴转角。"""
    _, urdf = nut_mod.ensure_nut_assets(size)
    orn = p.getQuaternionFromEuler([0, 0, yaw])
    return p.loadURDF(str(urdf), basePosition=list(position),
                      baseOrientation=list(orn), useFixedBase=fixed)


def set_nut_friction(body: int, lateral=0.8, spinning=0.05, rolling=0.05):
    p.changeDynamics(body, -1, lateralFriction=lateral,
                     spinningFriction=spinning, rollingFriction=rolling)


# ------------------------------------------------------------------
# 一键场景
# ------------------------------------------------------------------

def build_m1_scene(mode="DIRECT", hand_pose=(0.0, 0.0, 0.22),
                   hand_rpy=None, nut_xy=(0.0, 0.0), nut_yaw=0.0,
                   hand_side=None, nut_z=None, size=None):
    """M1 标准场景：地面 + 螺母(size 规格，默认 M8) + O6 手。返回 dict。"""
    connect(mode)
    ground = load_ground()
    if hand_rpy is None:
        hand_rpy = [math.pi, 0, 0]
    hand_table = load_o6_hand(base_position=list(hand_pose),
                              base_orientation=list(hand_rpy),
                              side=hand_side)
    if nut_z is None:
        nut_z = config.nut_spec(size)["height"] / 2 + 0.002
    nut = load_nut(position=[nut_xy[0], nut_xy[1], nut_z], yaw=nut_yaw,
                   size=size)
    hand_open(hand_table)
    set_nut_friction(nut)
    return {"ground": ground, "hand": hand_table, "nut": nut}
