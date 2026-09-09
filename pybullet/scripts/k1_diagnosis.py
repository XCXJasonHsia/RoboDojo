# -*- coding: utf-8 -*-
"""诊断 K1 段（零位→悬停点）执行失败：碰撞 or 电机跟踪不足。

复现 bimanual_flow 的初始化与 K1 规划，然后按同样的关节插值执行，
每帧检查：接触点（workstation vs 桌/框/筐/螺母）、逐关节跟踪误差。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import math
import numpy as np
import pybullet as p

from fivefinger_sim import scene, bimanual as bi

DT = 1.0 / 240.0
MAX_VEL = 3.0
HOVER = 0.15
TARGET = [0.28, 0.30, 0.77]
STAGING = [0.30, 0.00, 0.75]

scene.connect("DIRECT")
ws = bi.load_workstation()
ground = scene.load_ground()
table = bi.load_table(bi.LAYOUT)
frame = bi.load_frame(bi.LAYOUT)
basket = bi.load_basket(bi.LAYOUT)
nut = scene.load_nut(position=TARGET, size="M27")
props = {table: "table", nut: "nut"}
for i in frame:
    props[i] = "frame"
for i in basket:
    props[i] = "basket"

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

tip_k1 = [TARGET[0], TARGET[1], TARGET[2] + HOVER]
orn, err = bi.solve_palm_parallel(ws, "left", tip_k1, tol_mm=3.0)
q7 = np.asarray([p.getJointState(ws["id"], j)[0]
                 for j in ws["arm_idx"]["left"]], float)
print(f"[plan] K1 偏差={err*1000:.1f}mm q7={np.round(q7, 3)}")

# 执行：复刻 flow 的插值
bi.hang(ws)
idxs = ws["arm_idx"]["left"]
for j in idxs:
    p.setJointMotorControl2(ws["id"], j, p.POSITION_CONTROL,
                            targetPosition=0.0, force=20.0,
                            maxVelocity=MAX_VEL)
for _ in range(60):
    p.stepSimulation()

q_from = np.zeros(7)
dq = q7 - q_from
n = max(20, min(480, int(math.ceil(float(np.abs(dq).max()) * 1.5
                                    / (MAX_VEL * DT)))))
print(f"[exec] n={n} dq_max={float(np.abs(dq).max()):.3f}")
first_contact = None
arm_contacts = {}   # 臂/手链接 → set(碰撞对象描述)
for k in range(1, n + 1):
    u = k / n
    s = u * u * (3 - 2 * u)
    qt = q_from + dq * s
    for j, v in zip(idxs, qt):
        p.setJointMotorControl2(ws["id"], j, p.POSITION_CONTROL,
                                targetPosition=v, force=20.0,
                                maxVelocity=MAX_VEL)
    p.stepSimulation()
    cps = p.getContactPoints(bodyA=ws["id"])
    if cps and first_contact is None:
        first_contact = (k, len(cps))
    # 元组顺序: [0]flag [1]bodyA [2]bodyB [3]linkA [4]linkB
    #           [5]posA [8]contactDistance [9]normalForce
    for c in cps:
        if c[3] < 0:
            continue
        jn = p.getJointInfo(ws["id"], c[3])[12].decode()
        if "arm_left" in jn or "hand_left" in jn:
            key = jn
            ob = props.get(c[2], f"body{c[2]}")
            arm_contacts.setdefault(key, set()).add(
                f"{ob}@{np.round(c[5], 3)}")
    if k % 60 == 0 or k == n:
        lag = max(abs(p.getJointState(ws["id"], j)[0] - t)
                  for j, t in zip(idxs, qt))
        tip = np.asarray(p.getLinkState(ws["id"],
                                        ws["tip_index"]["left"])[0])
        nc = len(p.getContactPoints(bodyA=ws["id"]))
        print(f"  frame {k:4d} lag={lag*1000:7.1f}mrad "
              f"contacts={nc} tip={np.round(tip, 3)}")
if first_contact:
    print(f"[contact] 首次接触 frame {first_contact[0]}: "
          f"{first_contact[1]} 个接触点")
else:
    print("[contact] 全程无接触")
print("[arm-contacts] 左臂/手链接接触记录：")
for k in sorted(arm_contacts):
    print(f"  {k}: {sorted(arm_contacts[k])}")
# 收尾 120 帧保持
for i in range(120):
    for j, v in zip(idxs, q7):
        p.setJointMotorControl2(ws["id"], j, p.POSITION_CONTROL,
                                targetPosition=v, force=20.0,
                                maxVelocity=MAX_VEL)
    p.stepSimulation()
    if i % 40 == 39:
        lag = max(abs(p.getJointState(ws["id"], j)[0] - t)
                  for j, t in zip(idxs, q7))
        nc = len(p.getContactPoints(bodyA=ws["id"]))
        print(f"  settle {i+1:3d} lag={lag*1000:7.1f}mrad contacts={nc}")
lag = max(abs(p.getJointState(ws["id"], j)[0] - t)
          for j, t in zip(idxs, q7))
print(f"[final] lag={lag*1000:.1f}mrad "
      f"contacts={len(p.getContactPoints(bodyA=ws['id']))}")
p.disconnect()
