# -*- coding: utf-8 -*-
"""M1 交互搜参工具（路线 A：人为先验）—— 近景 HUD + 在线采集版。

图形窗口中用滑块遥控 O6 手（右手默认）：
  - Wrist X/Y/Z (mm) + Roll/Pitch/Yaw (deg)：6 DOF 虚拟手腕
  - 6 根手指关节（0-100%，按各关节限位换算弧度）
  - Nut X/Y (mm) + Yaw (deg)：螺母位置/朝向

左侧面板**可点击按钮**：
  - P1~P4：手指姿态预设。优先从 data/hand_geometry*.csv（取最新一份）
    自动挑选当前螺母规格的 Top-N 可行解（判据：拇指↔某指 3D 开口距
    ∈ [对边+2, 对边+30] mm 且指尖高度差 ≤ 15mm）；无 CSV 时回退内置值。
  - Z85/105/130：快捷手腕高度 (mm)。
  - Scan fingers：以当前拇指 yaw/pitch 为中心，四指弯曲量 0.30~1.00
    扫 15 档（纯几何：扫描期间临时把螺母移开），HUD 实时显示进度，
    完成后自动把最优弯曲量载入，并追加写入 data/gui_scan_<规格>.csv。
  - Probe down：保持当前手指姿态，腕基座从当前高度向下 2mm 步进下探，
    报出首次接触高度与接触 link 后自动回到原高度，结果追加写入
    data/gui_probe_<规格>.csv。

Scan/Probe 运行期间（HUD 的 job 行有进度）：滑块不生效、S/R/P 键暂停、
其余按钮点击被忽略；Q 仍可退出。采集结束后场景自动恢复（手指回到
扫描前姿态、螺母移回滑块位置、手腕回到原高度）。CSV 一律追加写，
带 time 列，绝不清空旧数据。

预设载入采用"覆盖值"机制（PyBullet 不支持原位改滑块值）：点击后
实际姿态立即变化（HUD 的 preset/F% 行显示实际生效值），随后一旦
手动拖动对应滑块，该滑块即恢复控制权。

HUD 文字锚定在相机近裁剪面外侧约 3.5cm 处：不会被场景物体遮挡；
字号按实测映射换算（见 Hud._text_size，size<0.3 时 PyBullet 不渲染）。

稳定性：滑块值变化时才 reset 位姿（避免每帧强制复位导致螺母抖动）；
按 P 切换"螺母固定"（mass=0 静止）。

**抓取自动判定**：当 ≥2 个指尖以有效法向力稳定接触螺母约 0.8s，
自动执行"验抓"——临时解除螺母固定，抬手 5cm，观察螺母是否随手上移
≥2cm 且 ≥2 指尖保持接触；随后落回原高度、螺母放回、固定状态还原。
判定成功：提示音（嘟嘟）+ HUD 绿色 OK + **自动保存**当前姿态。
保存文件按规格分开：config/grasp_o6_interactive_m8/m27/m45.yaml。

快捷键（需先点击 3D 窗口使其获得焦点）：
  S  保存当前姿态到 config/grasp_o6_interactive.yaml
  R  手指全张开复位（不移动手腕）
  P  切换螺母固定/自由（固定时螺母锁回滑块指定位置）
  Q  退出

命令行参数：
  --hud left   HUD 放窗口左上角（可能与左侧 Explorer 面板重叠）
  --hud right  默认，HUD 放右半区
  --nut NAME   螺母规格（M8/M27/M45，默认 M8；真机为 M27~M45）

运行：python pybullet/tools/interactive_tune.py   （在项目根目录）
"""
import csv
import math
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pybullet as p
import yaml

try:
    import winsound  # Windows 提示音（验抓成功）
except ImportError:
    winsound = None

from fivefinger_sim import config, scene

_FINGER_LABELS = ["ThumbYaw", "ThumbPitch", "Index",
                  "Middle", "Ring", "Pinky"]
def _out_cfg(nut_name):
    """保存路径按螺母规格分文件，避免 M27/M45 姿态互相覆盖。"""
    return (config.PROJECT_ROOT / "config"
            / f"grasp_o6_interactive_{(nut_name or 'm8').lower()}.yaml")
_DATA_DIR = config.PROJECT_ROOT / "data"

# HUD 锚点到相机的距离（m）：紧贴近裁剪面外侧，保证永远压在场景之上
_HUD_DIST = 0.035
# HUD 正文字号（屏幕像素）：浅灰背景上用大字号 + 深色系保证对比度
_HUD_PX_TITLE = 36
_HUD_PX = 30
# 深色 HUD 配色（背景为浅灰 ~RGB204，浅色字不可读）
_C_TITLE = (0, 0, 0)          # 黑
_C_INFO = (0, 0, 0.6)         # 深蓝：preset/F%
_C_JOB = (0.55, 0, 0.55)      # 深紫：Scan/Probe 状态
_C_OK = (0, 0.45, 0)          # 深绿：达标/接触
_C_WARN = (0.75, 0.3, 0)      # 深橙：未达标
_C_COORD = (0, 0.25, 0.6)     # 深蓝：坐标行
# 滑块死区：变化超过该值才真正 reset 位姿
_CHANGE_EPS = 5e-4

# 回退预设：data/hand_geometry*.csv 不存在时使用
# f = [thumb_yaw%, thumb_pitch%, index%, middle%, ring%, pinky%]
_PRESETS_FALLBACK = [
    {"label": "M27 wrap100",      "f": [0, 100, 100, 100, 100, 100]},
    {"label": "M27 soft81",       "f": [0, 70, 81, 81, 81, 81]},
    {"label": "M45 span100",      "f": [0, 69, 100, 100, 100, 100]},
    {"label": "M45 span81",       "f": [0, 69, 81, 81, 81, 81]},
]
_Z_QUICK = [("Z85mm", 85), ("Z105mm", 105), ("Z130mm", 130)]

# Scan / Probe 参数
_SCAN_FRACS = np.linspace(0.30, 1.00, 15)  # 四指弯曲量扫描档
_SCAN_FRAMES = 6      # 每档等待帧数（等关节到位）
_PROBE_STEP = 0.002   # 下探步长 m
_PROBE_MAX_DROP = 0.08   # 最大下探深度 m
_PROBE_FRAMES = 4     # 每步等待帧数（等接触建立）

# Grasp 自动验抓参数
_GRASP_HOLD_FRAMES = 48   # ≥2 指尖稳定接触持续帧数（约 0.8s）后自动验抓
_GRASP_LIFT = 0.05        # 验抓上抬高度 m
_GRASP_LIFT_STEPS = 16
_GRASP_STEP_FRAMES = 3
_GRASP_HOLD_TEST_FRAMES = 20  # 抬升顶部的保持观察帧数
_GRASP_MIN_RISE = 0.02    # 判定成功：螺母随手上抬 ≥2cm
_GRASP_MIN_TIPS = 2       # 且 ≥2 个指尖保持接触
_GRASP_FORCE_MIN = 0.05   # 计入"有效接触"的最小法向力 N
_GRASP_COOLDOWN_FRAMES = 300  # 验抓后的冷却帧数（约 5s），防止反复触发


class _Slider:
    """addUserDebugParameter 滑块封装：read() 返回带 scale 后的值。

    注意：本版本 pybullet 的 addUserDebugParameter **不支持**
    replaceItemUniqueId 参数（会 TypeError），也无法原位改滑块值。
    因此预设载入用 override 机制：set_display() 记录一个"生效值"，
    用户一旦拖动该滑块（raw 与上次不同）覆盖即自动失效，回到滑块值。
    滑块 UI 位置不动，实际生效值以 HUD 显示为准。
    """

    def __init__(self, name, lo, hi, start, scale=1.0):
        self.name = name
        self.lo = lo
        self.hi = hi
        self.scale = scale
        self.id = p.addUserDebugParameter(name, lo, hi, start)
        self.override = None  # 滑块坐标系（未乘 scale）的强制生效值
        self.last_raw = float(start)

    def read(self):
        raw = p.readUserDebugParameter(self.id)
        if self.override is not None and abs(raw - self.last_raw) > 1e-6:
            self.override = None  # 用户拖动了滑块 -> 预设覆盖失效
        self.last_raw = raw
        v = self.override if self.override is not None else raw
        return v * self.scale

    def set_display(self, v):
        """预设载入：强制该滑块的生效值（滑块坐标系）。"""
        self.override = float(max(self.lo, min(self.hi, v)))


class _Button:
    """瞬间按钮：倒置滑杆（min=1, max=0），GUI 显示为按钮。

    本版本 pybullet 的 addUserDebugParameter 不支持 replaceItemUniqueId，
    且 min==max 会直接崩溃进程，因此点击后用
    removeUserDebugItem + 重新创建来复位（重建的按钮会挪到面板末尾）。
    """

    def __init__(self, name):
        self.name = name
        self.id = p.addUserDebugParameter(name, 1, 0, 0)
        self.last = 0.0

    def pressed(self):
        try:
            v = p.readUserDebugParameter(self.id)
        except p.error:
            return False
        hit = bool(v > 0.5 and self.last <= 0.5)
        self.last = v
        if hit:  # 复位，避免"按住不放重复触发"
            try:
                p.removeUserDebugItem(self.id)
            except p.error:
                pass
            self.id = p.addUserDebugParameter(self.name, 1, 0, 0)
            self.last = 0.0
        return hit


def _changed(vals, last, eps=_CHANGE_EPS):
    """滑块值相对上次应用值是否变化（避免每帧 reset 造成物体抖动）。"""
    if last is None:
        return True
    return any(abs(a - b) > eps for a, b in zip(vals, last))


# ------------------------------------------------------------------
# 预设（CSV 自动挑选）与 CSV 追加写
# ------------------------------------------------------------------

def _presets_from_csv(spec_name, lo, up, topn=4):
    """从最新的 data/hand_geometry*.csv 挑当前规格的 Top-N 可行解。

    可行判据与 collect_hand_geometry 的摘要一致：
      拇指↔某指 3D 开口距 ∈ [对边+2, 对边+30] mm，指尖高度差 ≤ 15mm。
    lo/up 为主动关节限位数组（把 CSV 里的弧度换算成滑块百分比）。
    无文件 / 解析失败 / 无可行行时返回 None（调用方回退内置预设）。
    """
    target = config.nut_spec(spec_name)["across_flats"] * 1000.0
    files = sorted(_DATA_DIR.glob("hand_geometry*.csv"),
                   key=lambda f: f.stat().st_mtime)
    if not files:
        return None
    try:
        hits = []
        with files[-1].open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                best = None
                for nm in ("index", "middle", "ring", "pinky"):
                    d3 = float(r[f"d3_thumb_{nm}"])
                    dz = abs(float(r["tip_thumb_distal_z"])
                             - float(r[f"tip_{nm}_distal_z"]))
                    if target + 2.0 <= d3 <= target + 30.0 and dz <= 15.0:
                        if best is None or abs(d3 - target) < abs(best[1] - target):
                            best = (nm, d3)
                if best:
                    hits.append((abs(best[1] - target), r, best))
        if not hits:
            return None
        hits.sort(key=lambda t: t[0])
        out, seen = [], set()
        for _, r, (nm, d3) in hits:
            key = (round(float(r["ty_deg"]), 1), round(float(r["tp_deg"]), 1),
                   round(float(r["frac"]), 2))
            if key in seen:
                continue
            seen.add(key)
            ty_pct = (float(r["ty"]) - lo[0]) / (up[0] - lo[0]) * 100.0
            tp_pct = (float(r["tp"]) - lo[1]) / (up[1] - lo[1]) * 100.0
            fr_pct = float(r["frac"]) * 100.0
            out.append({
                "label": (f"{spec_name} {nm[:3]} d{d3:.0f}mm "
                          f"ty{key[0]:.0f}/tp{key[1]:.0f}/f{key[2]:.2f}"),
                "f": [ty_pct, tp_pct, fr_pct, fr_pct, fr_pct, fr_pct],
            })
            if len(out) >= topn:
                break
        return out or None
    except Exception as e:
        print(f"[presets] 解析 {files[-1].name} 失败，用内置预设: {e}",
              flush=True)
        return None


def _append_csv(path, rows):
    """追加写 CSV：文件不存在才写表头；行首加 time 列；从不清空。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time"] + list(rows[0].keys()))
        ts = datetime.now().strftime("%H:%M:%S")
        for r in rows:
            w.writerow([ts] + list(r.values()))
    print(f"[saved] {path} (+{len(rows)} rows)", flush=True)


# ------------------------------------------------------------------
# 屏幕固定 HUD
# ------------------------------------------------------------------

class Hud:
    """把 debug 文字锚定到相机近处，实现"屏幕固定、永不遮挡、字号清晰"。"""

    def __init__(self):
        self._items = {}  # key -> uid

    @staticmethod
    def _anchor(u01, v01, dist=_HUD_DIST):
        """反投影屏幕坐标 (u01, v01)，取近裁剪面上该点再向场景推进 dist 米。"""
        cam = p.getDebugVisualizerCamera()
        view = np.array(cam[2], float).reshape(4, 4, order="F")
        proj = np.array(cam[3], float).reshape(4, 4, order="F")
        try:
            vpinv = np.linalg.inv(proj @ view)
        except np.linalg.LinAlgError:
            return [0, 0, 0.5]
        x_ndc = 2.0 * u01 - 1.0
        y_ndc = 1.0 - 2.0 * v01
        near = vpinv @ np.array([x_ndc, y_ndc, -1.0, 1.0])
        near = (near[:3] / near[3]) if abs(near[3]) > 1e-9 else near[:3]
        far = vpinv @ np.array([x_ndc, y_ndc, 1.0, 1.0])
        far = (far[:3] / far[3]) if abs(far[3]) > 1e-9 else far[:3]
        d = far - near
        n = np.linalg.norm(d)
        return (near + d * (dist / n)).tolist() if n > 1e-9 else [0, 0, 0.5]

    @staticmethod
    def _text_size(target_px, dist=_HUD_DIST):
        """换算 addUserDebugText 的 textSize。

        实测标定（锚点在相机前≈0.135m、窗口高≈1600px）：
          size 0.3→12px, 0.6→20px, 1.0→30px, 1.5→40px
        即 px ≈ 20*size + 10；size < ~0.3 时 PyBullet 直接不渲染，
        因此反解后夹到 [0.3, 2.0]。注意该映射与像素级世界换算无关，
        请勿改回"按视场角/距离换算米制字号"的公式。
        """
        size = (float(target_px) - 10.0) / 20.0
        return float(np.clip(size, 0.3, 2.0))

    def draw(self, key, text, u01, v01, color=(1, 1, 0), target_px=_HUD_PX):
        pos = self._anchor(u01, v01)
        size = self._text_size(target_px)
        uid = self._items.get(key)
        if uid is None:
            uid = p.addUserDebugText(text, pos, textColorRGB=color,
                                     textSize=size)
            self._items[key] = uid
        else:
            p.addUserDebugText(text, pos, textColorRGB=color, textSize=size,
                               replaceItemUniqueId=uid)


def _short(name: str) -> str:
    return name.replace("rh_", "").replace("lh_", "").replace("_", " ")


def _hud_anchor(side: str):
    return 0.012 if side == "left" else 0.50


def _place_nut(nut, nut_vals, spec=None):
    """按滑块摆放螺母，z 取自然静止高度（半厚+2mm 余量），避免落下弹跳。"""
    spec = spec or config.NUT_SPEC
    z = spec["height"] / 2.0 + 0.002
    p.resetBasePositionAndOrientation(
        nut, [nut_vals[0], nut_vals[1], z],
        p.getQuaternionFromEuler([0, 0, nut_vals[2]]))


# ------------------------------------------------------------------
# 在线采集任务（Scan / Probe）：分帧执行，不卡 GUI
# ------------------------------------------------------------------

def _start_scan(size, finger_now, nut):
    """开始四指弯曲量扫描：临时把螺母移开（纯几何测量）。"""
    nut_pos, nut_orn = p.getBasePositionAndOrientation(nut)
    p.resetBasePositionAndOrientation(
        nut, [nut_pos[0] + 0.15, nut_pos[1], nut_pos[2]], nut_orn)
    return {"kind": "scan", "size": size, "phase": "set", "i": 0, "wait": 0,
            "rows": [], "best": None, "status": "", "done": False,
            "ty": float(finger_now[0]), "tp": float(finger_now[1]),
            "cur_frac": 0.0}


def _start_probe(size, wrist_vals):
    """开始下探探针：保持当前手指姿态，腕基座从当前高度向下步进。"""
    z0 = float(wrist_vals[2])
    return {"kind": "probe", "size": size, "phase": "set", "i": 0, "wait": 0,
            "z0": z0, "orn": list(wrist_vals[3:6]),
            "xy": [float(wrist_vals[0]), float(wrist_vals[1])],
            "z_min": max(0.025, z0 - _PROBE_MAX_DROP),
            "status": "", "done": False}


def _start_grasp(size, wrist_vals, pin, finger_rad):
    """自动验抓：临时解除螺母固定 → 抬手 5cm → 判定螺母是否跟升 →
    落回原高度并恢复现场。成功判据见 _GRASP_MIN_RISE / _GRASP_MIN_TIPS。
    finger_rad 为触发时的手指角快照，随结果一起写入尝试记录。"""
    return {"kind": "grasp", "size": size, "phase": "settle", "i": 0,
            "wait": 0, "z0": float(wrist_vals[2]),
            "orn": list(wrist_vals[3:6]),
            "xy": [float(wrist_vals[0]), float(wrist_vals[1])],
            "fingers_rad": [float(v) for v in finger_rad],
            "was_pin": pin, "nut_z0": None, "rise_max": 0.0,
            "tips_max": 0, "status": "TEST: prepare", "done": False,
            "ok": False}


def _step_job(job, hand, spec, fsl, nut, up):
    """推进 Scan/Probe 一个节拍；结束后置 job["done"]/["status"]。"""
    target_mm = spec["across_flats"] * 1000.0

    if job["kind"] == "scan":
        if job["phase"] == "done":
            if job["best"]:
                nm, d3, frac = job["best"]
                for i in range(2, 6):
                    fsl[i].set_display(float(frac * 100.0))
                job["status"] = (f"scan best: {nm} f={frac:.2f} "
                                 f"d3={d3:.1f}mm (loaded)")
            else:
                job["status"] = "scan: none within target range"
            if job["rows"]:
                _append_csv(_DATA_DIR / f"gui_scan_{job['size']}.csv",
                            job["rows"])
            job["done"] = True
            return job["status"]
        if job["phase"] == "set":
            job["cur_frac"] = float(_SCAN_FRACS[job["i"]])
            ang = ([job["ty"], job["tp"]]
                   + [job["cur_frac"] * float(up[i]) for i in range(2, 6)])
            scene.set_hand_joints(hand, ang, forces=2.0)
            job["phase"] = "wait"
            job["wait"] = _SCAN_FRAMES
        else:  # wait：等关节到位后测指尖
            job["wait"] -= 1
            if job["wait"] <= 0:
                tips = scene.get_fingertip_poses(hand)
                pfx = "rh_" if hand["side"] == "right" else "lh_"
                tmb = tips.get(pfx + "thumb_distal")
                row = {"ty_deg": round(math.degrees(job["ty"]), 1),
                       "tp_deg": round(math.degrees(job["tp"]), 1),
                       "frac": round(job["cur_frac"], 3)}
                for nm in ("index", "middle", "ring", "pinky"):
                    tip = tips.get(pfx + nm + "_distal")
                    d3 = (float(np.linalg.norm(np.asarray(tip)
                                               - np.asarray(tmb))) * 1000.0
                          if tip is not None and tmb is not None
                          else float("nan"))
                    row[f"d3_{nm}_mm"] = round(d3, 1)
                    if d3 == d3 and (job["best"] is None
                                     or abs(d3 - target_mm)
                                     < abs(job["best"][1] - target_mm)):
                        job["best"] = (nm, d3, job["cur_frac"])
                job["rows"].append(row)
                job["i"] += 1
                job["phase"] = ("set" if job["i"] < len(_SCAN_FRACS)
                                else "done")
        return (f"scan {min(job['i'] + 1, len(_SCAN_FRACS))}"
                f"/{len(_SCAN_FRACS)} f={job['cur_frac']:.2f}")

    if job["kind"] == "grasp":
        return _step_grasp(job, hand, spec, nut)

    # ---- probe ----
    z = job["z0"] - job["i"] * _PROBE_STEP
    if job["phase"] == "set":
        if z < job["z_min"]:
            job["status"] = "probe: no contact (bottom reached)"
            job["done"] = True
            return job["status"]
        p.resetBasePositionAndOrientation(
            hand["id"], [job["xy"][0], job["xy"][1], z],
            p.getQuaternionFromEuler(job["orn"]))
        job["phase"] = "wait"
        job["wait"] = _PROBE_FRAMES
    else:  # wait：等接触建立
        job["wait"] -= 1
        if job["wait"] <= 0:
            cs = scene.finger_contacts_with(hand, nut, tip_only=False)
            if cs:
                links = sorted({c["link"] for c in cs})
                job["status"] = (f"probe: first contact z={z*1000:.1f}mm "
                                 f"{'|'.join(_short(l) for l in links)}")
                _append_csv(_DATA_DIR / f"gui_probe_{job['size']}.csv",
                            [{"z_base_mm": round(z * 1000, 1),
                              "n_contact": len(cs),
                              "links": "|".join(links)}])
                job["done"] = True
                return job["status"]
            job["i"] += 1
            job["phase"] = "set"
    return f"probe z={z*1000:.1f}mm"


def _step_grasp(job, hand, spec, nut):
    """自动验抓状态机：settle(解除固定) → lift(抬手) → hold(保持观察)
    → descend(落回) → restore(出结论)。每帧跟踪螺母升幅与指尖接触数。"""
    if job["phase"] == "settle":
        if job["nut_z0"] is None:  # 首帧：临时解除螺母固定
            p.changeDynamics(nut, -1, mass=spec["mass"])
            job["wait"] = 8
            job["nut_z0"] = -1.0
        else:
            job["wait"] -= 1
            if job["wait"] <= 0:
                job["nut_z0"] = float(
                    p.getBasePositionAndOrientation(nut)[0][2])
                job["phase"] = "lift"
                job["i"] = 0
                job["wait"] = 0
        job["status"] = "TEST: nut freed, settling"
        return job["status"]

    if job["phase"] in ("lift", "descend"):
        frac = min(job["i"], _GRASP_LIFT_STEPS) / _GRASP_LIFT_STEPS
        dz = _GRASP_LIFT * (frac if job["phase"] == "lift" else 1.0 - frac)
        if job["wait"] <= 0:
            p.resetBasePositionAndOrientation(
                hand["id"], [job["xy"][0], job["xy"][1], job["z0"] + dz],
                p.getQuaternionFromEuler(job["orn"]))
            job["wait"] = _GRASP_STEP_FRAMES
            job["i"] += 1
            if job["i"] > _GRASP_LIFT_STEPS:
                job["i"] = _GRASP_LIFT_STEPS
                job["wait"] = 0
                if job["phase"] == "lift":
                    job["phase"] = "hold"
                    job["wait"] = _GRASP_HOLD_TEST_FRAMES
                else:
                    job["phase"] = "restore"
        else:
            job["wait"] -= 1
        nz = float(p.getBasePositionAndOrientation(nut)[0][2])
        rise = nz - job["nut_z0"]
        job["rise_max"] = max(job["rise_max"], rise)
        n_tips = len({c["link"] for c in scene.finger_contacts_with(hand, nut)})
        job["tips_max"] = max(job["tips_max"], n_tips)
        job["status"] = (f"TEST: {job['phase']} dz={dz*1000:+.0f}mm "
                         f"rise={rise*1000:+.0f}mm tips={n_tips}")
        return job["status"]

    if job["phase"] == "hold":
        job["wait"] -= 1
        nz = float(p.getBasePositionAndOrientation(nut)[0][2])
        rise = nz - job["nut_z0"]
        job["rise_max"] = max(job["rise_max"], rise)
        n_tips = len({c["link"] for c in scene.finger_contacts_with(hand, nut)})
        job["tips_max"] = max(job["tips_max"], n_tips)
        job["status"] = (f"TEST: hold rise={rise*1000:+.0f}mm "
                         f"tips={n_tips} ({max(job['wait'], 0)})")
        if job["wait"] <= 0:
            job["ok"] = (job["rise_max"] >= _GRASP_MIN_RISE
                         and job["tips_max"] >= _GRASP_MIN_TIPS)
            job["phase"] = "descend"
            job["i"] = 0
            job["wait"] = 0
        return job["status"]

    # restore：出结论；手/螺母的复位由主循环置 last_* = None 完成
    if job["ok"]:
        job["status"] = (f"OK! rise {job['rise_max']*1000:.0f}mm, "
                         f"{job['tips_max']} tips -> auto-saved")
    else:
        job["status"] = (f"FAIL: rise {job['rise_max']*1000:.0f}mm, "
                         f"{job['tips_max']} tips "
                         f"(need {_GRASP_MIN_RISE*1000:.0f}mm/"
                         f"{_GRASP_MIN_TIPS} tips)")
    job["done"] = True
    return job["status"]


def main():
    hud_side = "right"
    if "--hud" in sys.argv:
        i = sys.argv.index("--hud")
        if i + 1 < len(sys.argv):
            hud_side = sys.argv[i + 1]
    nut_name = "M8"
    if "--nut" in sys.argv:
        i = sys.argv.index("--nut")
        if i + 1 < len(sys.argv):
            nut_name = sys.argv[i + 1].upper()
    spec = config.nut_spec(nut_name)
    u0 = _hud_anchor(hud_side)

    scene.connect("GUI")
    scene.load_ground()
    hand = scene.load_o6_hand(base_position=(0.0, 0.0, 0.135),
                              base_orientation=[math.pi, 0, 0])
    nut = scene.load_nut(position=[0.0, 0.0,
                                   spec["height"] / 2 + 0.002],
                         yaw=0.0, size=nut_name)
    scene.hand_open(hand)
    scene.set_nut_friction(nut)
    p.setRealTimeSimulation(1)

    p.resetDebugVisualizerCamera(cameraDistance=0.5, cameraYaw=45,
                                 cameraPitch=-35,
                                 cameraTargetPosition=[0, 0, 0.1])

    sliders = {
        "x": _Slider("Wrist X (mm)", -150, 150, 0, 0.001),
        "y": _Slider("Wrist Y (mm)", -150, 150, 0, 0.001),
        "z": _Slider("Wrist Z (mm)", 20, 320, 135, 0.001),
        "roll": _Slider("Wrist Roll (deg)", -180, 180, 180, math.pi / 180),
        "pitch": _Slider("Wrist Pitch (deg)", -180, 180, 0, math.pi / 180),
        "yaw": _Slider("Wrist Yaw (deg)", -180, 180, 0, math.pi / 180),
        "nx": _Slider("Nut X (mm)", -150, 150, 0, 0.001),
        "ny": _Slider("Nut Y (mm)", -150, 150, 0, 0.001),
        "nyaw": _Slider("Nut Yaw (deg)", -180, 180, 0, math.pi / 180),
    }
    lo, up = scene.actuated_limits(hand)
    fsl = []
    for i in range(len(hand["names"])):
        rng = up[i] - lo[i]
        fsl.append(_Slider(f"F{i+1} %", 0, 100, 0, rng / 100.0))

    # 预设按钮：优先 CSV 自动挑选，回退内置
    presets = _presets_from_csv(nut_name, lo, up)
    preset_src = ("data/hand_geometry*.csv (latest)"
                  if presets else "built-in fallback")
    if presets is None:
        presets = _PRESETS_FALLBACK
    preset_btns = []
    for i, pre in enumerate(presets, 1):
        preset_btns.append((_Button(f"P{i} {pre['label']}"), pre))
    for lbl, zmm in _Z_QUICK:
        preset_btns.append((_Button(lbl), {"label": lbl, "z": zmm}))
    btn_scan = _Button("Scan fingers")
    btn_probe = _Button("Probe down")
    btn_refine = _Button("Refine pose")

    # 收敛结果按钮：config/grasp_o6_<size>_refined.yaml 存在时出现
    side = hand["side"]
    refined_path = (config.PROJECT_ROOT / "config"
                    / f"grasp_o6_{nut_name}_{side}_refined.yaml")
    if refined_path.exists():
        try:
            rd = yaml.safe_load(refined_path.read_text(encoding="utf-8"))
            wp = rd["wrist_pose"]
            rp = {
                "label": "PR refined",
                "wrist": {"x": wp["x_m"] * 1000.0, "y": wp["y_m"] * 1000.0,
                          "z": wp["z_m"] * 1000.0,
                          "roll": math.degrees(wp.get("roll_rad", math.pi)),
                          "pitch": math.degrees(wp.get("pitch_rad", 0.0)),
                          "yaw": math.degrees(wp.get("yaw_rad", 0.0))},
                "f": [round((j["rad"] - lo[i]) / (up[i] - lo[i]) * 100.0, 1)
                      for i, j in enumerate(rd["joints"])],
                "nyaw": rd.get("nut_yaw_deg", 0.0),
            }
            preset_btns.insert(0, (_Button("PR refined"), rp))
            print(f"[refined] loaded {refined_path.name}: "
                  f"{rd.get('description', '')}", flush=True)
        except Exception as e:
            print(f"[refined] read failed: {e}", flush=True)

    hud = Hud()
    pin = True  # 默认固定螺母，方便调姿态；P 键切换
    p.changeDynamics(nut, -1, mass=0.0)
    job = None          # 当前采集任务（None=空闲）
    scan_status = "idle (Scan/Probe buttons)"

    print(__doc__)
    print(f"[info] HUD 位于窗口{'右半区' if hud_side=='right' else '左上角'}。"
          "点击 3D 窗口后按 S 保存 / R 复位手指 / P 固定螺母 / Q 退出。",
          flush=True)
    print(f"[presets] 来源: {preset_src}；Z85/105/130 快捷手腕高(mm)。"
          "Scan fingers=四指弯曲量快扫并载入最优；"
          "Probe down=当前姿态下探找首接触。", flush=True)

    last_beat = 0.0
    prev_touch = frozenset()
    last_wrist = last_nut = last_fingers = None
    last_preset = None
    grasp_hold = 0
    grasp_cooldown = 0
    grasp_status = ""
    tip_idx_name = ("index_distal", "thumb_distal")

    try:
        while True:
            # ---------------- 读滑块（采集期间照读不应用） ----------------
            wrist_vals = [sliders[k].read()
                          for k in ("x", "y", "z", "roll", "pitch", "yaw")]
            nut_vals = [sliders[k].read() for k in ("nx", "ny", "nyaw")]
            finger_vals = [s.read() for s in fsl]

            # ---------------- 按钮 ----------------
            for btn, pre in preset_btns:
                if btn.pressed() and job is None:
                    if "f" in pre:
                        for i, v in enumerate(pre["f"]):
                            fsl[i].set_display(float(v))
                        last_fingers = None
                    if "wrist" in pre:
                        for k in ("x", "y", "z"):
                            sliders[k].set_display(float(pre["wrist"][k]))
                        for k in ("roll", "pitch", "yaw"):
                            sliders[k].set_display(float(pre["wrist"][k]))
                        last_wrist = None
                    if "nyaw" in pre:
                        sliders["nyaw"].set_display(float(pre["nyaw"]))
                        last_nut = None
                    if "z" in pre:
                        sliders["z"].set_display(float(pre["z"]))
                        last_wrist = None
                    last_preset = pre.get("label", "")
                    print(f"[preset] {last_preset} "
                          f"f={pre.get('f')} z={pre.get('z')}", flush=True)
            if job is None:
                if btn_scan.pressed():
                    job = _start_scan(nut_name, finger_vals, nut)
                    print("[scan] start（螺母已临时移开）", flush=True)
                elif btn_probe.pressed():
                    job = _start_probe(nut_name, wrist_vals)
                    print("[probe] start", flush=True)
                elif btn_refine.pressed():
                    out_yaml = (config.PROJECT_ROOT / "config"
                                / f"grasp_o6_{nut_name}_{side}_refined.yaml")
                    log_path = _DATA_DIR / "refine_last.log"
                    cmd = [sys.executable, "-X", "utf8",
                           str(config.PROJECT_ROOT / "sim" / "scripts"
                               / "refine_grasp.py"),
                           "--size", nut_name,
                           # 负数开头的值必须用 = 形式传，否则 argparse 会
                           # 把 "-0.042,..." 当成选项
                           f"--angles={','.join(f'{v:.4f}' for v in finger_vals)}",
                           f"--x0={wrist_vals[0]:.4f}",
                           f"--y0={wrist_vals[1]:.4f}",
                           f"--z0={wrist_vals[2]:.4f}",
                           f"--orn={','.join(f'{v:.4f}' for v in wrist_vals[3:6])}",
                           f"--nut-yaw={math.degrees(sliders['nyaw'].read()):.1f}",
                           "--max-trials", "60",
                           "--out", str(out_yaml)]
                    log_f = open(log_path, "w", encoding="utf-8")
                    proc = subprocess.Popen(
                        cmd, cwd=str(config.PROJECT_ROOT),
                        stdout=log_f, stderr=subprocess.STDOUT)
                    job = {"kind": "refine", "proc": proc, "log_f": log_f,
                           "log_path": log_path, "out": out_yaml,
                           "t0": time.time()}
                    scan_status = "refine: started"
                    print(f"[refine] 后台搜索启动（当前姿态为初值，结果将存 "
                          f"{out_yaml.name} 并自动载入）", flush=True)

            # ---------------- 应用 / 采集推进 ----------------
            if job is not None and job["kind"] == "refine":
                proc = job["proc"]
                if proc.poll() is None:
                    try:
                        txt = job["log_path"].read_text(encoding="utf-8",
                                                        errors="ignore")
                        n = sum(txt.count(f"[{i:3d}]") for i in range(1, 99))
                        scan_status = (f"refine: running "
                                       f"{time.time()-job['t0']:.0f}s "
                                       f"({n} trials)")
                    except OSError:
                        scan_status = "refine: running"
                else:
                    job["log_f"].close()
                    ok = False
                    try:
                        txt = job["log_path"].read_text(encoding="utf-8",
                                                        errors="ignore")
                        ok = "SUCCESS" in txt
                    except OSError:
                        pass
                    if job["out"].exists():
                        try:
                            rd = yaml.safe_load(
                                job["out"].read_text(encoding="utf-8"))
                            wp = rd["wrist_pose"]
                            sliders["x"].set_display(wp["x_m"] * 1000.0)
                            sliders["y"].set_display(wp["y_m"] * 1000.0)
                            sliders["z"].set_display(wp["z_m"] * 1000.0)
                            sliders["roll"].set_display(
                                math.degrees(wp.get("roll_rad", math.pi)))
                            sliders["pitch"].set_display(
                                math.degrees(wp.get("pitch_rad", 0.0)))
                            sliders["yaw"].set_display(
                                math.degrees(wp.get("yaw_rad", 0.0)))
                            for i, j in enumerate(rd["joints"]):
                                fsl[i].set_display(
                                    (j["rad"] - lo[i]) / (up[i] - lo[i])
                                    * 100.0)
                            if "nut_yaw_deg" in rd:
                                sliders["nyaw"].set_display(
                                    float(rd["nut_yaw_deg"]))
                            last_wrist = last_nut = last_fingers = None
                        except Exception as e:
                            print(f"[refine] 结果载入失败: {e}", flush=True)
                    loaded = ", loaded" if job["out"].exists() else ""
                    scan_status = (f"refine: {'SUCCESS' if ok else 'FAIL'} "
                                   f"({time.time()-job['t0']:.0f}s){loaded}")
                    print(f"[refine] {scan_status}", flush=True)
                    job = None
            elif job is not None:
                _step_job(job, hand, spec, fsl, nut, up)
                if job.get("done"):
                    scan_status = job["status"]
                    print(f"[{job['kind']}] {scan_status}", flush=True)
                    if job["kind"] == "scan":
                        last_fingers = None   # 重新应用（含新载入的最优值）
                        last_nut = None       # 螺母移回滑块位置
                        if job.get("best"):
                            last_preset = f"scan f={job['best'][2]:.2f}"
                    elif job["kind"] == "grasp":
                        pin = job["was_pin"]  # 恢复用户的固定开关
                        grasp_cooldown = _GRASP_COOLDOWN_FRAMES
                        last_wrist = None     # 手腕落回滑块高度
                        last_nut = None       # 螺母放回滑块位置（按 pin 重设质量）
                        grasp_status = job["status"]
                        pct = {f"f{i+1}_pct": round(
                                   (r - lo[i]) / (up[i] - lo[i]) * 100.0, 1)
                               for i, r in enumerate(job["fingers_rad"])}
                        _append_csv(
                            _DATA_DIR / f"gui_attempts_{job['size']}.csv",
                            [{"event": "grasp_test", "ok": job["ok"],
                              "rise_max_mm": round(job["rise_max"]*1000, 1),
                              "tips_max": job["tips_max"],
                              "z_base_mm": round(job["z0"]*1000, 1),
                              "x_mm": round(job["xy"][0]*1000, 1),
                              "y_mm": round(job["xy"][1]*1000, 1),
                              **pct}])
                        if job["ok"]:
                            _save(sliders, hand, nut_name)
                            if winsound:
                                try:
                                    winsound.Beep(1200, 150)
                                    winsound.Beep(1800, 280)
                                except Exception:
                                    pass
                            print("*** [grasp] 抓取有效！姿态已自动保存 ***",
                                  flush=True)
                    else:
                        last_wrist = None     # 手腕回到滑块高度
                    job = None
            else:
                # 仅在值变化时复位（防抖动）
                if _changed(wrist_vals, last_wrist):
                    last_wrist = list(wrist_vals)
                    p.resetBasePositionAndOrientation(
                        hand["id"], wrist_vals[:3],
                        p.getQuaternionFromEuler(wrist_vals[3:6]))
                if _changed(nut_vals, last_nut):
                    last_nut = list(nut_vals)
                    _place_nut(nut, nut_vals, spec)
                    if pin:
                        p.changeDynamics(nut, -1, mass=0.0)
                if _changed(finger_vals, last_fingers):
                    last_fingers = list(finger_vals)
                    scene.set_hand_joints(hand, finger_vals)

            # ---------------- 数据 ----------------
            contacts = scene.finger_contacts_with(hand, nut)
            touch = sorted({c["link"] for c in contacts})
            tips_force = {c["link"] for c in contacts
                          if c["normal_force"] > _GRASP_FORCE_MIN}
            # 侧捏时接触发生在指节侧面（非指尖），验抓触发按全部 link 计
            links_force = {c["link"] for c in
                           scene.finger_contacts_with(hand, nut,
                                                      tip_only=False)
                           if c["normal_force"] > _GRASP_FORCE_MIN}
            nut_pos = np.asarray(p.getBasePositionAndOrientation(nut)[0])
            tips = scene.get_fingertip_poses(hand)
            pfx = "rh_" if hand["side"] == "right" else "lh_"
            pinch_mm = None
            if all(pfx + t in tips for t in tip_idx_name):
                pinch_mm = float(np.linalg.norm(
                    tips[pfx + "index_distal"] - tips[pfx + "thumb_distal"])
                    * 1000.0)

            # ---------------- HUD（近景、大字号深色系） ----------------
            hud.draw("hdr",
                     f"[{nut_name}] [S]save  [R]open  [P]pin:"
                     f"{'ON' if pin else 'off'}  [Q]quit",
                     u0, 0.012, _C_TITLE, _HUD_PX_TITLE)
            f_txt = (f"T{finger_vals[0]:.0f}/{finger_vals[1]:.0f}"
                     f" I{finger_vals[2]:.0f} M{finger_vals[3]:.0f}"
                     f" R{finger_vals[4]:.0f} P{finger_vals[5]:.0f}")
            hud.draw("pr", f"preset: {last_preset or '-'}   F%: {f_txt}",
                     u0, 0.048, _C_INFO, _HUD_PX)
            hud.draw("sc", f"job: {scan_status}",
                     u0, 0.08, _C_JOB, _HUD_PX)
            c_color = _C_OK if len(contacts) >= 2 else _C_WARN
            touch_txt = (", ".join(_short(t) for t in touch)
                         if touch else "--")
            hud.draw("c1", f"contacts: {len(contacts)}/5   touch: {touch_txt}",
                     u0, 0.115, c_color, _HUD_PX)
            if pinch_mm is None:
                pinch_txt = "pinch(thumb-index): n/a"
                p_color = _C_COORD
            else:
                target = spec["across_flats"] * 1000.0
                tol = max(2.0, target * 0.05)
                pinch_txt = (f"pinch(thumb-index): {pinch_mm:5.1f} mm "
                             f"(target {target:.0f})")
                ok = abs(pinch_mm - target) <= tol
                p_color = _C_OK if ok else _C_WARN
            hud.draw("c2", pinch_txt, u0, 0.148, p_color, _HUD_PX)
            hud.draw("c3",
                     f"nut: x{nut_pos[0]*1000:+7.1f} y{nut_pos[1]*1000:+7.1f}"
                     f" z{nut_pos[2]*1000:+7.1f} mm",
                     u0, 0.181, _C_COORD, _HUD_PX)
            if job is not None and job["kind"] == "grasp":
                g_txt, g_color = f"grasp: {job['status']}", _C_JOB
            elif grasp_hold > 0:
                g_txt = (f"grasp: {len(links_force)} contacts held "
                         f"{grasp_hold/60:.1f}s -> auto test at "
                         f"{_GRASP_HOLD_FRAMES/60:.1f}s")
                g_color = _C_WARN
            elif grasp_status:
                g_txt = f"grasp: {grasp_status}"
                g_color = _C_OK if grasp_status.startswith("OK") else _C_WARN
            else:
                g_txt = "grasp: no (>=2 contact points -> auto test)"
                g_color = _C_COORD
            hud.draw("gr", g_txt, u0, 0.214, g_color, _HUD_PX)
            touch_set = set(touch)

            # ---------------- 抓取自动判定触发 ----------------
            if grasp_cooldown > 0:
                grasp_cooldown -= 1
            if (job is None and last_wrist is not None
                    and len(tips_force) >= 2 and grasp_cooldown == 0):
                if grasp_hold == 0:
                    print(f"[grasp] {len(tips_force)} 个指尖稳定接触，"
                          f"保持 {_GRASP_HOLD_FRAMES/60:.1f}s 后自动验抓",
                          flush=True)
                grasp_hold += 1
                if grasp_hold >= _GRASP_HOLD_FRAMES:
                    job = _start_grasp(nut_name, last_wrist, pin,
                                      finger_vals)
                    grasp_hold = 0
                    print("[grasp] 自动验抓开始（螺母临时解除固定，"
                          "抬手 5cm 检验）", flush=True)
            else:
                grasp_hold = 0

            for i, (nm, tp) in enumerate(tips.items()):
                mark = "*" if nm in touch_set else " "
                t_color = _C_OK if nm in touch_set else _C_COORD
                hud.draw(f"tip{i}",
                         f"{mark}{_short(nm)[:14]:14s}"
                         f"x{tp[0]*1000:+7.1f} y{tp[1]*1000:+7.1f}"
                         f" z{tp[2]*1000:+7.1f}",
                         u0, 0.25 + 0.034 * i, t_color, _HUD_PX)

            # ---------------- 控制台兜底 ----------------
            now = time.time()
            if now - last_beat > 1.0:
                last_beat = now
                print(f"[status] contacts={len(contacts)} "
                      f"nut_z={nut_pos[2]*1000:5.1f}mm "
                      f"pinch={pinch_mm and round(pinch_mm, 1)}mm "
                      f"pin={'ON' if pin else 'off'} touch={touch or '-'}",
                      flush=True)
            cur = frozenset(touch)
            if cur != prev_touch:
                prev_touch = cur
                print(f"[touch changed] {sorted(cur)}", flush=True)

            # ---------------- 键盘（采集期间 S/R/P 暂停） ----------------
            keys = p.getKeyboardEvents()
            if ord("q") in keys and keys[ord("q")] & p.KEY_WAS_TRIGGERED:
                break
            if job is None:
                if ord("s") in keys and keys[ord("s")] & p.KEY_WAS_TRIGGERED:
                    _save(sliders, hand, nut_name)
                if ord("r") in keys and keys[ord("r")] & p.KEY_WAS_TRIGGERED:
                    scene.hand_open(hand)
                if ord("p") in keys and keys[ord("p")] & p.KEY_WAS_TRIGGERED:
                    pin = not pin
                    if pin:
                        _place_nut(nut, last_nut or [0, 0, 0], spec)
                        p.changeDynamics(nut, -1, mass=0.0)
                    else:
                        p.changeDynamics(nut, -1, mass=spec["mass"])
                    print(f"[pin] {'ON（螺母固定，锁回滑块位置）' if pin else 'off（螺母自由，受物理）'}",
                          flush=True)

            time.sleep(0.016)
    except KeyboardInterrupt:
        pass
    finally:
        p.setRealTimeSimulation(0)
        p.disconnect()
        print("exit.")


def _save(sl, hand, nut_name="M8"):
    out = _out_cfg(nut_name)
    out.parent.mkdir(parents=True, exist_ok=True)
    angles = scene.get_joint_positions(hand)
    lo, up = scene.actuated_limits(hand)
    joints = []
    for i, nm in enumerate(hand["names"]):
        # SDK 换算按官方 L6 固件范围（0=张开，255=完全闭合），
        # 而非 URDF 上限——见 config.O6_SDK_RAD_MAX 注释
        sdk = config.o6_sdk_from_rad(i, angles[i])
        joints.append({"joint": nm, "rad": round(float(angles[i]), 4),
                       "sdk_0_255": sdk})
    data = {
        "nut": nut_name,
        "side": hand["side"],
        "wrist_pose": {"x_m": round(sl["x"].read(), 4),
                       "y_m": round(sl["y"].read(), 4),
                       "z_m": round(sl["z"].read(), 4),
                       "roll_rad": round(sl["roll"].read(), 4),
                       "pitch_rad": round(sl["pitch"].read(), 4),
                       "yaw_rad": round(sl["yaw"].read(), 4)},
        "joints": joints,
        "note": "rad 为仿真关节角；sdk_0_255 为按各关节上限线性换算，"
                "真机映射规则待官方 SDK 确认后修正",
    }
    out.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8")
    print(f"[saved] {out}", flush=True)


if __name__ == "__main__":
    main()
