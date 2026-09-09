# -*- coding: utf-8 -*-
"""全局配置：路径、关节表、物体尺寸。

注意：O6 左手 URDF 关节前缀为 lh_，右手为 rh_（官方文件如此命名），
因此所有关节名都按 side 动态生成，禁止写死。
"""
from pathlib import Path

# ---------------- 路径 ----------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
NUT_DIR = MODELS_DIR / "nut"
O6_URDF_DIR = MODELS_DIR / "linkerhand-urdf" / "O6"

# ---------------- 手的型号 ----------------
HAND_SIDE_DEFAULT = "right"  # 待队长确认后修改（left/right）


def _prefix(side: str) -> str:
    side = (side or HAND_SIDE_DEFAULT).lower()
    return "rh_" if side == "right" else "lh_"


# O6 主动关节（顺序即动作向量顺序）
_O6_ACTUATED_SUFFIX = [
    "thumb_cmc_yaw",     # 拇指侧摆
    "thumb_cmc_pitch",   # 拇指弯曲
    "index_mcp_pitch",   # 食指
    "middle_mcp_pitch",  # 中指
    "ring_mcp_pitch",    # 无名指
    "pinky_mcp_pitch",   # 小指
]

# URDF <mimic> 随动：dip 后缀 -> (父主动后缀, multiplier, offset)
_O6_MIMIC_SUFFIX = {
    "thumb_ip":     ("thumb_cmc_pitch", 2.29, 0.0),
    "index_dip":    ("index_mcp_pitch", 0.89, 0.0),
    "middle_dip":   ("middle_mcp_pitch", 0.89, 0.0),
    "ring_dip":     ("ring_mcp_pitch", 0.89, 0.0),
    "pinky_dip":    ("pinky_mcp_pitch", 0.89, 0.0),
}

# 指尖 link 后缀（接触判定用），拇指放最后
_O6_TIP_SUFFIX = [
    "index_distal",
    "middle_distal",
    "ring_distal",
    "pinky_distal",
    "thumb_distal",
]


def o6_actuated_names(side: str = None):
    pfx = _prefix(side)
    return [pfx + s for s in _O6_ACTUATED_SUFFIX]


def o6_mimic_map(side: str = None):
    """返回 {dip名: (父主动名, multiplier, offset)}，按 side 加前缀。"""
    pfx = _prefix(side)
    return {pfx + dip: (pfx + parent, m, o)
            for dip, (parent, m, o) in _O6_MIMIC_SUFFIX.items()}


def o6_fingertip_names(side: str = None):
    pfx = _prefix(side)
    return [pfx + s for s in _O6_TIP_SUFFIX]


# 默认 side 的便捷常量（注意：默认 right => rh_ 前缀）
O6_ACTUATED_JOINTS = o6_actuated_names(HAND_SIDE_DEFAULT)
O6_MIMIC = o6_mimic_map(HAND_SIDE_DEFAULT)
O6_FINGERTIP_LINKS = o6_fingertip_names(HAND_SIDE_DEFAULT)

# ---------------- 螺母规格（六角螺母，参数化多尺寸） ----------------
# 真机任务：三颗螺母，最小 M27、最大 M45、中间尺寸待队友确认（暂未收录）。
# M27/M45：厚度≈0.8×公称直径；对边距按常用表（M45 可能 70~75mm，先取 70，
# 拿到实物/照片后校正）；质量按实心六棱柱近似并扣螺纹孔约 20%（仅参考）。
NUT_SPECS = {
    "M8":  {"across_flats": 0.013, "height": 0.0065, "mass": 0.008,
            "note": "ref1 参考尺寸（GB/T 6170 精确）"},
    "M27": {"across_flats": 0.041, "height": 0.0215, "mass": 0.20,
            "note": "真机最小螺母：对边 41mm（准确），厚度/质量近似"},
    "M45": {"across_flats": 0.070, "height": 0.036,  "mass": 1.00,
            "note": "真机最大螺母：对边 70mm 为近似（可能 70~75），待实物确认"},
}
NUT_DEFAULT = "M8"  # 兼容旧脚本/搜参工具；真机场景请显式 size="M27"/"M45"


def nut_spec(name: str = None) -> dict:
    """按名称取螺母规格；None -> 默认规格。"""
    name = (name or NUT_DEFAULT).upper()
    if name not in NUT_SPECS:
        raise KeyError(f"未知螺母规格 {name}，可选 {list(NUT_SPECS)}")
    return NUT_SPECS[name]


# 兼容别名：旧代码引用 config.NUT_SPEC（等价 M8）
NUT_SPEC = NUT_SPECS["M8"]


def o6_urdf_path(side: str = None) -> Path:
    side = (side or HAND_SIDE_DEFAULT).lower()
    return O6_URDF_DIR / side / f"linkerhand_o6_{side}.urdf"


# ---------------- O6 手 SDK(0-255) ↔ 弧度换算（官方依据） ----------------
# 来源：linkerhand-sim 官方仓库 mapping.py 的 L6 段（l6_r_max）+ 灵巧手说明.txt
# （UInt8MultiArray 0=张开、255=闭合，顺序 [thumb_yaw, thumb_pitch,
#   index, middle, ring, pinky]）。注意：这是固件"完全闭合"的弧度值，
# 大于 workstation URDF 的部分关节上限（如 thumb_pitch 1.54 > 0.58）——
# 仿真受 URDF 限位约束，真机换算按此表。
O6_SDK_RAD_MAX = {
    "thumb_yaw": 1.52, "thumb_pitch": 1.54,
    "index": 1.57, "middle": 1.57, "ring": 1.57, "pinky": 1.57,
}
O6_SDK_RAD_MAX_SEQ = [1.52, 1.54, 1.57, 1.57, 1.57, 1.57]  # 动作向量顺序


def o6_sdk_from_rad(idx: int, rad: float) -> int:
    """弧度 → SDK 0-255（按官方 L6 范围线性换算，0=张开）。"""
    seq = O6_SDK_RAD_MAX_SEQ
    i = max(0, min(len(seq) - 1, idx))
    return int(round(max(0.0, min(1.0, rad / seq[i])) * 255))
