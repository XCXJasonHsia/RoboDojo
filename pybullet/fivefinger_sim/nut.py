# -*- coding: utf-8 -*-
"""螺母资产生成：六棱柱 OBJ + 简易 URDF（纯标准库，零第三方依赖）。

按规格名称（M8 / M27 / M45 ...，见 config.NUT_SPECS）参数化生成，
每种尺寸独立文件：models/nut/{m8,m27,m45}_nut.obj/.urdf。

几何用实心正六棱柱近似（内螺纹孔对"捏外六角"抓取无影响；
后续做"拧螺栓"阶段再挖孔/加内螺纹细节）。
"""
import math
from pathlib import Path

from . import config


def _stem(name: str) -> str:
    """资产文件名主干：m8_nut / m27_nut / m45_nut。"""
    return f"{name.lower()}_nut"


def _spec_marker(spec: dict, name: str) -> str:
    """资产内嵌的规格标记：config 改动后用于检测陈旧资产。"""
    return (f"spec: name={name} across_flats={spec['across_flats']:.6f} "
            f"height={spec['height']:.6f} mass={spec['mass']:.6f}")


def _write_hex_prism_obj(path: Path, across_flats: float, height: float,
                         marker: str) -> None:
    """生成六棱柱 OBJ：平面对边平行，便于手指从 ±x 方向捏持。

    顶点顺序：
      0        : 顶面中心 (0,0,+h/2)
      1        : 底面中心 (0,0,-h/2)
      2..7     : 顶面外六边形（z=+h/2）
      8..13    : 底面外六边形（z=-h/2）
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    apothem = across_flats / 2.0
    radius = apothem / math.cos(math.pi / 6.0)
    h2 = height / 2.0

    # 外六边形顶点：首点位于 30°，保证两组对边分别平行于 x / y 轴
    ring = [
        (radius * math.cos(math.pi / 6.0 + 2 * math.pi * k / 6),
         radius * math.sin(math.pi / 6.0 + 2 * math.pi * k / 6))
        for k in range(6)
    ]

    top = [(x, y, h2) for (x, y) in ring]
    bottom = [(x, y, -h2) for (x, y) in ring]

    verts = [(0.0, 0.0, h2), (0.0, 0.0, -h2)] + top + bottom
    # 索引：顶点列表下标从 1 开始（OBJ 约定）
    tc, bc = 1, 2
    tr = list(range(3, 9))    # 顶面环
    br = list(range(9, 15))   # 底面环

    faces = []
    # 顶面扇形
    for k in range(6):
        faces.append((tc, tr[k], tr[(k + 1) % 6]))
    # 底面扇形（法向朝下，绕序反向）
    for k in range(6):
        faces.append((bc, br[(k + 1) % 6], br[k]))
    # 侧面四边形（拆两个三角）
    for k in range(6):
        a, b = tr[k], tr[(k + 1) % 6]
        c, d = br[(k + 1) % 6], br[k]
        faces.append((a, d, c))
        faces.append((a, c, b))

    lines = [f"# hex nut (hex prism), units: meters", f"# {marker}"]
    for (x, y, z) in verts:
        lines.append(f"v {x:.7f} {y:.7f} {z:.7f}")
    for f in faces:
        lines.append("f %d %d %d" % f)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _nut_urdf_xml(spec: dict, name: str, marker: str) -> str:
    stem = _stem(name)
    m = spec["mass"]
    r = spec["across_flats"] / 2.0 / math.cos(math.pi / 6.0)  # 外接圆半径
    h = spec["height"]
    ixx = m * (r * r / 4.0 + h * h / 12.0)
    izz = m * r * r / 2.0
    return f"""<?xml version="1.0"?>
<!-- {marker} -->
<robot name="{stem}">
  <link name="nut_link">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="{m}"/>
      <inertia ixx="{ixx:.3e}" ixy="0" ixz="0" iyy="{ixx:.3e}" iyz="0" izz="{izz:.3e}"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="{stem}.obj"/></geometry>
      <material name="steel_grey"><color rgba="0.62 0.62 0.65 1"/></material>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="{stem}.obj"/></geometry>
    </collision>
  </link>
</robot>
"""


def ensure_nut_assets(size: str = None) -> tuple:
    """按规格名称幂等生成螺母资产；返回 (obj_path, urdf_path)。

    资产内嵌 spec 标记：若 config 中的规格被修改（如 M45 对边距
    拿到实物后校正），已存在但参数陈旧的资产会自动重新生成，
    避免"文件存在但几何/惯性是旧值"的静默错误。
    """
    name = (size or config.NUT_DEFAULT).upper()
    spec = config.nut_spec(name)
    stem = _stem(name)
    obj_path = config.NUT_DIR / f"{stem}.obj"
    urdf_path = config.NUT_DIR / f"{stem}.urdf"
    marker = _spec_marker(spec, name)
    stale = True
    if urdf_path.exists():
        try:
            stale = marker not in urdf_path.read_text(encoding="utf-8")
        except OSError:
            stale = True
    if stale:
        _write_hex_prism_obj(obj_path, spec["across_flats"], spec["height"],
                             marker)
        urdf_path.write_text(_nut_urdf_xml(spec, name, marker),
                             encoding="utf-8")
    return obj_path, urdf_path


if __name__ == "__main__":
    for n in config.NUT_SPECS:
        o, u = ensure_nut_assets(n)
        print(f"{n:4s} OBJ : {o}")
        print(f"{n:4s} URDF: {u}")
