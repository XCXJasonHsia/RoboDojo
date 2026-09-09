#!/usr/bin/env python3
"""Generate ISO 4032 hex-nut OBJ meshes and MuJoCo object definitions."""

from math import cos, pi, sin, sqrt
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OBJECT_DIR = ROOT / "model/sources/robosuite/objects"
MESH_DIR = OBJECT_DIR / "meshes"

# Nominal ISO 4032 dimensions in millimetres: thread diameter, width across
# flats (s), nut height (m), and coarse thread pitch.
SIZES = {
    "m27": (27.0, 41.0, 23.8, 3.0),
    "m33": (33.0, 50.0, 28.7, 3.5),
    "m45": (45.0, 70.0, 36.0, 4.5),
}

MATERIALS = {
    "silver": ("0.72 0.74 0.76 1", "0.75"),
    "black": ("0.055 0.06 0.065 1", "0.35"),
}


def hex_radius(angle, across_flats):
    """Distance from centre to a regular hex boundary along *angle*."""
    local = (angle + pi / 6) % (pi / 3) - pi / 6
    return across_flats / 2 / cos(local)


def write_obj(path, thread_diameter, across_flats, height, segments=96):
    # A small edge chamfer gives the characteristic manufactured-nut profile.
    chamfer = min(0.08 * height, 0.04 * across_flats)
    bore = thread_diameter / 2
    rings = (
        (-height / 2, 0.94, bore + chamfer),
        (-height / 2 + chamfer, 1.0, bore),
        (height / 2 - chamfer, 1.0, bore),
        (height / 2, 0.94, bore + chamfer),
    )
    vertices = []
    for z, outer_scale, inner_radius in rings:
        for i in range(segments):
            angle = 2 * pi * i / segments
            radius = hex_radius(angle, across_flats) * outer_scale
            vertices.append((radius * cos(angle), radius * sin(angle), z))
        for i in range(segments):
            angle = 2 * pi * i / segments
            vertices.append((inner_radius * cos(angle), inner_radius * sin(angle), z))

    def index(ring, inner, segment):
        return ring * 2 * segments + (segments if inner else 0) + segment + 1

    faces = []
    for ring in range(len(rings) - 1):
        for i in range(segments):
            j = (i + 1) % segments
            faces.append((index(ring, False, i), index(ring, False, j),
                          index(ring + 1, False, j), index(ring + 1, False, i)))
            faces.append((index(ring, True, j), index(ring, True, i),
                          index(ring + 1, True, i), index(ring + 1, True, j)))
    for ring, reverse in ((0, True), (len(rings) - 1, False)):
        for i in range(segments):
            j = (i + 1) % segments
            face = (index(ring, False, i), index(ring, True, i),
                    index(ring, True, j), index(ring, False, j))
            faces.append(tuple(reversed(face)) if reverse else face)

    lines = ["# ISO 4032 hex nut; units are millimetres"]
    lines.extend(f"v {x:.7f} {y:.7f} {z:.7f}" for x, y, z in vertices)
    lines.extend("f " + " ".join(map(str, face)) for face in faces)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def xml_text(size_name, thread_diameter, across_flats, height, pitch,
             color_name, rgba, reflectance):
    half_height_m = height / 2000
    outer_apothem_m = across_flats / 2000
    inner_radius_m = thread_diameter / 2000
    radial_half = (outer_apothem_m - inner_radius_m) / 2
    radial_centre = inner_radius_m + radial_half
    tangent_half = across_flats / (2000 * sqrt(3))
    collision_geoms = []
    for i in range(6):
        angle_deg = i * 60
        angle = i * pi / 3
        x, y = radial_centre * cos(angle), radial_centre * sin(angle)
        collision_geoms.append(
            f'        <geom name="collision_{i}" type="box" '
            f'pos="{x:.8g} {y:.8g} 0" euler="0 0 {angle_deg}" '
            f'size="{radial_half:.8g} {tangent_half:.8g} {half_height_m:.8g}" '
            'density="7850" friction="0.8 0.2 0.1" condim="4" '
            'rgba="0 0 0 0" group="3"/>'
        )
    collision_block = "\n".join(collision_geoms)
    model_name = f"hex-nut-{size_name}-{color_name}"
    return f'''<mujoco model="{model_name}">
  <!-- ISO 4032 {size_name.upper()}: d={thread_diameter:g} mm, P={pitch:g} mm,
       s={across_flats:g} mm, m={height:g} mm. The bore is intentionally smooth;
       modelling individual threads is unnecessary for rigid-body manipulation. -->
  <compiler angle="degree"/>
  <asset>
    <mesh name="{size_name}_mesh" file="meshes/hex-nut-{size_name}.obj" scale="0.001 0.001 0.001"/>
    <material name="metal_{color_name}" rgba="{rgba}" specular="0.9"
              shininess="0.85" reflectance="{reflectance}"/>
  </asset>
  <custom>
    <numeric name="nut_half_height" data="{half_height_m:.8g}"/>
  </custom>
  <worldbody>
    <body>
      <body name="object">
        <geom name="visual" type="mesh" mesh="{size_name}_mesh"
              material="metal_{color_name}" contype="0" conaffinity="0" group="1"/>
{collision_block}
      </body>
    </body>
  </worldbody>
</mujoco>
'''


def main():
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    for size_name, dimensions in SIZES.items():
        thread_diameter, across_flats, height, pitch = dimensions
        write_obj(MESH_DIR / f"hex-nut-{size_name}.obj", thread_diameter,
                  across_flats, height)
        for color_name, (rgba, reflectance) in MATERIALS.items():
            path = OBJECT_DIR / f"hex-nut-{size_name}-{color_name}.xml"
            path.write_text(xml_text(size_name, *dimensions, color_name, rgba,
                                     reflectance), encoding="utf-8")


if __name__ == "__main__":
    main()
