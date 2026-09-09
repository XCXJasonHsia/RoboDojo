"""Compose the robot and the configured task scene into one MuJoCo model."""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from manipulation_sim.camera import add_camera
from manipulation_sim.config import RunConfig


def _text(values) -> str:
    return " ".join(f"{value:.9g}" for value in values)


def _absolute_asset_paths(root, source_path: Path) -> None:
    for element in root.findall(".//*[@file]"):
        path = Path(element.get("file"))
        if not path.is_absolute():
            element.set("file", str((source_path.parent / path).resolve()))


def _namespace_assets(root, prefix: str) -> None:
    """Avoid duplicate mesh/material names when several object XMLs are merged."""
    references = {"mesh": "mesh", "material": "material", "texture": "texture", "hfield": "hfield"}
    renamed: dict[tuple[str, str], str] = {}
    assets = root.find("asset")
    if assets is None:
        return
    for asset in assets:
        old = asset.get("name")
        if old:
            new = f"{prefix}_{old}"
            renamed[(asset.tag, old)] = new
            asset.set("name", new)
    for element in root.iter():
        for attribute, asset_type in references.items():
            value = element.get(attribute)
            if value and (asset_type, value) in renamed:
                element.set(attribute, renamed[(asset_type, value)])

    worldbody = root.find("worldbody")
    if worldbody is not None:
        for element in worldbody.iter():
            name = element.get("name")
            if name:
                element.set("name", f"{prefix}_{name}")


def _add_box(body, name, pos, size, rgba, *, collision=True) -> None:
    attributes = {
        "name": name, "type": "box", "pos": _text(pos), "size": _text(size),
        "rgba": rgba, "group": "1",
    }
    if not collision:
        attributes.update(contype="0", conaffinity="0")
    ET.SubElement(body, "geom", **attributes)


def _add_workspace(world, config: RunConfig) -> None:
    scene = config.scene
    table_x, table_y, _ = scene.table_position
    paper_x = table_x - 0.25 + scene.paper_size[0] / 2
    paper_y = table_y + scene.paper_center_y
    paper = ET.SubElement(world, "body", name="task_1_paper")
    _add_box(paper, "task_1_paper_visual", (paper_x, paper_y, scene.table_top_z + 0.0002),
             (scene.paper_size[0] / 2, scene.paper_size[1] / 2, 0.0002), "1 1 1 1", collision=False)

    frame_x, frame_y = scene.frame_size
    line = 0.002
    frame_z = scene.table_top_z + 0.00045
    for name, pos, size in (
        ("near", (paper_x - frame_x / 2, paper_y, frame_z), (line / 2, frame_y / 2, 0.0001)),
        ("far", (paper_x + frame_x / 2, paper_y, frame_z), (line / 2, frame_y / 2, 0.0001)),
        ("left", (paper_x, paper_y + frame_y / 2, frame_z), (frame_x / 2, line / 2, 0.0001)),
        ("right", (paper_x, paper_y - frame_y / 2, frame_z), (frame_x / 2, line / 2, 0.0001)),
    ):
        _add_box(paper, f"task_1_frame_{name}", pos, size, "0.01 0.01 0.01 1", collision=False)

    length, width, height = scene.bin_size
    thickness = scene.bin_wall_thickness
    bin_x = table_x - 0.25 + length / 2
    bin_y = table_y + scene.bin_center_y
    floor_z = scene.table_top_z + thickness / 2
    wall_z = scene.table_top_z + height / 2
    sorting_bin = ET.SubElement(world, "body", name="task_1_sorting_bin")
    blue = "0.02 0.22 0.85 1"
    _add_box(sorting_bin, "sorting_bin_floor", (bin_x, bin_y, floor_z),
             (length / 2, width / 2, thickness / 2), blue)
    _add_box(sorting_bin, "sorting_bin_near_wall", (bin_x - length / 2, bin_y, wall_z),
             (thickness / 2, width / 2, height / 2), blue)
    _add_box(sorting_bin, "sorting_bin_far_wall", (bin_x + length / 2, bin_y, wall_z),
             (thickness / 2, width / 2, height / 2), blue)
    _add_box(sorting_bin, "sorting_bin_left_wall", (bin_x, bin_y + width / 2, wall_z),
             (length / 2, thickness / 2, height / 2), blue)
    _add_box(sorting_bin, "sorting_bin_right_wall", (bin_x, bin_y - width / 2, wall_z),
             (length / 2, thickness / 2, height / 2), blue)
    for index, x in enumerate((bin_x - length / 6, bin_x + length / 6), start=1):
        _add_box(sorting_bin, f"sorting_bin_divider_{index}", (x, bin_y, wall_z),
                 (thickness / 2, width / 2, height / 2), blue)


def _sample_nut_positions(config: RunConfig, rng: np.random.Generator):
    scene = config.scene
    table_x, table_y, _ = scene.table_position
    paper_x = table_x - 0.25 + scene.paper_size[0] / 2
    paper_y = table_y + scene.paper_center_y
    positions: list[tuple[float, float]] = []
    for nut in scene.nuts:
        margin = nut.radius + 0.003
        x_range = (paper_x - scene.frame_size[0] / 2 + margin,
                   paper_x + scene.frame_size[0] / 2 - margin)
        y_range = (paper_y - scene.frame_size[1] / 2 + margin,
                   paper_y + scene.frame_size[1] / 2 - margin)
        for _ in range(10_000):
            candidate = (rng.uniform(*x_range), rng.uniform(*y_range))
            if all(np.hypot(candidate[0] - old[0], candidate[1] - old[1]) >=
                   nut.radius + scene.nuts[index].radius + 0.003
                   for index, old in enumerate(positions)):
                positions.append(candidate)
                break
        else:
            raise ValueError("task_1 black frame is too small for non-overlapping nut placement")
    return positions


def load_task_model(config: RunConfig):
    scene = config.scene
    robot = ET.parse(config.robot).getroot()
    _absolute_asset_paths(robot, config.robot)
    add_camera(robot, config.camera_mesh, config.camera)
    assets, world = robot.find("asset"), robot.find("worldbody")
    if scene.type == "robot_ground":
        ground = scene.ground
        ET.SubElement(
            world, "geom", name="ground", type="plane",
            pos=_text(ground.position), size=_text(ground.size),
            rgba=_text(ground.rgba), contype="1", conaffinity="1",
        )
        model = mujoco.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))
        return model, {}

    table = ET.parse(scene.table_model).getroot()
    _absolute_asset_paths(table, scene.table_model)
    table_assets = table.find("asset")
    if table_assets is not None:
        assets.extend(list(table_assets))
    for element in list(table.find("worldbody")):
        if element.tag == "body" and element.get("name") == "table":
            element.set("pos", _text(scene.table_position))
        world.append(element)
    _add_workspace(world, config)

    rng = np.random.default_rng(scene.seed)
    xy_positions = _sample_nut_positions(config, rng)
    initial_poses = {}
    for nut_config, (x, y) in zip(scene.nuts, xy_positions):
        nut = ET.parse(nut_config.model).getroot()
        _absolute_asset_paths(nut, nut_config.model)
        _namespace_assets(nut, nut_config.name)
        nut_assets = nut.find("asset")
        if nut_assets is not None:
            assets.extend(list(nut_assets))
        height = nut.find("./custom/numeric[@name='nut_half_height']")
        half_height = float(height.get("data")) if height is not None else config.default_nut_half_height
        body = list(nut.find("worldbody"))[0]
        body.set("name", nut_config.name)
        yaw = rng.uniform(-np.pi, np.pi)
        z = scene.table_top_z + half_height + scene.object_clearance
        body.set("pos", _text((x, y, z)))
        body.set("quat", _text((np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))))
        body.insert(0, ET.Element("freejoint", name=f"{nut_config.name}_free"))
        world.append(body)
        initial_poses[nut_config.name] = (x, y, z, yaw)
    model = mujoco.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))
    return model, initial_poses
