"""Camera model composition and calibrated OpenCV rendering."""

import xml.etree.ElementTree as ET

import cv2
import mujoco
import numpy as np

from .config import CameraConfig


def _rpy_matrix(rpy):
    roll, pitch, yaw = rpy
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _vector_text(vector):
    return " ".join(f"{value:.9g}" for value in vector)


def _quat_text(matrix):
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, np.asarray(matrix).reshape(9))
    return _vector_text(quat)


def add_camera(robot_xml, mesh_path, config: CameraConfig) -> None:
    """Attach the configured housing and calibrated camera to the robot XML."""

    visual = robot_xml.find("visual")
    if visual is None:
        visual = ET.SubElement(robot_xml, "visual")

    global_visual = visual.find("global")
    if global_visual is None:
        global_visual = ET.SubElement(visual, "global")

    global_visual.set("offwidth", str(config.width))
    global_visual.set("offheight", str(config.height))

    robot_xml.find("asset").append(
        ET.Element(
        "mesh", 
        name="task_camera_body_mesh",
        file=str(mesh_path)
        )
        )
    
    base_optical = _rpy_matrix(config.optical_rpy)
    link_optical = _rpy_matrix(config.link_to_optical_rpy)

    base_link = base_optical @ link_optical.T
    position = np.asarray(config.optical_position) - base_link @ config.link_to_optical_position

    base_body = robot_xml.find(".//body[@name='base_base_link']")
    if base_body is None:
        raise ValueError("robot model has no base_base_link body for camera mounting")
    
    body = ET.SubElement(base_body, "body", name="task_camera_link",
                         pos=_vector_text(position), quat=_quat_text(base_link))
    ET.SubElement(body, "geom", name="task_camera_visual", type="mesh",
                  mesh="task_camera_body_mesh", pos=_vector_text(config.mesh_position),
                  rgba="0.15 0.15 0.17 1", contype="0", conaffinity="0", group="1")
    
    ros_to_mujoco = _rpy_matrix([np.pi, 0.0, 0.0])
    fx, fy, cx, cy = config.matrix[0, 0], config.matrix[1, 1], config.matrix[0, 2], config.matrix[1, 2]
    ET.SubElement(body, "camera", name=config.name,
                  pos=_vector_text(config.link_to_optical_position),
                  quat=_quat_text(link_optical @ ros_to_mujoco), mode="fixed",
                  focalpixel=f"{fx:.12g} {fy:.12g}", principalpixel=f"{cx:.12g} {cy:.12g}",
                  sensorsize=_vector_text(config.sensor_size),
                  resolution=f"{config.width} {config.height}")


class CameraView:
    def __init__(self, model, config: CameraConfig):
        self.config = config
        self.period = 1.0 / config.fps
        self.next_frame = 0.0
        self.color_window = f"{config.name} RGB"
        self.depth_window = f"{config.name} Depth"
        self.window_open = False
        self.renderer = mujoco.Renderer(model, height=config.height, width=config.width)
        if config.apply_distortion:
            self.map_x, self.map_y = cv2.initInverseRectificationMap(
                config.matrix, config.distortion, config.rectification, config.matrix,
                (config.width, config.height), cv2.CV_32FC1)
        else:
            self.map_x = self.map_y = None
        self.last_color = None
        self.last_depth = None

    def capture(self, data, *, color=True, depth=False, force=False):
        """Return requested calibrated color/depth images when a frame is due."""
        if not force and data.time < self.next_frame:
            return None
        self.renderer.update_scene(data, camera=self.config.name)
        color_image = None
        depth_image = None
        if color:
            color_image = cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)
            if self.map_x is not None:
                color_image = cv2.remap(
                    color_image, self.map_x, self.map_y, cv2.INTER_LINEAR)
            self.last_color = color_image
        if depth:
            self.renderer.enable_depth_rendering()
            try:
                depth_image = self.renderer.render().copy()
            finally:
                self.renderer.disable_depth_rendering()
            if self.map_x is not None:
                depth_image = cv2.remap(
                    depth_image, self.map_x, self.map_y, cv2.INTER_NEAREST)
            self.last_depth = depth_image
        self.next_frame = data.time + self.period
        return color_image, depth_image

    def update(self, data, paused=False):
        images = self.capture(data, color=True, depth=True, force=paused)
        if images is None:
            return True
        return self.show(*images)

    @staticmethod
    def _visualize_depth(depth_image):
        """Convert metric depth to an 8-bit color map for display only."""
        valid = np.isfinite(depth_image) & (depth_image > 0.0)
        normalized = np.zeros(depth_image.shape, dtype=np.uint8)
        if np.any(valid):
            near, far = np.percentile(depth_image[valid], (2.0, 98.0))
            if far <= near:
                far = near + np.finfo(np.float32).eps
            scaled = (depth_image - near) / (far - near)
            normalized[valid] = np.asarray(
                255.0 * (1.0 - np.clip(scaled[valid], 0.0, 1.0)),
                dtype=np.uint8,
            )
        return cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)

    def show(self, color_image, depth_image):
        """Display RGB and metric-depth frames and process window keys."""
        cv2.imshow(self.color_window, color_image)
        cv2.imshow(self.depth_window, self._visualize_depth(depth_image))
        self.window_open = True
        return (cv2.waitKey(1) & 0xFF) not in (27, ord("q"))

    def close(self):
        self.renderer.close()
        if self.window_open:
            cv2.destroyWindow(self.color_window)
            cv2.destroyWindow(self.depth_window)
