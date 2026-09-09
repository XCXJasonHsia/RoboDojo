from pathlib import Path
import sys
import unittest

import numpy as np

MUJOCO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MUJOCO_ROOT))

from env.real_env import RealWorldEnv
from env.scene import load_task_model
from manipulation_sim.config import PolicyConfig, load_run_config
from manipulation_sim.protocol import Observation
from manipulation_sim.vision import VisionPipeline
from policy import PolicyServer


class _Detector:
    def detect(self, _image):
        return [{"class_name": "nut", "confidence": 0.9, "box": (638, 368, 642, 372)}]


class _Adapter:
    def __init__(self):
        self.commands = []

    def start(self):
        pass

    def send(self, names, control, duration, active_joints=()):
        self.commands.append((names, control.copy(), duration, active_joints))

    def close(self):
        pass


class SystemInterfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_run_config(MUJOCO_ROOT / "configs/real.yaml")

    def test_policy_action_runs_through_real_environment_adapter(self):
        model, _ = load_task_model(self.config)
        adapter = _Adapter()
        environment = RealWorldEnv(model, self.config, adapter=adapter)
        server = PolicyServer(self.config.policy, environment.spec)
        environment.request_observations(server.environment_observation_fields)
        with environment:
            observation = environment.observe()
            server.reset(observation)
            action = server.act(observation)
            result = environment.step(action)
        self.assertEqual(action.label, "pose_001")
        self.assertEqual(len(adapter.commands), 1)
        sent_active = adapter.commands[0][3]
        self.assertTrue(all(name.startswith(("arm_left_", "hand_left_"))
                            for name in sent_active))
        self.assertAlmostEqual(result.observation.time, action.duration)

    def test_rgbd_detection_is_transformed_to_baselink(self):
        pipeline = VisionPipeline(_Detector(), self.config.camera)
        observation = Observation(
            camera_color=np.zeros((720, 1280, 3), dtype=np.uint8),
            camera_depth=np.ones((720, 1280), dtype=np.float32),
        )
        objects = pipeline.process(observation).objects
        self.assertEqual(len(objects), 1)
        self.assertEqual(objects[0].class_name, "nut")
        self.assertEqual(objects[0].position_baselink.shape, (3,))
        self.assertTrue(np.all(np.isfinite(objects[0].position_baselink)))

    def test_vision_is_processed_on_policy_side(self):
        model, _ = load_task_model(self.config)
        adapter = _Adapter()
        environment = RealWorldEnv(model, self.config, adapter=adapter)
        flow_arguments = self.config.policy.arguments
        pipeline = VisionPipeline(_Detector(), self.config.camera)
        server = PolicyServer(
            PolicyConfig("vision_joint_flow", flow_arguments),
            environment.spec,
            pipeline,
        )
        self.assertEqual(
            server.environment_observation_fields,
            frozenset({"time", "qpos", "camera.color", "camera.depth"}),
        )
        observation = Observation(
            time=0.0,
            qpos=environment.spec.initial_control.copy(),
            camera_color=np.zeros((720, 1280, 3), dtype=np.uint8),
            camera_depth=np.ones((720, 1280), dtype=np.float32),
        )
        server.reset(observation)
        self.assertEqual(server.policy.objects[0].class_name, "nut")
        self.assertEqual(server.act(observation).label, "pose_001")


if __name__ == "__main__":
    unittest.main()
