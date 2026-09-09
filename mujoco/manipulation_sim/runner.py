"""Application orchestration."""

from .config import RunConfig
from env import EnvClient, RealWorldEnv, load_task_model
from policy import PolicyServer
from .vision import VisionPipeline, YoloObjectDetector


def run(config: RunConfig) -> None:
    model, poses = load_task_model(config)
    for name, pose in poses.items():
        print(f"{name} initial pose: x={pose[0]:.3f}, y={pose[1]:.3f}, "
              f"z={pose[2]:.3f}, yaw={pose[3]:.3f} rad", flush=True)
    peak_error = 0.0
    environments = {"mujoco": EnvClient, "real": RealWorldEnv}
    environment = environments[config.environment.type](model, config)
    vision = None
    if config.vision.enabled:
        detector = YoloObjectDetector(
            config.vision.model, config.vision.confidence, config.vision.image_size)
        vision = VisionPipeline(detector, config.camera)
    server = PolicyServer(config.policy, environment.spec, vision)
    environment.request_observations(server.environment_observation_fields)
    with environment:
        result = environment.observe()
        done = False
        server.reset(result)
        while environment.running:
            if environment.paused:
                environment.idle()
                continue
            action = server.act(result)
            if action is None:
                break
            if action.label:
                print(f"policy action: {action.label}", flush=True)
            result = environment.step(action)
            done = result.done
            peak_error = max(peak_error, result.tracking_error)
        final_time = result.observation.time
        elapsed = f"{final_time:.3f}s" if final_time is not None else "not requested"
        print(f"Finished. success={done} elapsed={elapsed} "
              f"peak tracking error={peak_error:.5f} rad")
