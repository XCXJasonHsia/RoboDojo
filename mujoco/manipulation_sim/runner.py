"""Application orchestration."""

from .config import RunConfig
from env import EnvClient, load_task_model
from policy import PolicyServer


def run(config: RunConfig) -> None:
    model, poses = load_task_model(config)
    for name, pose in poses.items():
        print(f"{name} initial pose: x={pose[0]:.3f}, y={pose[1]:.3f}, "
              f"z={pose[2]:.3f}, yaw={pose[3]:.3f} rad", flush=True)
    peak_error = 0.0
    environment = EnvClient(model, config)
    server = PolicyServer(config.policy, environment.spec)
    environment.request_observations(server.observation_fields)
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
        print(f"Finished. success={done} simulated={environment.data.time:.3f}s "
              f"peak tracking error={peak_error:.5f} rad")
