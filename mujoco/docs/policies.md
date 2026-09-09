# Policy 扩展指南

仿真运行采用逐步请求/响应闭环，环境和决策不再互相包含：

```text
相机帧 + 机器人状态
        │ Observation / StepResult
        ▼
   PolicyServer ── Action ──▶ EnvClient ── MuJoCo mj_step（恰好一次）
        ▲                              │
        └────────── StepResult ────────┘
```

`EnvClient` 只管理 MuJoCo、viewer、相机采集和单步执行。每个 policy 用
`observation_fields` 声明需要的数据；环境只采集并填充这些字段，其余字段为
`None`。目前支持 `time`、`qpos`、`camera.color` 和 `camera.depth`。彩色图为
BGR `uint8`，深度图为以米为单位的浮点数组。相机帧率低于仿真频率时，
相邻 observation 会复用最新一帧。

例如 FiveFinger 视觉 policy 只请求 RGB-D：

```python
class FiveFingerVisionPolicy:
    observation_fields = frozenset({"camera.color", "camera.depth"})
```

此时 `Observation.time` 和 `Observation.qpos` 都为 `None`，环境也不会为该
policy 复制关节状态。环境的 `step()` 仍通过 `StepResult.done` 独立返回任务是否成功。

## 配置

```yaml
policy:
  name: smooth_joint_flow
  arguments:
    flow: flows/demo.yaml
```

`arguments` 完全属于具体策略。内置 `smooth_joint_flow` 是原有的多点关节轨迹策略，
使用五次 smoothstep 插值；它不是环境的一部分。

## 添加策略

在 `policy/policy_server.py` 中实现 `Policy` 协议。共享的消息类型定义在
`manipulation_sim/protocol.py`：

```python
class VideoPolicy:
    observation_fields = frozenset({"camera.color", "camera.depth"})

    def __init__(self, spec: RobotSpec, arguments: dict):
        self.spec = spec
        # 读取并校验 arguments，例如模型地址、阈值等。

    def reset(self, observation: Observation) -> None:
        pass

    def act(self, observation: Observation) -> Action | None:
        color = observation.camera_color
        depth_m = observation.camera_depth
        # 根据 RGB-D 产生一个 actuator control 向量。
        control = self.spec.initial_control.copy()
        return Action(control, label="video_policy")
        # 任务完成时返回 None。
```

然后在模块初始化处注册工厂，并在 YAML 中使用相同名称：

```python
register_policy("video_policy", VideoPolicy)
```

动作向量必须与 MuJoCo actuator 数量一致且全部为有限值。环境会将值裁剪到
`RobotSpec.control_lower/control_upper`，运行一次 `mj_step`，再返回 `StepResult`。
策略不应直接读写 `MjData`，这样未来可把 `PolicyServer` 移到独立进程或远程服务，
而不改变策略协议或环境执行逻辑。
