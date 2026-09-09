# Policy 扩展指南

仿真运行采用逐步请求/响应闭环，环境和决策不再互相包含：

```text
相机帧 + 机器人状态
        │ Observation / StepResult
        ▼
   PolicyServer ── Action ──▶ Environment（MuJoCo 或真实 ROS 机器人）
        ▲                              │
        └────────── StepResult ────────┘
```

`EnvClient` 只管理 MuJoCo、viewer、相机采集和动作执行；`RealWorldEnv` 实现
完全相同的协议，并通过 ROS adapter 执行动作。每个 policy 用
`observation_fields` 声明需要的数据；环境只采集并填充这些字段，其余字段为
`None`。目前支持 `time`、`qpos`、`camera.color`、`camera.depth` 和策略侧派生的
`objects`。彩色图为
BGR `uint8`，深度图为以米为单位的浮点数组。相机帧率低于仿真频率时，
相邻 observation 会复用最新一帧。

例如 FiveFinger 视觉 policy 只请求 RGB-D：

```python
class FiveFingerVisionPolicy:
    observation_fields = frozenset({"time", "qpos", "objects"})
```

请求 `objects` 时，`PolicyServer` 会自动向环境索取 RGB-D，再调用
`VisionPipeline`。每个 `DetectedObject.position_baselink` 都是使用配置中的内参、
深度和 `camera.mounting.optical_*` 外参计算出的 base_link 米制三维坐标。同一套
calibration 同时用于 MuJoCo 和真机。

## 配置

```yaml
policy:
  name: smooth_joint_flow
  arguments:
    flow: flows/demo.yaml
```

`arguments` 完全属于具体策略。内置 `smooth_joint_flow` 输出具名目标姿态和动作
时长；五次 smoothstep 插值属于 MuJoCo 环境，真机环境则把目标一次转换为 ROS
命令，避免以仿真频率调用 ROS 服务。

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
        return Action(control, label="video_policy", duration=1.0, hold=0.2)
        # 任务完成时返回 None。
```

然后在模块初始化处注册工厂，并在 YAML 中使用相同名称：

```python
register_policy("video_policy", VideoPolicy)
```

动作向量必须与 `RobotSpec` actuator 数量一致且全部为有限值。环境会校验
`RobotSpec.control_lower/control_upper`，完成整段动作，再返回 `StepResult`。
策略不应直接读写 `MjData`，这样未来可把 `PolicyServer` 移到独立进程或远程服务，
而不改变策略协议或环境执行逻辑。

策略服务器也暴露 `detect_objects(observation)`，便于不改变当前动作策略时直接
调用视觉部分并取得所有可定位物体。

内置 `vision_joint_flow` 是当前接入阶段的组合策略：动作仍来自
`flows/first_test_left.yaml`，但每次决策前都会完成视觉识别，并把最新的
`DetectedObject` 保存在 policy 的 `objects` 中。启用时同时配置
`vision.enabled: true`、模型路径，并把 `policy.name` 改为
`vision_joint_flow`。
