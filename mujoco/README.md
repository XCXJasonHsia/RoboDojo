# MuJoCo Manipulation Simulation

机器人操作任务仿真工程。运行时参数、运动流程和关节姿态均由 YAML 文档管理，Python 代码中不保存任务参数。

## 运行

```bash
python main.py configs/default.yaml
```

仅加载机器人和地面的空场景：

```bash
python main.py configs/robot_ground.yaml
```

同一执行入口也支持真实机器人环境：

```bash
python main.py configs/real.yaml
```

`configs/real.yaml` 默认 `dry_run: true`，会打印 ROS 命令而不操作机器人。确认
标定、关节范围和现场安全后才可改为 `false`。真机 adapter 使用
`<side>_arm/move_joint` 服务和 `left_hand/set_l6_joint` 话题；策略仍运行
`flows/first_test_left.yaml`，无需维护另一份动作算法。

`main.py` 只接受一个位置参数：运行配置文件地址。所有配置中引用的相对路径均相对于项目根目录，而不是当前终端目录。

## 转换 LBot 流程

转换需要流程 JSON、机器人标定和左手手势三份输入：

```bash
.venv/bin/python tools/convert_lbot_flows.py
```

默认读取 `flows_from_lbot/*.json`、`flows_from_lbot/robot_calibration.yaml`
和 `flows_from_lbot/left_hand_gestures.yaml`，输出到 `flows/` 及
`flows/positions/`。也可以通过 `--calibration`、`--gestures` 和
`--output-dir` 指定其他文档或目录。

机械臂目标角按 `zero + direction * offset` 计算，`direction` 未填写时为
`+1`；动作时长取所有关节变化量中的最大值除以节点 `velocity`。O6 真机消息
顺序为“拇指弯曲、拇指横摆、食指、中指、无名指、小指”，转换器通过具名关节
映射到 MuJoCo，不依赖 MuJoCo actuator 的数组顺序。手势动作默认耗时 2 秒。
任何输入值或转换结果越过配置限位都会报错。

### 生成真机 ROS 2 C++ 节点

不需要在 WSL 中执行 `rostopic`。下面的命令会按 JSON 连线顺序生成一个使用
`lbot_demo` 相同 ROS 2 接口的 C++ 节点：

```bash
.venv/bin/python tools/generate_lbot_ros2_cpp.py \
  flows_from_lbot/first_test_left.json
```

默认输出为 `ros2_generated/first_test_left.cpp`。机械臂的 `position` 是控制器零位
偏移，原值直接发送给 `left_arm/move_joint` 或 `right_arm/move_joint`，不应用
MuJoCo 标定；L6 手势从 JSON 的 `dependencies.gestures` 读取并以 `0..255` 原值
发布到 `<side>_hand/set_l6_joint`。

将生成的 `.cpp` 放进 ROS 工作区的 `lbot_demo/src/`，并在其 `CMakeLists.txt` 增加：

```cmake
add_executable(first_test_left src/first_test_left.cpp)
ament_target_dependencies(first_test_left rclcpp std_msgs lbot_arm_interfaces)
```

同时把 `first_test_left` 加到已有的 `install(TARGETS ...)` 中，然后在 ROS 2 环境
执行 `colcon build --packages-select lbot_demo`，启动驱动后运行
`ros2 run lbot_demo first_test_left`。首次真机执行前应降低速度并逐点确认安全范围。

## 目录

```text
configs/                    运行配置（策略、场景配置引用、模型、仿真、显示、相机）
env/                        MuJoCo/真实 ROS 环境与 MuJoCo 场景构建
policy/                     策略实现与 PolicyServer
configs/scene_configs/      独立的任务布局和成功规则
flows/                      运动流程（姿态顺序、移动和停留时间）
flows/positions/            命名关节姿态（弧度）
manipulation_sim/           公共配置、协议、相机和运行编排
model/                      MuJoCo 模型、网格和纹理资源
tools/                      离线资源生成工具
main.py                     唯一运行入口
```

复制 `configs/default.yaml` 可创建不同实验。`policy.name` 选择策略，
`policy.arguments` 是该策略自己的参数。默认的 `smooth_joint_flow` 策略通过
`flow` 参数选择运动流程；FLOW 再通过 `positions` 字段选择姿态文档。

## 配置约定

- `scene_config` 指向独立任务文档；默认使用 `configs/scene_configs/task_1.yaml`。
- 任务文档的 `seed: null` 表示每次随机生成物体位置；整数表示可复现实验。
- 每次环境执行 `step()` 返回的 `StepResult` 都含有 `done`；任务成功后该值保持为 `true`。
- `display.headless: true` 关闭 MuJoCo viewer。
- `camera.enabled: true` 独立实时显示 RGB 和深度窗口；该显示与策略请求的观测字段无关。
- `camera.enabled: false` 关闭相机采集和独立相机窗口。
- `simulation.time_scale` 同时缩放 FLOW 中的移动和停留时长。
- `policy.name` 是已注册的策略名；当前内置 `smooth_joint_flow`。
- `environment.type` 为 `mujoco` 或 `real`；两者接受相同的 `Action`，返回相同的 `StepResult`。
- `vision.enabled` 打开策略侧 YOLO RGB-D 识别；结果为相对 `base_link` 的米制三维坐标。
- 姿态是绝对关节位置；未写出的关节使用模型的 `qpos0`。
- 空格键暂停/继续，Esc 或 Q 关闭相机窗口。

更换策略和开发新策略参见 [`docs/policies.md`](docs/policies.md)。
