# Gemini 2 + YOLOv11 实验台

这个网页包含第二版功能：

- Orbbec Gemini 2 RGB + Depth 实时预览；
- YOLOv11 实时检测、类别、置信度、中心坐标、深度距离、FPS、延迟；
- `.pt` 模型登记、加载和管理；
- Fine-tune 训练任务、实时日志、进度、训练结束指标和 `best.pt` 自动登记；
- 实验效果记录和历史查看。

## 安装

建议使用 Python 3.10 或 3.11 的独立虚拟环境。Ultralytics 依赖的 PyTorch 在较新的 Python 版本上可能没有可用预编译包。

> **必须先选择下面一种环境，不能跳过 PyTorch 安装，也不要同时执行两组命令。**
> 没有 NVIDIA 显卡、不准备使用 GPU，或只想避免下载 CUDA 组件时，选择“无 CUDA 环境”；只有 NVIDIA 驱动正常且确实需要 GPU 加速时，才选择“有 CUDA 环境”。

### 无 CUDA 环境（纯 CPU，推荐用于功能验证）

这种方式不会安装 CUDA Toolkit，也不会下载 PyTorch 的 NVIDIA CUDA 运行库。YOLO 推理可以运行，但速度低于 GPU；CPU 训练通常会很慢。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Linux/WSL 使用：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

验证结果中 `CUDA build` 应为 `None`，`CUDA available` 应为 `False`：

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA build:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available())"
```

在网页启动 Fine-tune 时，必须把 **Device** 从默认的 `0` 改成 `cpu`。实时 YOLO 推理会在没有 CUDA 时自动回退到 CPU。

### 有 CUDA 环境（NVIDIA GPU）

先运行 `nvidia-smi`，确认操作系统能识别 NVIDIA 显卡且驱动正常。下面安装 PyTorch 官方 CUDA 13.0 wheel；它会携带运行所需的 CUDA 库，一般不需要另外安装完整的 CUDA Toolkit。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

Linux/WSL 使用：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

验证结果中 `CUDA available` 必须为 `True`：

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA build:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '不可用')"
```

如果显卡或驱动不支持 CUDA 13.0，不要盲目安装这一构建；请通过 [PyTorch 官方安装选择器](https://pytorch.org/get-started/locally/) 选择与驱动匹配的 CUDA wheel，并保持先安装 `torch`/`torchvision`、再安装 `requirements.txt` 的顺序。训练页面的 **Device** 使用 `0` 表示第一块 GPU。

> **关于 `uv sync`：** 当前 `uv.lock` 在 Linux x86-64 上包含 CUDA 依赖。要求纯 CPU 环境时，请使用上面的 CPU 安装命令，不要直接执行现有锁文件的 `uv sync`，否则可能下载 NVIDIA/CUDA 软件包。

Windows 侧网页会优先尝试 `pyorbbecsdk`；如果没有该 SDK，会通过 Gemini 2 的 VID/PID（`2BC5:0670`）枚举并锁定 `Orbbec Gemini 2 RGB Camera`，不会再默认使用电脑内置摄像头。这个 UVC 备用路线提供 RGB，深度距离仍需要 `pyorbbecsdk` 或 ROS2 话题适配。

## 启动

自动锁定 Gemini 2，失败后才回退普通 OpenCV 摄像头：

```powershell
python .\gemini2_yolo_lab.py --source auto --port 8080
```

强制锁定 Gemini 2 RGB：

```powershell
python .\gemini2_yolo_lab.py --source gemini --port 8080
```

只强制使用 Gemini 2：

```powershell
python .\gemini2_yolo_lab.py --source orbbec --port 8080
```

浏览器打开：<http://127.0.0.1:8080>

## 已配置的 WSL + ROS2 Gemini 2 路线

当前这台机器已经复用 WSL Ubuntu 24.04 中已有的 ROS2 Jazzy 和 LBot 工作空间，并新增了独立的 Orbbec ROS2 工作空间。网页也增加了 WSL ROS2 RGB-D bridge，可以让 Windows 网页同时拿到 RGB 和深度：

- LBot：默认使用 `$HOME/lbot_ws`；
- Orbbec ROS2：默认使用 `$HOME/orbbec_ws`，分支 `v2-main`；
- Gemini 2：USB 3.0，设备序列号和 BUSID 以当前电脑实际枚举结果为准；
- WSL bridge：`gemini2_ros2_bridge.py`，默认 HTTP 端口 `8765`；
- 由于 USB 相机转给 WSL，网页的 RGB-D 主路线是 WSL ROS2 bridge。

每次打开 WSL 终端先加载环境：

```bash
source "$HOME/setup_fivefinger_wsl.sh"
gemini2_list
```

启动相机（使用已验证的 RGB、深度、IR 显式格式）：

```bash
gemini2_launch
```

相机启动后，在另一个 WSL 终端启动 RGB-D bridge：

```bash
source "$HOME/setup_fivefinger_wsl.sh"
gemini2_bridge
```

再在 Windows PowerShell 启动网页，强制使用 RGB-D bridge：

```powershell
cd '<项目实际路径>\FiveFinger'
& '.\.venv\Scripts\python.exe' .\gemini2_yolo_lab.py --source ros2 --ros2-bridge-url http://127.0.0.1:8765 --imgsz 640 --grid-rows 1 --grid-cols 3 --port 8080
```

网页实时页面现在有三个实时画面：原始 RGB YOLO 检测、Gemini 2 深度测量伪彩、以及 YOLO 后结合深度的三格视图。第三个视图只把 YOLO 的 `box` 检测作为粗略搜索区域，自动判断螺母筐长轴方向，在透视矫正坐标中利用桌面平面校正后的深度断层搜索两个隔板，再把三个格子投影回原始 RGB 图像，因此格子可以显示为梯形或一般四边形，而不是固定的轴对齐矩形。深度证据不足时才回退到几何先验，并将几何方向、方法、置信度、桌面平面是否消除显示在状态接口中。其它目标按多边形内的中心位置绑定到 `B#-G#`。目标表格同时显示检测框中心附近的深度中值，以及基于 RGB 相机内参计算的相机坐标 `X,Y,Z`（单位 mm）。这组坐标是 Gemini 2 RGB 光学坐标系下的目标中心位置，不是机器人底座坐标；若要给机械手直接使用，还需要后续的手眼外参变换。

当前格子视图是第一版深度几何后处理：它已经尝试使用 RGB-D 对齐后的深度断层寻找两个隔板；盒子明显倾斜时，仍需要下一步加入盒子四角/平面拟合和透视校正，不能把当前矩形网格误认为已经完成畸变校正。

另开一个 WSL 终端查看图像话题：

```bash
source "$HOME/setup_fivefinger_wsl.sh"
ros2 topic list --no-daemon --spin-time 5 -t
```

Gemini 2 被 `usbipd` 附加到 WSL 时，Windows 原生程序暂时不能同时使用它。切回 Windows 使用相机前，在管理员 PowerShell 执行：

```powershell
& 'C:\Program Files\usbipd-win\usbipd.exe' detach --busid <实际BUSID>
```

再需要给 WSL 使用时，先让 WSL 保持运行，然后在管理员 PowerShell 执行：

```powershell
& 'C:\Program Files\usbipd-win\usbipd.exe' attach --wsl --busid <实际BUSID>
```

## Fine-tune 前需要准备

网页要求：

- 基础模型路径，例如 `best.pt`；
- YOLO 格式数据集的 `data.yaml`；
- 可用的 CUDA/PyTorch 环境，或选择 `cpu`。

训练产物和记录保存在 `yolo_lab_data/`，包括模型登记、实验记录、训练日志和截图。这个目录是实验数据，不要随意删除。

## 当前边界

第一版未直接控制灵巧手或机器人动作；网页先验证“相机 → RGB/Depth → YOLO → 坐标/距离 → 实验记录”。确认视觉链路稳定后，再接相机坐标到机器人坐标的标定、IK 和手部状态机。

## 视觉识别代码范围

本仓库包含 Gemini 2 RGB-D 视觉测试链路的源码：

- `camera/`：相机网页、ROS2 bridge 与 YOLO 实验台的工程化实现；
- `gemini2_yolo_lab.py`：实时网页、YOLO 推理、RGB-D 对齐结果显示、蓝色螺母筐三格透视划分、深度隔板检测、跳变平滑，以及六边形螺母几何验证；
- `gemini2_ros2_bridge.py`：WSL ROS2 RGB-D 数据桥接；
- `gemini2_web_camera.py`：Gemini 2 图像查看辅助程序；
- `run_*.ps1`、`run_*.sh`、`setup_*.ps1`、`setup_*.sh`：Windows/WSL 启动和环境脚本；
- `使用教程.md`：从环境准备、USB/IP、ROS2、bridge 到网页和第三个窗口的完整使用说明。

PyBullet 仿真代码、配置、脚本和工具统一位于 `pybullet/`。原 `sim.*` 导入与
`sim/scripts/*`、`sim/tools/*` 路径继续作为兼容入口使用。

仓库按代码仓库方式维护，不提交 `.venv`、运行日志、截图、训练产物和 `.pt/.onnx` 权重文件。模型权重请通过“模型管理”登记本机路径，或由团队单独使用模型存储/发布渠道分发。
