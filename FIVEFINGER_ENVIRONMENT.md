# FiveFinger 环境配置记录

配置目标是复用现有 WSL LBot/ROS2 环境，让 Orbbec Gemini 2 通过 ROS2 Jazzy 被识别，并保留 Windows 侧 YOLOv11 实验网页环境。

## 已复用的环境

- WSL 发行版：Ubuntu 24.04.4 LTS，WSL 2；
- ROS2 Jazzy：`/opt/ros/jazzy`；
- LBot：`$HOME/lbot_ws`；已有 `.venv` 和 `.venv_ros`，未重复创建；
- Windows YOLO 环境：本项目 `.venv`，已安装 Flask、OpenCV、CPU PyTorch 和 Ultralytics；
- WSL apt 镜像：Ubuntu archive/security 使用清华镜像；ROS2 源仍使用官方源；
- WSL pip 镜像：阿里云 PyPI simple 源；
- Windows 项目 venv pip：阿里云 PyPI simple 源。

## Gemini 2 配置结果

- Windows 设备：Orbbec Gemini 2，BUSID 需要以队友电脑上的 `usbipd list` 实际结果为准，VID:PID `2bc5:0670`；
- 当前状态：已通过 `usbipd-win` 附加到 WSL；
- WSL 识别：Gemini 2，USB 3.0；
- 固件：`1.4.92`；
- Orbbec ROS2 wrapper/SDK：`2.9.3`；
- 工作空间：默认使用 `$HOME/orbbec_ws`；
- 分支：`v2-main`；
- 构建结果：`orbbec_camera_msgs`、`orbbec_description`、`orbbec_camera` 三个包构建成功；
- udev 规则：`/etc/udev/rules.d/99-obsensor-libusb.rules` 已安装。

## 日常使用

```bash
source "$HOME/setup_fivefinger_wsl.sh"
gemini2_list
gemini2_launch
```

相机验证过的核心话题包括：

```text
/camera/color/image_raw
/camera/color/camera_info
/camera/depth/image_raw
/camera/depth/camera_info
/camera/ir/image_raw
/camera/ir/camera_info
```

启动函数使用 `color_format:=MJPG`、`depth_format:=Y16`、`ir_format:=Y8`、硬件对齐和帧同步。这组参数已经通过实际设备测试；默认配置曾出现 USB 转发环境下的深度帧 buffer size 不匹配，因此不要随意删掉这些显式格式参数。

## Windows 与 WSL 的相机切换

相机同一时刻只能由一侧使用。切回 Windows：

```powershell
& 'C:\Program Files\usbipd-win\usbipd.exe' detach --busid <实际BUSID>
```

重新交给 WSL：

```powershell
& 'C:\Program Files\usbipd-win\usbipd.exe' attach --wsl --busid <实际BUSID>
```

## 尚未自动改动的部分

- 没有改机器人 IP、SSH、LBot 源码或手眼标定文件；这些需要真实机器人和标定数据后再做；
- 没有在 Ubuntu 24.04 WSL 中强装 `pyorbbecsdk`。资料中给出的 Python SDK 路线与当前系统版本兼容性不足，且 ROS2 wrapper 已能直接稳定识别 Gemini 2；
- 当前网页已增加 Windows Gemini 2 UVC 识别：会按 `VID:PID 2BC5:0670` 锁定 `Orbbec Gemini 2 RGB Camera`，不再依赖易变化的 OpenCV 摄像头编号；这条 Windows 备用路线提供 RGB，深度仍由 ROS2 或 `pyorbbecsdk` 路线提供。
