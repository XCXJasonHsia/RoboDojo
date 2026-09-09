# Camera 工程

Gemini 2 相机相关程序集中在此包中：

- `yolo_lab.py`：RGB-D、YOLO 推理、标注与训练网页实验台；
- `ros2_bridge.py`：ROS2 RGB-D 到 HTTP 的桥接服务；
- `web_camera.py`：ROS2 Image 话题网页预览工具。

为兼容既有部署脚本，项目根目录的三个 `gemini2_*.py` 仍是正式入口，
也可以使用模块方式运行：

```bash
python -m camera.yolo_lab --source auto --port 8080
python -m camera.ros2_bridge --port 8765
python -m camera.web_camera --port 8080
```

运行数据仍写入项目根目录的 `yolo_lab_data/` 和 `captures/`，迁移目录不会
改变已有模型登记及截图位置。
