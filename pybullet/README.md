# 双臂仿真（Bimanual Simulation）

双臂 + 双 O6 灵巧手整机的三螺母搬运任务仿真（PyBullet，无头/GUI 双模式）。

## 快速开始

```bash
# 依赖：pybullet、numpy、scipy、pyyaml
pip install pybullet numpy scipy pyyaml

# 三螺母任务全流程（无头，输出关键帧/轨迹/判定日志）
python pybullet/scripts/bimanual_flow.py

# GUI 可视化（规划期双臂静止约 7 分钟，之后执行期慢速演示）
python pybullet/scripts/bimanual_flow.py --gui

# 冒烟测试（载入/IK/可达性/手部控制自检）
python pybullet/scripts/bimanual_smoke_test.py
```

Windows 可直接用仓库外的 `run_bimanual_flow.bat`（或参考其内容）。

## 任务

官方赛题：桌面左侧盒内（20×30cm，隔成 3 格 20×10）三颗螺母
（M45/M27/M8）随机平放，右侧蓝筐 3 格（每格 20×20）。按大→中→小
顺序抓取入对应格。策略：左臂盒内取 → 暂放点放置 → 右臂暂放点取 →
筐格上方下探释放（螺母轻落入格，手不进筐）。

## 架构（pybullet/fivefinger_pybullet/bimanual.py + pybullet/scripts/bimanual_flow.py）

- **规划/执行分离**：规划期逐关键帧解"掌心朝下 + 指尖位置"IK
  （68 关键帧，暖启动保证解序列连续）；执行期指尖沿规划路径逐帧
  增量跟踪（每帧 ≤5mm，无传送）——路径安全由构造保证，对任意
  坐标泛化。
- **掌面定向**：掌面法向（EE 系常量，食指弯曲方向自校准掌心侧）
  映射到世界 +z；yaw 为自由维由近及远扫描（±100°）。
- **抓/放**：constraint 附着占位（FIXED 约束把螺母挂到手上，
  释放后自由落体入格）——真实手型抓取解后续替换。
- **判定**：入格（格内 + 贴底 + 静止）逐颗输出；违规接触
  （臂/手 ↔ 桌/盒/筐）逐段汇总。
- **关节限位安全余量** 0.05rad；轨迹连续性检查工具见
  `scripts/traj_continuity_check.py`。

最近一次验收：3 颗全部入格、全程零违规接触、轨迹连续 PASS
（最大帧间关节跳变 12.8mrad = 电机限速步长）。

## 目录

```
pybullet/
├── fivefinger_sim/      # 不与第三方 pybullet 模块重名的仿真 Python 包
│   ├── bimanual.py      # 双臂整机仿真层（LAYOUT 布局/IK/掌面定向/道具）
│   ├── scene.py         # 连接/地面/O6 手（单手场景）
│   ├── config.py        # 规格参数（螺母/手 SDK 映射等）
│   └── nut.py           # 螺母资产生成（幂等）
├── scripts/
│   ├── bimanual_flow.py        # 三螺母任务全流程（主入口）
│   ├── bimanual_smoke_test.py  # 冒烟测试
│   └── ...验证脚本（掌面朝向测量/轨迹连续性/可达域探测等）
├── tools/               # 滑块调试界面
└── 双臂仿真现状与后续方案.md   # 详细交接文档（历史踩坑记录）
models/                  # 仿真的模型依赖（整机 URDF 组件树 + 螺母）
```

⚠️ 布局尺寸部分为占位值（桌宽、50cm 间距待现场确认），全部集中在
`fivefinger_sim/bimanual.py` 的 `LAYOUT`，禁止在调用方写死。

旧的 `sim.*` 导入以及 `sim/scripts/*`、`sim/tools/*` 执行路径由项目根目录
的兼容层保留；新代码使用 `fivefinger_sim` 包。
