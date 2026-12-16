# Unitree Deploy

[English](README.md)

面向 Unitree 机器人的轻量级部署代码库。

本项目把 ONNX 策略、观测构造、DDS 通信、MuJoCo 模型和控制器状态机整理成一套可复用流程，适合先在仿真中验证策略，再用相同控制路径部署到 Unitree 真机。

## ✨ 特性

- 同一套 controller runtime 支持 `sim` 和 `real` 模式。
- 通过可配置的 `yaml` 文件加载 ONNX policy。
- 支持多 policy 切换。
- 提供模板生成器，方便自定义部署需求，例如自定义 observation。

## 📦 项目结构

```text
src/unitree_deploy/
├── cli/              # 命令行入口
├── runtime/
│   ├── controllers/  # policy/Z1 控制主循环与 checkpoint 加载
│   ├── state_machine/
│   │   ├── machine.py   # 状态生命周期与切换调度
│   │   ├── config.py    # YAML、事件、目标姿态与增益解析
│   │   ├── registry.py  # 状态构建与切换目标校验
│   │   ├── filters.py   # 共用的目标平滑
│   │   └── states/      # 姿态、policy 与手臂过渡状态实现
│   ├── simulation/   # MuJoCo bridge 与键盘输入
│   ├── transport/    # Unitree DDS 适配与遥控输入解码
│   ├── trajectory/   # 轨迹录制与回放应用
│   └── timing.py     # 共用的循环计时
├── policy/
│   ├── base_policy.py  # 通用 ONNX 封装与 checkpoint 加载
│   └── motion_tracking/  # 动作跟踪策略与参考数据
├── obs/              # 共用观测项与策略专用观测项
├── visualization/    # 机器人状态可视化
├── utils/            # 通用工具
└── robot_model/      # 内置 MuJoCo 机器人与地形资源

ckpt/
├── g1/               # G1 示例策略与 multi-ckpt 配置
└── go2/              # Go2 示例策略
```

## 🚀 安装

```bash
uv sync
source .venv/bin/activate
```

如果需要 mjviser 浏览器可视化依赖，用于实时机器人状态可视化：

```bash
uv sync --extra viewer
```

`unitree_sdk2_python` 需要单独安装到同一个 Python 环境中。

## 🕹️ 快速开始

启动 MuJoCo 到 DDS 的仿真桥：

```bash
unitree-sim-bridge --robot g1
```

MuJoCo Viewer 窗口内显示移动、policy 和仿真控制的按键提示。
按 `?`（`Shift` + `/`）可显示或隐藏提示。
默认屏蔽原生键盘快捷键。在 Viewer 中按 `F12` 可恢复原生快捷键，同时禁用全局 sim2sim 控制键，避免终端输入触发仿真命令；再按一次恢复 sim2sim 控制并屏蔽原生快捷键。
按 `T` 可切换相机是否跟随机器人。相机跟随功能要求
机器人 `visualizer.yaml` 中的 `viewer.camera.track_body` 已配置。

velocity command policy 运行时显示 mjlab 风格的速度箭头：蓝色/青色表示目标/实际线速度，
绿色/浅绿色表示目标/实际 yaw 角速度。默认按 `G` 统一切换速度箭头和 motion ghost；
显示状态在 policy 切换后保留，并同步应用于 MP4 导出。已有 `motion_ghost.toggle_key` 配置会作为两者的共同按键。

速度箭头的位置和大小可在各机器人 `visualizer.yaml` 的现有 `viewer` 配置下调整：

```yaml
viewer:
  policy_debug_viz:
    velocity:
      offset: [0.0, 0.0, 0.3]  # base-link 坐标系偏移，单位米；Go2 使用此高度
      scale: 0.5              # 目标和实际速度共用的箭头长度比例
      width: 0.015            # 箭头宽度，单位米
```

未配置时默认 `offset: [0.0, 0.0, 0.1]`、`scale: 0.5`、`width: 0.015`。
offset 不随 scale 缩放；修改后重启 bridge 生效，视频导出使用相同配置。

按 `=` 加速、`-` 减速，依次切换 `0.5x`、`1x`、`2x`、`3x`、`4x`、`5x`、`6x`、`7x`、`8x` 物理仿真速度，默认 `1x`，达到边界后不再变化。
物理时间步长保持不变，当前倍率会显示在 bridge 终端状态中；暂停期间也可选择倍率，按 `space` 恢复后生效。
独立 policy controller 仍使用配置的运行频率，因此这些按键会改变物理时间与 controller 更新的比例。
`Space` 会同时暂停物理、policy 更新和 motion reference，恢复时从原来的帧继续。
更新后请同时重启 bridge 和 controller，以启用同步暂停。

启动仿真 controller：

```bash
# ckpt参数如果输入为路径，默认加载其中的policy.yaml文件
unitree-controller --mode sim --ckpt ckpt/g1/vanilla_ppo_flat

# 也可以直接指定 policy YAML 文件。
unitree-controller --mode sim --ckpt ckpt/g1/vanilla_ppo_flat/policy_torso_base.yaml
```

使用 multi-policy 配置：

```bash
unitree-controller --mode sim --multi-ckpt ckpt/g1/multi_ckpt.yaml
```

启动 viser 可视化：

```bash
unitree-visualizer --mode sim --robot g1
```

### 同机共享 RealSense

采集进程通过 Linux 共享内存向 Viser 和 policy 提供最新一帧。

```bash
uv pip install pyrealsense2
unitree-realsense --robot g1
unitree-visualizer --mode real --robot g1 --net eth0 --camera
```

两端使用 `visualizer.yaml` 中相同的相机名。Policy 可通过
`unitree_deploy.runtime.transport.realsense.RealSenseReader` 读取。

<!-- [Go2 Proof-Loco checkpoint](ckpt/go2/proof_loco/README.md) 提供 WebDemo 模型、 -->
<!-- MuJoCo 深度传感器和可更换的真机深度源，目录内有两种部署方式。 -->
<!-- [Go2 height scan 插件](ckpt/go2/height_scan/README.md) 可从 MuJoCo 或真机建图进程 -->
<!-- 读取地形网格，供使用 height scan 的策略接入。 -->
<!--  -->
回放已保存的轨迹，默认使用 Viser 前端：

```bash
unitree-trajectory-replay export/runs/g1_walk/20260629-153012/trajectory.npz
```

也可以切到原生 MuJoCo Viewer：

```bash
unitree-trajectory-replay \
  --viewer mujoco \
  export/runs/g1_walk/20260629-153012/trajectory.npz
```

MuJoCo Viewer 前端支持 `space` 播放/暂停，左右方向键逐帧步进，`r` 回到开头，`+/-` 调速，`l` 切换循环播放。

浏览器里的 policy 展示已经移到独立的 `web_policy` 项目：

```bash
cd /home/syw/.gitrepos/web_policy
web-policy --robot g1 --ckpt /home/syw/.gitrepos/unitree-deploy/ckpt/g1/vanilla_ppo_flat
```

打开 `http://127.0.0.1:8000` 查看。

真机运行时需要显式指定 DDS 网卡：

```bash
unitree-controller --mode real --net <interface> --ckpt ckpt/g1/vanilla_ppo_flat
```

仿真和真机的主控制器、Z1 控制器都从当前策略的 `policy.yaml` 读取上位机力矩限幅配置。以下 Go2 示例使用正负对称的限值，单位为 Nm。

```yaml
clip_torque: true
torque_limits:
  '.*_hip_joint': 23.7
  '.*_thigh_joint': 23.7
  '.*_calf_joint': 30.0
```

两个字段都省略时默认不限幅。只写 `torque_limits` 即可启用限幅。显式设置 `clip_torque: true` 时必须提供 `torque_limits`。每个 SDK 关节名必须完整匹配且仅匹配一条正则表达式，限值必须是有限正数。`clip_torque: false` 关闭当前策略下所有命令的上位机限幅，包括站立和阻尼状态。

两个控制器都使用电机端 PD，下发的前馈力矩始终为零。启用限幅时，上位机根据最近反馈修正目标位置，限制预估 PD 力矩。只有速度增益时，改为修正目标速度。仿真桥忽略 MJCF 的力矩限制，也不在 MuJoCo 中应用 YAML 限值。如果执行时关节状态发生变化，实际力矩可能超过预估限值。设计原因和后续 C++ 方案见 [TODO.md](TODO.md)。

用模拟输入测试单模型 ONNX 推理延迟，可运行 `unitree-controller --dryrun --ckpt ckpt/g1/vanilla_ppo_flat`。命令也支持 `--multi-ckpt` 和 `--inference-backend`。每个模型预热 100 次，再单独计时 1000 次，输出平均值、P50、P95 和最大值。计时范围为一次同步 ONNX 调用，观测构造和 DDS 通信均在范围之外。

Jetson Orin 上默认用 CPU 版 ONNX Runtime，可直接使用上面的启动方式。
如果要用 GPU 加速 ONNX 推理，先装与板上 JetPack 和 Python 匹配的 GPU 版 ONNX Runtime，
再在启动命令里加上 `--inference-backend tensorrt`。

安装和验证步骤见 [Orin TensorRT 配置指南](README.tensorrt.zh-CN.md)。

### Z1 阻抗控制器

Z1 控制器复用 locomotion controller 的 `A`/`Start`/`X` 状态机操作：

- `A`：从机械臂当前实测姿态移动到 `default_qpos`。
- `Start`：默认姿态移动完成后进入阻抗模式。
- `X`：回到 damping。

real 模式会自动启动固定配置的 `z1_udp_service`，并连接
`rt/z1/lowstate` 和 `rt/z1/lowcmd`：

```bash
unitree-z1-controller \
  --mode real \
  --net <interface> \
  --ckpt ckpt/b2z1/b2z1_manip
```

sim 模式不会启动 UDP bridge。B2Z1 sim2sim 先启动 MuJoCo bridge：

```bash
unitree-sim-bridge --robot b2z1 --net lo
```

如果仿真中的 B2 底盘也需要主动控制，再启动 locomotion controller：

```bash
unitree-controller \
  --mode sim \
  --robot b2z1 \
  --net lo \
  --ckpt ckpt/b2z1/b2z1_loco
```

然后启动 Z1 controller：

```bash
unitree-z1-controller \
  --mode sim \
  --net lo \
  --ckpt ckpt/b2z1/b2z1_manip
```

控制器启动后保持 damping，不会自动移动机械臂。bridge 将
`rt/lowcmd`/`rt/lowstate` 映射到 12 个 B2 actuator，将
`rt/z1/lowcmd`/`rt/z1/lowstate` 映射到 7 个 Z1 actuator。两个 controller
共用同一份仿真遥控器，因此同时运行时，`A`、`Start` 和 `X` 会作用于两个状态机。

## Pico 人形遥操 / MimicLite

在两个终端启动 G1 仿真和控制器：

```bash
unitree-sim-bridge --robot g1 --net lo
unitree-controller --mode sim --robot g1 --net lo --ckpt ckpt/g1/mimic_lite
```

按 `Enter` 移到默认姿态。参考源就绪后按 `\`，先做手臂过渡，
完成后按 `b` 确认进入参考首帧保持。看到就绪提示后再按 `b` 播放。`g` 切换参考 ghost，`x` 回到 damping。
MimicLite 和 LAFAN SuperMimic 播放时按 `b` 暂停参考动作并固定当前帧，再按 `b` 继续；暂停期间 policy 持续跟踪该姿态。
空格暂停仿真和文件动作，`-` 和 `=` 同步调整播放倍速。

在第三个终端选择参考源：

```bash
# any4hdmi G1 动作（保留数据集的 manifest.json）
unitree-motion-source --config ckpt/g1/mimic_lite/policy.yaml --motion-path /path/to/clip.npz
# 或 Pico（启动 XRoboToolkit PC Service 并开启全身追踪）
unitree-motion-source --config ckpt/g1/mimic_lite/policy.yaml --human-height 1.75 --retarget gmr
```

动作源默认不启动预览；加 `--viser` 后启动 G1 参考姿态的 mjviser 同步预览，并打印浏览器地址。
在 `unitree-deploy` 仓库根目录运行，将 `viewer` 可选依赖及 Any4HDMI 共享查看器
安装到同一个环境中：

```bash
uv sync --extra viewer
uv pip install --no-deps -e /mnt/datasets/any4hdmi
```

将 `/mnt/datasets/any4hdmi` 替换为你的 Any4HDMI 仓库路径。`-e` 使用可编辑安装，
修改源码后无需重新安装，只需重启 `unitree-motion-source`。
`--no-deps` 避免安装 Any4HDMI 的训练依赖。

预览独立于 DDS 发布；不加 `--viser` 即为无界面发布。
仿真时，预览通过 `rt/policy_debug_viz` 显示控制器缓冲并对齐后的参考姿态，
与 sim-bridge ghost 一致；控制器参考未激活或超过 0.5 秒未更新时，恢复显示动作源姿态。

也可直接给控制器传 `--motion-path`。播完或 DDS 参考中断时，GMT 继续跟踪最后有效帧。
启动新的发布进程后，控制器会自动准备手臂，完成后按 `B` 确认保持新首帧，就绪后再按 `B` 播放。
Pico：站直完成标定，用 Pico `X` 切换实时输入；需安装 `xrobotoolkit_sdk` 和选用的后端
（支持 XRobot 的 GMR、FRAX 或 RoboKit）。

真机将控制器改为 `--mode real`，两个进程用 `--net` 指定各自的 DDS 网卡。
宇树手柄用 `A` → `Start` → `B`（确认）→ `B`（播放），`X` 回到 damping。

## 🧩 部署目录

一个 policy deployment 目录通常包含：

```text
ckpt/<robot>/<policy>/
├── policy.yaml             # policy、observation、关节顺序和增益配置
├── policy.onnx             # 导出的 ONNX，也可以在 YAML 中改成其他相对路径
├── custom_observations.py  # [可选] 自定义 observation
└── custom_policy.py        # [可选] 自定义推理或 action 后处理
```

交互式生成模板：

```bash
unitree-plugin-template
```

也可以脚本化生成：

```bash
unitree-plugin-template ckpt --robot g1 --name my_policy
```

`policy.yaml` 中最关键的字段：

```yaml
policy_path: "policy.onnx"
imu_source: pelvis  # G1 可选 pelvis 或 torso
obs_joint_order: [...]
action_joint_order: [...]
sdk_joint_order: [...]
```

`obs_joint_order`、`action_joint_order` 和 `sdk_joint_order` 会按关节名自动推导重排索引，不需要手写 index。

`observation_types` 中的内置类可以直接写类名，自定义类使用 `模块名:类名`，原有的完整导入路径仍然支持：

```yaml
observation_types:
  base_ang_vel: BaseAngularVelocityObservation
  joint_pos_rel: JointPositionObservation
  prev_action: PreviousActionObservation
  custom_obs: "custom_observations:CustomObservation"
```

G1 policy 必须按训练时使用的 IMU 设置 `imu_source`。`pelvis` 读取
`LowState.imu_state`，`torso` 订阅 `rt/secondary_imu`；G1 仿真会同时发布两路。
其他机器人必须省略 `imu_source`，始终读取各自的 `LowState.imu_state`。

## 🔁 多策略切换

需要在运行时切换多个 policy 时，使用 `--multi-ckpt`：

```yaml
default: vanilla_ppo_flat

ckpts:
  vanilla_ppo_flat: "./vanilla_ppo_flat"
  unitree_rl_lab_flat: "./unitree_rl_lab_flat"

switch:
  enabled: true
  button: B
  order: [vanilla_ppo_flat, unitree_rl_lab_flat]
  only_when: [run_policy]
  on_switch: null
```

仿真中按 `b` 切换 policy；真机遥控器默认使用 `B`。同一个 manifest 下的 policy 必须共享 `sdk_joint_order` 和 `policy_step_dt`，但 observation、action、gain 和 ONNX 文件可以不同。

## ⌨️ 默认控制

默认状态机使用这些遥控器按键：

- `A`: 移动到默认关节位置。
- `Start`: 运行当前 policy。
- `B`: 在启用 multi-ckpt 时切换 policy。
- `X`: 回到 damping。

仿真中的键盘映射是：`enter` 对应 `A`，`\` 对应 `Start`，`b` 对应 `B`，`x` 对应 `X`。

## G1 + BrainCo Revo2 有线接入

PC 运行身体策略和手部客户端，两个进程各自绑定 PC 有线网卡，使用 DDS domain 0。
G1 开发板运行 [宇树 brainco_hand_service](https://github.com/unitreerobotics/brainco_hand_service)，
负责左右手 USB 转 RS-485 与 DDS 双向通信。已有该服务时不要再启动第二份服务或
[BrainCo ROS 2 串口节点](https://github.com/BrainCoTech/unitree-g1-brainco-hand)占用同一串口。

| 对象 | 状态 | 命令 | SDK2 IDL |
| --- | --- | --- | --- |
| G1 身体 | `rt/lowstate` | `rt/lowcmd` | `unitree_hg` 的 LowState_ / LowCmd_ |
| 左手 | `rt/brainco/left/state` | `rt/brainco/left/cmd` | `unitree_go` 的 MotorStates_ / MotorCmds_ |
| 右手 | `rt/brainco/right/state` | `rt/brainco/right/cmd` | 同左手 |

### Mode 15 Revo2 Touch 仿真

在仓库根目录使用项目环境。模型是独立私有仓库，源码安装时只需克隆一次。
父仓库和 wheel 不包含私有模型。已验证版本为 `a0ec83a7973a6c4101e2be3c2c70a9e2a91f04a2`。

```bash
git clone https://github.com/xander-2077/g1_revo2 src/unitree_deploy/robot_model/g1_revo2
```

在各终端激活环境，用以下命令启动。仅查看模型和手动预览时只需终端 2。

```bash
# 终端 1，启动 MuJoCo 仿真桥，初始暂停，在桌面环境中按空格继续
PYTHONPATH=src python -m unitree_deploy.cli.sim_bridge --robot g1_revo2 --net lo

# 终端 2，订阅仿真状态
PYTHONPATH=src python -m unitree_deploy.visualization.visualizer --robot g1_revo2 --mode sim --net lo

# 终端 3，可选，仿真运行时用独立 DDS 话题移动左手食指
PYTHONPATH=src python -m unitree_deploy.cli.revo2 --net lo --side left --send --target 0 0 0.4 0 0 0 --speed 0.5
```

仿真桥和 Viser 也接受 `--robot g1revo2` 或 `--robot g1 --revo2`。
仿真桥单独使用 `--robot g1` 保持普通 G1 模型。使用现有 G1 策略时保留原 29 维动作顺序。
录制该模型的轨迹请传 `--robot g1_revo2`。录制器通过手部状态还原手指位置，不记录触觉流。

加载器读取 `g1_29dof_mode_15_revo2_touch_sim.urdf`，保留独立指腹和左掌四个碰撞凸包。
运行时补充浮动基座、双 IMU、相机、吊挂点、29 个身体电机、12 个手指位置伺服和
10 个 mimic 约束。双手的速度上限和力矩范围来自 URDF。手指伺服的 kp=6、kv=0.05
及关节 armature=0.00005 是 2 ms 步长下的仿真参数，未做实机辨识。
每个指腹的接触力取自 MuJoCo 接触求解器，累加后转到指腹局部坐标系，
表示指腹对接触物的作用力。未接触时为零。仿真无需 Jetson 扩展。
手动预览和 Force demo 只修改 Viser 画面，查看仿真反馈时请关闭它们。
运行 `PYTHONPATH=src python scripts/check_g1_revo2.py` 可离线检查模型加载、手指跟踪和十个指腹接触。

### 先检查网络和反馈

以下假设 PC 有线网卡为 eno2，Jetson 为 192.168.123.164。按实际设备替换。
PC 配同网段的未占用地址，例如 192.168.123.222/24。确认路由显示 dev eno2，
若指向代理或 VPN，先让机器人网段走有线直连。Jetson 上确认服务使用接入该网段的网卡，
日志有左右手各自的 bound 记录。服务不存在时按宇树仓库说明在 Jetson 安装。

```bash
ip -br addr show eno2
ip route get 192.168.123.164
ssh unitree@192.168.123.164 'ip -br addr; systemctl status brainco_hand.service --no-pager; journalctl -b -u brainco_hand.service -n 60 --no-pager'
```

在已安装本项目和 unitree_sdk2_python 的 PC 环境执行。未安装命令入口时，可在仓库根目录
将 `unitree-revo2` 替换为 `PYTHONPATH=src python -m unitree_deploy.cli.revo2`。

```bash
unitree-revo2 --net eno2 --check-g1
unitree-revo2 --net eno2 --side left
```

默认只订阅双手，`--check-g1` 增加身体状态检查。最多等 5 秒，要求最近 250 ms 内收到所选反馈。
身体有反馈而单手缺失时，检查对应串口、供电和服务绑定。全部缺失时检查有线网卡、
DDS 组播和防火墙。收到状态只证明回传链路可用。

### Viser 实时查看双手（无需 Policy）

安装 viewer 依赖后，在仓库根目录选择一条命令运行。已克隆完整模型时，Viser 的 G1 默认加载 Revo2，
可用 `--no-revo2` 恢复橡胶手。自定义 XML 默认保持原样。

```bash
# 本地预览，不需要仿真桥或控制器
PYTHONPATH=src python -m unitree_deploy.visualization.visualizer --robot g1 --mode sim --net lo

# 有线真机，只订阅反馈，不接管运控
PYTHONPATH=src python -m unitree_deploy.visualization.visualizer --robot g1 --mode real --net eno2
```

打开终端打印的地址，在 **Focus** 选择 **Left / Right** 查看手部特写，**Body** 返回全身。
仿真模式下可在每只手的面板勾选 **Manual preview**，通过六个滑块检查联动。
取消勾选恢复 DDS 显示。滑块只影响画面，真机模式隐藏手动预览。

每只手的标题栏分别显示姿态（Pose）和触觉（Touch）来源。`Waiting` 表示尚无有效反馈，`Live` 表示 DDS 正在更新。
姿态超过 250 ms 未更新或最新数据无效时显示 `Stale`，画面保留最后有效姿态。
画面以 20 Hz 读取最新状态。按宇树 xr_teleoperate 的顺序，前两路映射拇指掌骨和近节，
后四路映射食指到小指的近节。每路按 URDF 关节范围线性换算，5 个远节用 mimic 比例估算。
Viser 只做正运动学。实际动力学和指腹碰撞由独立的仿真桥计算。

### 单手目标与身体控制

每只手依次为拇指、拇指辅助轴、食指、中指、无名指、小指。q 是归一化位置 [0, 1]，
dq 是归一化速度 (0, 1]，工具默认 0.2。以下示例会改变左手六轴目标。
仅在手中无物、活动范围清空、确认当前六轴位置均接近 0 且没有其他手部指令源时执行。

```bash
unitree-revo2 --net eno2 --side left --send --target 0 0 0.1 0 0 0 --speed 0.2
unitree-revo2 --net eno2 --side left
```

第一条仅发布一次，第二条重新读取实际位置。[服务主循环](https://github.com/unitreerobotics/brainco_hand_service/blob/main/main.cpp)
会重复写入最近目标，退出客户端或断网不能用作急停。发布成功也不代表手指到位。

身体控制器独立运行。`unitree-controller --mode real` 确认后会释放当前运控并接管全身低层控制。
先确认机型、策略、吊挂保护、周围净空和遥控接管条件，停止其他身体控制程序。
不要用真机控制器探测连通性。以下为 G1-29 的示例，离线推理不验证加装双手后的平衡。

```bash
unitree-controller --dryrun --ckpt ckpt/g1/vanilla_ppo_flat
# 仅在具备真机接管条件后执行
unitree-controller --mode real --net eno2 --ckpt ckpt/g1/vanilla_ppo_flat
```

该策略输出 29 个身体关节目标，不含手指。连续手部控制可在独立进程中初始化一次
`ChannelFactoryInitialize(0, "eno2")`，从 `unitree_deploy.runtime.transport.revo2`
分别构造 `Revo2Hand("left", writable=True)` 和 `Revo2Hand("right", writable=True)`。
收到有效 `positions()` 后由遥操或策略提供各自的六维目标，调用 `send(positions, speed)`，
退出时调用 `close()`。避免在身体实时循环内等待 DDS 匹配。

### Revo2 指尖三维力和接近觉

在 Viser 的 **Fingertip forces & proximity** 面板查看两手各五指的 Fx、Fy、Fz 和合力大小。
左手为青色箭头，右手为橙色箭头。用 **mm / N** 调整长度比例。
小于 0.01 N 的箭头隐藏，其余箭头长度限制在 9–150 mm，数值表不受显示比例影响。
离线模式可勾选 **Force demo · simulated**，选择全部或单个手指，拖动三轴力滑块，
再配合 **Manual preview** 观察力箭头随手指转动。演示只影响本地画面。

左右手各用一个话题 `rt/brainco/left/touch`、`rt/brainco/right/touch`，同帧包含五指三维力、接近觉和状态字。
**Prox. (raw)** 显示每指的电容变化原始值，未换算成距离。仿真不生成接近觉。
**Status** 显示逐指状态字，窄面板中显示在指名下方。无效读数所在行以琥珀色标注。
`no new sample` 表示对应指的传感器序号尚未变化或已超过 250 ms 没有更新。

原版宇树手部服务没有触觉输出。实测数据需要[Jetson 触觉扩展或兼容发布端](jetson/revo2/README.md)。
在真机模式下，力和关节反馈都有效才绘制箭头。任一路超过 250 ms 未更新就隐藏该手箭头。
表格中的「—」代表传感器读数无效。指腹坐标方向需按实际安装校验。

### 一键测试 nominal pose 和双手开合

在项目根目录运行。脚本自带无窗口 MuJoCo 仿真桥和身体控制器，绑定本机 lo。
先停止同一 DDS 域的其他仿真桥和控制器。可以保留独立 Viser 窗口，关闭手动预览和模拟力演示。

```bash
PYTHONPATH=src python scripts/test_g1_revo2.py
```

默认 domain 0，另选隔离域可加 `--domain 78`。测试读取
`ckpt/g1/vanilla_ppo_flat/policy.yaml` 的 default_qpos 和固定站姿增益，
使用吊挂仿真，2 秒插值到 nominal pose，再用 2 秒张开双手，随后每 4 秒平滑开合一次。
完成 3 轮后返回 nominal 并结束测试。默认并拢目标约为四指行程的 65%，拇指两轴为 45% 和 35%。
该测试不执行行走策略。它核对双手实际开合次数、身体姿态偏差和触觉数据有效性。
空手开合可以全程为 0 N，有接触的测试见 `scripts/check_g1_revo2.py`。

### 交互式状态机

使用 [revo2_state_machine.yaml](ckpt/g1/revo2_state_machine.yaml) 时，手部命令由状态机统一发送。
在两个终端分别启动仿真桥和控制器，不要再运行上面的一键测试或其他手部命令源。

```bash
PYTHONPATH=src python -m unitree_deploy.cli.sim_bridge --robot g1_revo2 --net lo

PYTHONPATH=src python -m unitree_deploy.cli.controller --mode sim --robot g1_revo2 --net lo \
    --ckpt ckpt/g1/vanilla_ppo_flat --state-machine ckpt/g1/revo2_state_machine.yaml
```

仿真桥启动后按空格解除暂停。按键对应如下。

| 当前状态 | 仿真键 | 遥控器 | 行为 |
| --- | --- | --- | --- |
| damped 或 run_policy | Enter | A | 插值到 nominal 并保持 |
| nominal | B | B | 保持身体，双手循环开合，完成后回 nominal |
| hand_cycle | Enter | A | 中断手部动作，回 nominal |
| nominal | 反斜杠 | Start | 运行身体策略 |
| 以上非阻尼状态 | X | X | 身体进入阻尼 |

`hand_cycle` 使用 `revo2_cycle` 状态，可配置 cycles、period、speed 和 closed。
任一只手缺少新鲜位置反馈时禁止进入。运行中反馈中断会返回 nominal，
只对仍有有效反馈的手尝试发送当前姿态。串口服务可能继续执行最后目标，断联和 X 均不能保证手指停止。
触觉用于观测，不参与闭环限力。真机前可先做只读检查，要求身体、双手和十指反馈全部有效：

```bash
PYTHONPATH=src python -m unitree_deploy.cli.revo2 --net eno2 --check-g1 --check-touch --check-proximity
```

真机需先确认手型、触觉发布端、可靠吊挂和运控接管条件。控制器的 real 模式会释放原厂运控，
固定关节目标不能保证自由站立。独立仿真测试脚本只支持本机仿真。
