# Go2 Proof-Loco 感知策略

Steel RSSM 与 PROOF 共用 [深度观测实现](../proof_loco/proof_loco_observations.py)。单独打包时，请保留该文件及其相对路径。策略运行于 50 Hz。Actor 读入 450 维本体观测和 64 维深度特征，编码器读入两帧相隔约 100 ms 的 `23 × 44` 深度图。

RealSense 以 480 × 270、30 Hz 采集原始深度，MuJoCo 以 48 × 27、20 Hz 渲染。两者都将无效或超过 2 m 的深度设为 2 m，按相机内参重采样到 87° × 58° 的 48 × 27 网格，四边各裁 2 像素。对剩余的 44 × 23 图像做 3 × 3 高斯模糊（σ = 1），再将深度截到 [0.1, 2.0] m 并线性归一化到 [0, 1]。部署时不添加随机噪声或遮挡。

深度编码器以 10 Hz 更新。启动或重置时，用最新帧填满两个输入通道。之后每 5 个策略步直接读取最新可用帧，按「上次采样、当前采样」送入编码器，不额外延迟一帧。其余策略步复用深度特征。Viser 的 **Policy depth** 显示当前采样（`index: 1`）。

## MuJoCo 仿真

在仓库根目录分别运行两个命令。

```bash
unitree-sim-bridge --robot go2 --net lo --terrain rough \
  --sensor ckpt/go2/proof_loco_steel_rssm/sim_depth_camera_sensor.yaml
unitree-controller --mode sim --net lo --ckpt ckpt/go2/proof_loco_steel_rssm
```

在仿真中按空格开始，按 Enter 进入默认姿态，再按反斜杠键启动策略。相机位姿和仿真采样频率在 `sim_depth_camera_sensor.yaml` 中配置。上述命令使用 Unitree Deploy 的 Go2 模型和 rough 场景。

MuJoCo viewer 中，按 `G` 可切换深度相机视锥线框。在线框对应的 `sim_depth_camera_sensor.yaml` 和采样点对应的 `sim_height_scan_sensor.yaml` 中，可分别设置 `params.debug_rgba`（红、绿、蓝、不透明度，每项取 0 到 1）。左下角显示实时深度图（近处为黑，远处为白）。加载 [height scan 传感器](../height_scan/README.md) 时也会单独发布高度网格。

## 真机深度源

RealSense 采集和 controller 在同一台机器运行。按实际相机填写 `realsense.yaml` 的序列号和流配置，安装 `pyrealsense2`。使用该策略前，应在机器人上核对相机安装位姿及深度坐标系，并确认启用的是原始深度流。

```bash
unitree-realsense --visualizer-yaml ckpt/go2/proof_loco_steel_rssm/realsense.yaml
unitree-controller --mode real --net eth0 --ckpt ckpt/go2/proof_loco_steel_rssm



unitree-visualizer --mode real --robot go2 --net eth0 --camera --visualizer-yaml ckpt/go2/proof_loco_steel_rssm/realsense.yaml
```

将 `eth0` 换成连接 Go2 的网卡。采集进程的 `camera_name` 必须和 `policy.yaml` 中的 `source_params.camera_name` 一致。深度源启动后可通过正常状态机进入策略。相机断流或帧超过 `max_age` 时，controller 回到阻尼状态。

## 多窗口图像调试

在相机采集进程运行时另开终端。只查看 RGB 和滤波前后的深度图时无需启动 Controller。

```bash
unitree-visualizer --mode real --robot go2 --net eth0 --camera \
  --visualizer-yaml ckpt/go2/proof_loco_steel_rssm/realsense.yaml
```

[realsense.yaml](realsense.yaml) 配置了 RGB、滤波前深度、滤波后深度和 Policy depth 四个窗口。运行策略后，Policy depth 从 `steel_rssm_encoder` 读取实际送入 Encoder 的当前帧（44 × 23）。参见 [窗口操作和自定义配置](../proof_loco/README.md#多窗口图像调试)。

## 更换观测或数据源

- `policy.yaml` 的 `observations` 定义本体观测。独立的 `depth_observation` 定义深度观测类型、采样间隔（`history_interval_sec`，按策略步长取整）、视场、裁剪、滤波和归一化范围。修改观测布局后，需要让它与相应的 ONNX 输入一致。
- `depth_observation.params.source_class` 接受 `模块:类`，`source_params` 作为构造参数。自定义来源可以放在 checkpoint 中，例如 ROS 或厂商 SDK 的适配类。实现非阻塞的 `read()` 和 `close()`。每次 `read()` 返回 `RealSenseFrame` 或 `None`，使用 `depth` 传递二维米制光轴深度，使用 `timestamp_sec` 传递采集时间，同一帧保持相同时间戳。`depth_intrinsics` 可提供 `(fx, fy, cx, cy)`，省略时按目标视场和源图尺寸估算。若提供 `published_at`，应使用 controller 所在机器的单调时钟。
- 自定义仿真深度相机可继承 `unitree_deploy.runtime.simulation.sensors.depth_camera.MujocoDepthSensor`，并在传感器 YAML 中将 `sensor_class` 指向子类，例如 `custom_sensor:CustomDepthSensor`。`params` 传给子类的构造方法。实现新类型时可继承 `unitree_deploy.runtime.simulation.sensors.base_sensor.MujocoSensor`，复用采样调度并实现 `configure_model(spec)`、`capture_and_publish(model, data, captured_at=...)` 和 `close()`。发布成功时返回 `True`，需要在下一轮重试时返回 `False`。
