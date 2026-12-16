# Revo2 Touch 三维力和接近觉

适用于 [宇树 brainco_hand_service](https://github.com/unitreerobotics/brainco_hand_service)
中 `stark-sdk.h` 定义的电容触觉版 `STARK_HARDWARE_TYPE_REVO2_TOUCH`（6）。
先查 Jetson 上的 `journalctl -b -u brainco_hand.service | grep hardware_type`。
Basic 无触觉，Pressure、Force3D、ArrayPressure 等型号需要各自的采集接口，
不能直接套用这个补丁。若已有程序发布下述格式，可直接用 Viser 订阅。

## 在 Jetson 上构建

把本目录复制到 Jetson 的 `~/revo2`。在官方服务的独立源码副本操作，沿用已安装的
Unitree SDK2 和官方编译依赖。补丁已在官方提交 `d71996b` 上验证，需要同时有
`unitree/idl/ros2/String_.hpp`、`stark_get_touch_status` 和 `stark_enable_touch_sensor`。

```bash
git clone https://github.com/unitreerobotics/brainco_hand_service.git ~/brainco_hand_tactile
cd ~/brainco_hand_tactile
git apply --check ~/revo2/service.patch && git apply ~/revo2/service.patch
cp ~/revo2/tactile.hpp include/
cmake -S . -B build
cmake --build build --target brainco_hand_server -j2
systemctl cat brainco_hand.service
```

编译不会替换运行中的服务。部署时先让手空载，停止上层指令源，确认服务启动时的默认开手动作有足够空间。
使用原服务的工作目录、动态库环境和有线网卡参数，将服务的可执行文件替换为新构建的
`bin/brainco_hand_server`，保留原版备份以便恢复。仅运行一份服务。
扩展在原串口线程的电机更新之后轮询触觉，目标频率 20 Hz。额外读取会占用串口时间，
部署后检查电机反馈频率和延迟。不要在闭环控制期间更换或重启服务。

## DDS 协议

Domain 0，每只手每次从串口读取五指的同一帧，用 `std_msgs::msg::dds_::String_` 发送 JSON。
左手使用 `rt/brainco/left/touch`，右手使用 `rt/brainco/right/touch`。这两个话题替代原来的
`/force3d`。电机 `/state` 和 `/cmd` 保持不变。数组顺序固定为拇、食、中、无名、小指。

```json
[
  {"status":256,"force3d":[0.3,-0.4,1.2],"proximity":[8123,0,0]},
  {"status":512,"force3d":[0,0,0],"proximity":[0,0,0]},
  {"status":768,"force3d":null,"proximity":[1024,0,0]},
  {"status":1028,"force3d":null,"proximity":null},
  {"status":1280,"force3d":[0,0,0],"proximity":[0,0,0]}
]
```

- `force3d` 是指腹局部坐标系的 [Fx, Fy, Fz]，单位 N。
  按 [BrainCo SDK 电容触觉计算](https://github.com/BrainCoTech/brainco-hand-sdk/blob/main/python/gui/capacitive_touch_panel.py)
  将法向力和切向力除以 100，角度由度转弧度。Fx = Ft cos(θ)，Fy = Ft sin(θ)，Fz = Fn。
  力值 0xffff 或非零切向力缺方向时仅力为 null，保留接近觉。
- `proximity` 保留 SDK 的 [self_proximity1, self_proximity2, mutual_proximity] 三个 uint32 字段。
  Revo2 Touch 每指只有第一路有效，后两路为 SDK 占位。第一路是电容变化原始值，未标定为距离。
  仿真无电容传感器模型，发送 null。
- `status` 为 SDK 原始 uint16。按 [Revo2 SDK 说明](https://github.com/BrainCoTech/brainco-hand-sdk/blob/main/python/revo2/revo2_touch.py)，
  高字节为采样序号，低字节 0x01 表示原始值错误，0x02 表示未更新或饱和，0x04 表示持续触发超时。
  低字节非零时该指两项读数均为 null，接触时也可能暂时出现这些标志。
  PC 端等待每指序号首次变化，并在 250 ms 未变化或 DDS 中断时隐藏相应读数。

## 在 PC 上只读验证

```bash
PYTHONPATH=src python -m unitree_deploy.cli.revo2 --net eno2 --check-g1 --check-touch --check-proximity
```

`TactileReader(side).read_touch()` 返回状态文本和最新帧。帧中 `forces` 和 `proximity` 都是
(5, 3) 数组，缺失值为 NaN，`status` 是 (5,)。只读力的程序可继续使用 `read()`。

显示位置取自 Mode 15 URDF 的 *_touch_link 指腹连杆。显示坐标假设局部 +X 朝指端、+Z 从指腹向外，
+Y 按右手系确定。传感器相对末节的安装旋转尚未实测，若方向不符需在
`robot_model/revo2.py` 的 _touch_site 中调整对应 site 的 xyaxes。力表保留传感器局部读数。
本视图用于观测，未做接触点估计、跨通道时间同步或力控制。
