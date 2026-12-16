# Revo2 Touch 三维力数据源

适用于 [宇树 brainco_hand_service](https://github.com/unitreerobotics/brainco_hand_service)
中 `stark-sdk.h` 定义的电容触觉版 `STARK_HARDWARE_TYPE_REVO2_TOUCH`（6）。
先查 Jetson 上的 `journalctl -b -u brainco_hand.service | grep hardware_type`。
Basic 无触觉，Pressure、Force3D、ArrayPressure 等型号需要各自的采集接口，
不能直接套用这个补丁。若已有程序发布下述格式，可直接用 Viser 订阅。

## 在 Jetson 上构建

把本目录复制到 Jetson 的 `~/revo2`。在官方服务的独立源码副本操作，沿用已安装的
Unitree SDK2 和官方编译依赖。补丁针对官方 main 分支，需要同时有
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

Domain 0，`rt/brainco/left/force3d` 和 `rt/brainco/right/force3d`，
类型 `std_msgs::msg::dds_::String_`。每条 data 是包含五个元素的 JSON 数组，
依次为拇、食、中、无名、小指。每个元素为传感器局部三维力 [Fx,Fy,Fz]（N），
无效指尖填 null。示例：

```json
[[0.3,-0.4,1.2],[0,0,0],null,[0,0,0],[0,0,0]]
```

按 [BrainCo SDK 的电容触觉计算](https://github.com/BrainCoTech/brainco-hand-sdk/blob/main/python/gui/capacitive_touch_panel.py)
将法向力和切向力除以 100 转成牛顿，角度由度转弧度。
Fx = Ft cos(θ)，Fy = Ft sin(θ)，Fz = Fn。保守地将状态低字节非零、
力值为 0xffff 或非零切向力缺方向的读数记为无效。部分固件接触变化时可能短暂报错。

显示位置取自 Mode 15 URDF 的 *_touch_link 指腹连杆。显示坐标假设局部 +X 朝指端、+Z 从指腹向外，
+Y 按右手系确定。传感器相对末节的安装旋转尚未实测，若方向不符需在
`robot_model/revo2.py` 的 _touch_site 中调整对应 site 的 xyaxes。力表保留传感器局部读数。
本视图用于观测，未做接触点估计、跨通道时间同步或力控制。
