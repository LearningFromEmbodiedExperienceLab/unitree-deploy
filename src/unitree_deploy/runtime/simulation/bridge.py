import math
import signal
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from unitree_deploy.config.defaults import (
    ACC_SENSOR_NAMES,
    BAND_CLEARANCE,
    BAND_DAMPING,
    BAND_MAX_FORCE,
    BAND_MAX_Z,
    BAND_MIN_Z,
    BAND_STEP,
    BAND_STIFFNESS,
    BASE_HEIGHT,
    BASE_QUAT,
    CONTROLLER_STATE_TOPIC,
    GYRO_SENSOR_NAMES,
    HG_MODE_MACHINE,
    HG_MODE_PR,
    ODOM_TOPIC,
    RENDER_HZ,
    SIM_HZ,
    SIM_PAUSE_TOPIC,
    SIM_SPEED_TOPIC,
    SIM_REMOTE_BUTTON_KEYS,
    STATE_HZ,
    Z1_CONTROLLER_STATE_TOPIC,
    Z1_LOWCMD_TOPIC,
    Z1_LOWSTATE_TOPIC,
)
from unitree_deploy.robot_model.revo2 import BODY_MOTORS, SIDES
from unitree_deploy.robot_model.robot_config import RobotModel
from unitree_deploy.runtime.timing import LoopTimer
from unitree_deploy.utils.import_utils import import_symbol
from unitree_deploy.utils.yaml_utils import load_yaml
from .keyboard import KeyboardState, STICK_KEYS
from .revo2 import SimHand
from unitree_sdk2py.core.channel import (
    ChannelPublisher,
    ChannelSubscriber,
)
from unitree_sdk2py.idl.default import (
    unitree_go_msg_dds__MotorState_,
    unitree_go_msg_dds__SportModeState_,
)
from unitree_sdk2py.idl.unitree_go.msg.dds_ import (
    MotorCmds_,
    MotorStates_,
    SportModeState_,
)
from unitree_sdk2py.utils.crc import CRC
from unitree_deploy.runtime.transport.dds import resolve_low_level_dds
from unitree_deploy.utils.terminal_status import ComponentConsole
from unitree_deploy.utils.viewer_backend import create_viewer_backend
from unitree_deploy.visualization.policy_debug_viz import (
    PolicyDebugViz,
    POLICY_DEBUG_VIZ_TOPIC,
    load_velocity_viz_config,
)
from unitree_deploy.visualization.video import VideoConfig
from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_


console = ComponentConsole("sim_bridge", "cyan")


def log(message: str) -> None:
    console.log(message)


def status(fields) -> None:
    console.status(fields)


@dataclass(frozen=True)
class RuntimeConfig:
    robot: RobotModel
    net: str
    viewer: str
    band_sites: tuple[str, ...]
    band_enabled: bool
    video: VideoConfig | None = None
    sensors: tuple[Path, ...] = ()


def quat_to_rpy(q: np.ndarray) -> list[float]:
    w, x, y, z = [float(v) for v in q]
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return [roll, pitch, yaw]


class SimBridge:
    """MuJoCo <-> Unitree DDS bridge used for sim2sim validation.

    Data flow:
      LowCmd/MotorCmds -> MuJoCo PD control -> physics step
      -> LowState/MotorStates/Odom DDS topics
      keyboard -> wireless_remote bytes and optional suspension-band controls
    """

    def __init__(self, config: RuntimeConfig):
        self.config = config
        self.alive = True
        self.base_command_received = False
        self.z1_command_received = False
        self.simulation_paused = True
        self.simulation_speed = 1.0
        self.tick = 1
        self.mode_machine = 15 if config.robot.name == "g1_revo2" else HG_MODE_MACHINE
        self.mode_pr = HG_MODE_PR
        self.dds = resolve_low_level_dds(self.config.robot.name)
        self.keyboard = KeyboardState(listen=config.viewer != "none")
        self.lock = threading.Lock()
        self.cmd_lock = threading.Lock()

        self.sensors = []
        spec = mujoco.MjSpec.from_file(str(config.robot.xml_path))
        for path in config.sensors:
            sensor_path = path.expanduser().resolve()
            sensor_config = load_yaml(sensor_path)
            sensor_class = import_symbol(sensor_config["sensor_class"], sensor_path.parent)
            sensor = sensor_class(**sensor_config.get("params", {}))
            sensor.configure_model(spec)
            self.sensors.append(sensor)
        # Only the controller adjusts PD targets using policy.yaml. Do not clamp MuJoCo output.
        revo2 = config.robot.name == "g1_revo2"
        # The last 12 actuators on the Touch model use native position servos.
        self.num_motor = BODY_MOTORS if revo2 else len(spec.actuators)
        for motor in spec.actuators[:self.num_motor]:
            motor.forcelimited = False
            motor.ctrllimited = False
            motor.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        self.model = spec.compile()
        self.model.opt.timestep = 1.0 / SIM_HZ
        self.data = mujoco.MjData(self.model)
        self.policy_debug_viz = PolicyDebugViz(
            self.model, self.data, velocity_config=load_velocity_viz_config(config.robot),
        )
        self.controller_state = "waiting"
        self.z1_controller_state = "waiting"
        # Viewer backend owns GUI/server lifecycle; the physics loop only calls sync().
        self.viewer_backend = None if config.viewer == "none" else create_viewer_backend(
            self.config.viewer,
            self.config.robot,
            self.model,
            self.data,
            sim_hz=SIM_HZ,
            render_hz=RENDER_HZ,
            log=log,
            policy_debug_viz=self.policy_debug_viz,
            video=config.video,
            simulation_speed=lambda: self.simulation_speed,
            controller_state=self.viewer_controller_state,
            scene_overlay=self.add_scene_overlays,
            image_overlays=self.sensor_images if self.sensors else None,
            set_sim_keyboard_enabled=self.keyboard.set_enabled,
        )
        self.hands = [SimHand(self.model, side) for side in SIDES] if revo2 else []
        self.motor_names = self.actuator_names()
        self.z1_motor_indices = np.asarray(
            [i for i, name in enumerate(self.motor_names) if name.startswith("z1_")],
            dtype=np.int64,
        )
        self.base_motor_indices = np.asarray(
            [i for i, name in enumerate(self.motor_names) if not name.startswith("z1_")],
            dtype=np.int64,
        )
        self.motor_joint_ids = self.actuator_joint_ids()
        self.model.jnt_actfrclimited[self.motor_joint_ids] = False
        self.motor_qposadr = self.model.jnt_qposadr[self.motor_joint_ids].astype(np.int64)
        self.motor_dofadr = self.model.jnt_dofadr[self.motor_joint_ids].astype(np.int64)

        self.initial_qpos = self.make_initial_qpos()
        self.initial_joint_qpos = self.initial_qpos[self.motor_qposadr].copy()
        self.reset_sim(print_log=False)

        self.target_q = self.initial_joint_qpos.copy()
        self.target_dq = np.zeros(self.num_motor, dtype=np.float64)
        self.kp = np.zeros(self.num_motor, dtype=np.float64)
        self.kd = np.zeros(self.num_motor, dtype=np.float64)
        self.tau_ff = np.zeros(self.num_motor, dtype=np.float64)
        self.ctrl = np.zeros(self.num_motor, dtype=np.float64)

        self.imu_gyro = self.sensor_slice(
            GYRO_SENSOR_NAMES,
            mujoco.mjtSensor.mjSENS_GYRO,
            label="IMU gyro",
            required=False,
        )
        self.imu_acc = self.sensor_slice(
            ACC_SENSOR_NAMES,
            mujoco.mjtSensor.mjSENS_ACCELEROMETER,
            label="IMU accelerometer",
            required=False,
        )
        # secondary imu is specially for G1
        self.secondary_imu_quat = None
        self.secondary_imu_gyro = None
        self.secondary_imu_acc = None
        if self.dds.secondary_imu_topic is not None:
            self.secondary_imu_quat = self.named_sensor_slice(
                "secondary_imu_quat",
                mujoco.mjtSensor.mjSENS_FRAMEQUAT,
                label="secondary IMU quaternion",
                min_dim=4,
            )
            self.secondary_imu_gyro = self.named_sensor_slice(
                "secondary_imu_gyro",
                mujoco.mjtSensor.mjSENS_GYRO,
                label="secondary IMU gyro",
                min_dim=3,
            )
            self.secondary_imu_acc = self.named_sensor_slice(
                "secondary_imu_acc",
                mujoco.mjtSensor.mjSENS_ACCELEROMETER,
                label="secondary IMU accelerometer",
                min_dim=3,
            )
        self.crc = CRC()

        self.band_site_ids = (
            self.site_ids(self.config.band_sites) if self.config.band_enabled else []
        )
        self.band_on = self.config.band_enabled and bool(self.band_site_ids)
        self.band_jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self.band_zero = np.zeros(3, dtype=np.float64)
        self.band_anchors = self.make_band_anchors()
        self.band_start_anchors = self.band_anchors.copy()
        self.band_z = float(np.mean(self.band_anchors[:, 2])) if self.band_on else 0.0
        self.band_start_z = self.band_z

        self.lowstate_pub = ChannelPublisher(self.dds.lowstate_topic, self.dds.lowstate_type)
        self.lowstate_pub.Init()
        self.simulation_pause_pub = ChannelPublisher(SIM_PAUSE_TOPIC, String_)
        self.simulation_pause_pub.Init()
        self.simulation_speed_pub = ChannelPublisher(SIM_SPEED_TOPIC, String_)
        self.simulation_speed_pub.Init()
        self.secondary_imu_pub = None
        if self.dds.secondary_imu_topic is not None and self.dds.secondary_imu_type is not None:
            self.secondary_imu_pub = ChannelPublisher(
                self.dds.secondary_imu_topic,
                self.dds.secondary_imu_type,
            )
            self.secondary_imu_pub.Init()
        self.odom_pub = ChannelPublisher(ODOM_TOPIC, SportModeState_)
        self.odom_pub.Init()
        self.lowcmd_sub = ChannelSubscriber(self.dds.lowcmd_topic, self.dds.lowcmd_type)
        self.lowcmd_sub.Init(self.on_lowcmd)
        self.controller_state_sub = ChannelSubscriber(CONTROLLER_STATE_TOPIC, String_)
        self.controller_state_sub.Init(lambda msg: setattr(self, "controller_state", msg.data), 1)
        self.z1_controller_state_sub = None
        self.z1_lowstate_pub = None
        self.z1_lowcmd_sub = None
        if self.z1_motor_indices.size:
            self.z1_controller_state_sub = ChannelSubscriber(Z1_CONTROLLER_STATE_TOPIC, String_)
            self.z1_controller_state_sub.Init(lambda msg: setattr(self, "z1_controller_state", msg.data), 1)
            self.z1_lowstate_pub = ChannelPublisher(Z1_LOWSTATE_TOPIC, MotorStates_)
            self.z1_lowstate_pub.Init()
            self.z1_lowcmd_sub = ChannelSubscriber(Z1_LOWCMD_TOPIC, MotorCmds_)
            self.z1_lowcmd_sub.Init(self.on_z1_lowcmd)

        self.policy_debug_viz_sub = ChannelSubscriber(POLICY_DEBUG_VIZ_TOPIC, String_)
        self.policy_debug_viz_sub.Init(lambda msg: self.policy_debug_viz.receive(msg.data), 1)

        self.state_thread = threading.Thread(target=self.publish_state_loop, daemon=False)

        self.keyboard.set_control_handler(self.handle_control_key)
        self.keyboard.start()

        signal.signal(signal.SIGINT, self.close)
        signal.signal(signal.SIGTERM, self.close)

    # ----- MuJoCo model lookup helpers -----

    def viewer_controller_state(self) -> str:
        if self.z1_motor_indices.size:
            return f"{self.controller_state} / Z1: {self.z1_controller_state}"
        return self.controller_state

    def actuator_names(self) -> list[str]:
        return [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or ""
            for i in range(self.num_motor)
        ]

    def actuator_joint_ids(self) -> np.ndarray:
        joint_ids = np.zeros(self.num_motor, dtype=np.int32)
        for i in range(self.num_motor):
            trn_type = int(self.model.actuator_trntype[i])
            if trn_type != int(mujoco.mjtTrn.mjTRN_JOINT):
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
                raise ValueError(f"actuator {name or i!r} must use joint transmission")
            joint_id = int(self.model.actuator_trnid[i, 0])
            joint_type = int(self.model.jnt_type[joint_id])
            if joint_type not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                joint_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
                raise ValueError(f"actuated joint {joint_name or joint_id!r} must be 1-DoF")
            joint_ids[i] = joint_id
        return joint_ids

    def make_initial_qpos(self) -> np.ndarray:
        home_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        if home_id < 0 and self.model.nkey == 1:
            home_id = 0
        if home_id >= 0:
            return self.model.key_qpos[home_id].copy()

        qpos = np.zeros(self.model.nq, dtype=np.float64)
        qpos[:7] = np.array([0.0, 0.0, BASE_HEIGHT, *BASE_QUAT], dtype=np.float64)
        return qpos

    def sensor_slice_by_id(self, sid: int, label: str, required: bool):
        adr = int(self.model.sensor_adr[sid])
        dim = int(self.model.sensor_dim[sid])
        if required and dim < 3:
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SENSOR, sid)
            raise ValueError(f"MuJoCo {label} sensor {name} must have dim >= 3")
        if dim < 3:
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SENSOR, sid)
            log(f"ignoring {label} sensor {name}: dim={dim} < 3")
            return None
        return adr, dim

    def sensor_slice(
        self,
        names: tuple[str, ...],
        sensor_type: mujoco.mjtSensor,
        label: str,
        required: bool,
    ):
        for name in names:
            sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
            if sid >= 0:
                return self.sensor_slice_by_id(int(sid), label, required)

        for sid in range(self.model.nsensor):
            if int(self.model.sensor_type[sid]) == int(sensor_type):
                return self.sensor_slice_by_id(int(sid), label, required)

        if required:
            raise ValueError(
                f"MuJoCo XML missing required {label} sensor; tried names: {', '.join(names)}"
            )
        log(f"MuJoCo XML has no {label} sensor; using fallback data")
        return None

    def named_sensor_slice(
        self,
        name: str,
        sensor_type: mujoco.mjtSensor,
        *,
        label: str,
        min_dim: int,
    ) -> tuple[int, int]:
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        if sid < 0:
            raise ValueError(f"MuJoCo XML missing required {label} sensor {name!r}")
        if int(self.model.sensor_type[sid]) != int(sensor_type):
            raise ValueError(f"MuJoCo {label} sensor {name!r} has the wrong sensor type")
        adr = int(self.model.sensor_adr[sid])
        dim = int(self.model.sensor_dim[sid])
        if dim < min_dim:
            raise ValueError(f"MuJoCo {label} sensor {name!r} has dim={dim}, expected >= {min_dim}")
        return adr, dim

    def site_ids(self, names: tuple[str, ...]) -> list[int]:
        site_ids = []
        missing = []
        for name in names:
            site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
            if site_id < 0:
                missing.append(name)
            else:
                site_ids.append(int(site_id))

        if missing:
            log(f"MuJoCo XML missing suspension band site(s), skipping: {', '.join(missing)}")
        if names and not site_ids:
            log("suspension bands disabled for this XML")
        return site_ids

    # ----- Reset and suspension-band setup -----

    def make_band_anchors(self) -> np.ndarray:
        if not self.band_site_ids:
            return np.zeros((0, 3), dtype=np.float64)

        anchors = np.zeros((len(self.band_site_ids), 3), dtype=np.float64)
        mujoco.mj_forward(self.model, self.data)
        for i, site_id in enumerate(self.band_site_ids):
            anchors[i] = self.data.site_xpos[site_id]
            anchors[i, 2] += BAND_CLEARANCE
        return anchors

    def reset_sim(self, print_log: bool = True) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.initial_qpos
        self.data.qvel[:] = 0.0
        self.model.actuator_biasprm[:self.num_motor, 1:3] = 0.0
        for hand in self.hands:
            hand.reset()
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        if hasattr(self, "target_q"):
            with self.cmd_lock:
                self.target_q[:] = self.initial_joint_qpos
                self.target_dq[:] = 0.0
                self.kp[:] = 0.0
                self.kd[:] = 0.0
                self.tau_ff[:] = 0.0
            if self.band_on:
                self.band_z = self.band_start_z
                self.band_anchors[:] = self.band_start_anchors

        if print_log:
            log("reset robot state to initial pose")

    # ----- DDS input: LowCmd from controller.py -----

    def update_motor_command(self, motor_index: int, cmd) -> None:
        if int(getattr(cmd, "mode", 1)) == 0:
            self.target_q[motor_index] = self.target_dq[motor_index] = 0.0
            self.kp[motor_index] = self.kd[motor_index] = self.tau_ff[motor_index] = 0.0
            return
        self.target_q[motor_index] = float(cmd.q)
        self.target_dq[motor_index] = float(cmd.dq)
        self.kp[motor_index] = float(cmd.kp)
        self.kd[motor_index] = float(cmd.kd)
        self.tau_ff[motor_index] = float(cmd.tau)

    def on_lowcmd(self, msg) -> None:
        if msg is None:
            return

        with self.cmd_lock:
            self.mode_machine = int(getattr(msg, "mode_machine", self.mode_machine))
            self.mode_pr = int(getattr(msg, "mode_pr", self.mode_pr))
            motor_count = min(self.base_motor_indices.size, len(msg.motor_cmd))
            for message_index in range(motor_count):
                motor_index = self.base_motor_indices[message_index]
                cmd = msg.motor_cmd[message_index]
                self.update_motor_command(motor_index, cmd)
            self.base_command_received = True

    def on_z1_lowcmd(self, msg) -> None:
        if msg is None:
            return

        with self.cmd_lock:
            motor_count = min(self.z1_motor_indices.size, len(msg.cmds))
            for message_index in range(motor_count):
                motor_index = self.z1_motor_indices[message_index]
                cmd = msg.cmds[message_index]
                self.update_motor_command(motor_index, cmd)
            self.z1_command_received = True

    # ----- Keyboard controls and virtual wireless remote -----

    def handle_control_key(self, key: str, *, repeat: bool = False) -> None:
        if key in ("=", "-"):
            if not repeat:
                speeds = (0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
                index = speeds.index(self.simulation_speed) + (1 if key == "=" else -1)
                self.simulation_speed = speeds[max(0, min(index, len(speeds) - 1))]
                log(f"simulation speed={self.simulation_speed:g}x")
        elif key == "space":
            if not repeat:
                self.toggle_simulation_pause()
        elif key == "up":
            self.move_band(BAND_STEP)
        elif key == "down":
            self.move_band(-BAND_STEP)
        elif key == "n":
            self.toggle_band()
        elif key == "r":
            with self.lock:
                self.reset_sim()
        elif self.policy_debug_viz is not None and not repeat and self.policy_debug_viz.handle_key(key):
            log(f"debug viz={'on' if self.policy_debug_viz.visible else 'off'}")
        elif key == "esc":
            self.close()

    def toggle_simulation_pause(self) -> None:
        self.simulation_paused = not self.simulation_paused
        state = "paused" if self.simulation_paused else "resumed"
        log(f"simulation {state} by space")

    def move_band(self, dz: float) -> None:
        if not self.band_on:
            return
        self.band_z = float(np.clip(self.band_z + dz, BAND_MIN_Z, BAND_MAX_Z))
        self.band_anchors[:, 2] = self.band_z
        log(f"band height -> {self.band_z:.3f} m")

    def toggle_band(self) -> None:
        if not self.band_site_ids:
            log("suspension bands unavailable")
            return
        with self.lock:
            self.band_on = not self.band_on
            if self.band_on:
                self.band_anchors[:] = self.make_band_anchors()
                self.band_anchors[:, 2] = self.band_z
                log(f"suspension bands restored at z={self.band_z:.3f} m")
            else:
                log("suspension bands released")

    def add_scene_overlays(self, scene: mujoco.MjvScene) -> None:
        self.add_band_to_scene(scene)
        debug_visible = self.policy_debug_viz.visible is not False
        for sensor in self.sensors:
            if not debug_visible:
                continue
            add_to_scene = getattr(sensor, "add_to_scene", None)
            if add_to_scene is not None:
                add_to_scene(self.model, self.data, scene)

    def sensor_images(self) -> list[np.ndarray]:
        images = []
        for sensor in self.sensors:
            image = getattr(sensor, "debug_image", None)
            if image is not None:
                images.append(image)
        return images

    def add_band_to_scene(self, scene: mujoco.MjvScene) -> None:
        with self.lock:
            if not self.band_on:
                return
            anchors = self.band_anchors.copy()
            sites = self.data.site_xpos[self.band_site_ids].copy()

        # The raised crossbar keeps the rig visible even when sites reach their targets.
        supports = anchors + [0., 0., .3]
        steel = np.array([.35, .4, .45, 1.], dtype=np.float32)
        orange = np.array([1., .6, .1, 1.], dtype=np.float32)
        segments = [(a, b, .018, steel) for a, b in zip(supports[:-1], supports[1:])]
        for site, anchor, support in zip(sites, anchors, supports):
            segments.extend(((anchor, support, .008, steel), (site, anchor, .006, orange)))
        for start, end, radius, color in segments:
            if scene.ngeom >= scene.maxgeom:
                return
            if np.linalg.norm(end - start) < 1e-6:
                continue
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3),
                               start, np.eye(3).reshape(9), color)
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, start, end)
            geom.category = mujoco.mjtCatBit.mjCAT_DECOR
            scene.ngeom += 1
        for anchor in anchors:
            if scene.ngeom >= scene.maxgeom:
                return
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, .018),
                               anchor, np.eye(3).reshape(9), orange)
            geom.category = mujoco.mjtCatBit.mjCAT_DECOR
            scene.ngeom += 1

    def remote_bytes(self) -> list[int]:
        remote = bytearray(40)
        keys = self.current_keys()
        stick_keys = keys & STICK_KEYS

        # Match Unitree wireless_remote layout consumed by controller.RemoteCommand.
        for offset, value in zip(
            (4, 8, 12, 20),
            (
                float("d" in stick_keys) - float("a" in stick_keys),
                float("e" in stick_keys) - float("q" in stick_keys),
                0.0,
                float("w" in stick_keys) - float("s" in stick_keys),
            ),
        ):
            struct.pack_into("<f", remote, offset, value)

        for key, (byte_i, bit_i) in SIM_REMOTE_BUTTON_KEYS.items():
            if key in keys:
                remote[byte_i] |= 1 << bit_i
        return list(remote)

    def current_keys(self) -> set[str]:
        return self.keyboard.active_keys()

    # ----- Physics step helpers -----

    def apply_band(self) -> None:
        if not self.band_on:
            return

        for site_id, anchor in zip(self.band_site_ids, self.band_anchors):
            pos = self.data.site_xpos[site_id]
            self.band_jacp[:] = 0.0
            mujoco.mj_jacSite(self.model, self.data, self.band_jacp, None, site_id)
            vel = self.band_jacp @ self.data.qvel
            force = BAND_STIFFNESS * (anchor - pos) - BAND_DAMPING * vel
            force = np.clip(force, -BAND_MAX_FORCE, BAND_MAX_FORCE)
            body_id = int(self.model.site_bodyid[site_id])
            mujoco.mj_applyFT(
                self.model,
                self.data,
                force,
                self.band_zero,
                pos,
                body_id,
                self.data.qfrc_applied,
            )

    def compute_ctrl(self) -> np.ndarray:
        with self.cmd_lock:
            self.model.actuator_biasprm[:self.num_motor, 1] = -self.kp
            self.model.actuator_biasprm[:self.num_motor, 2] = -self.kd
            self.ctrl[:] = self.kp * self.target_q + self.kd * self.target_dq + self.tau_ff
        return self.ctrl

    # ----- DDS output: simulated robot state -----

    def state_snapshot(self):
        with self.lock:
            qpos = self.data.qpos.copy()
            qvel = self.data.qvel.copy()
            ctrl = self.data.actuator_force[: self.num_motor].copy()
            sensordata = self.data.sensordata.copy()
            forces = [hand.contact_forces(self.model, self.data) for hand in self.hands]

        gyro = qvel[3:6]
        if self.imu_gyro is not None:
            adr, dim = self.imu_gyro
            if dim >= 3:
                gyro = sensordata[adr : adr + 3]
        acc = np.zeros(3, dtype=np.float64)
        if self.imu_acc is not None:
            acc_adr, dim = self.imu_acc
            if dim >= 3:
                acc = sensordata[acc_adr : acc_adr + 3]
        secondary_imu = None
        if self.secondary_imu_quat is not None:
            quat_adr, _ = self.secondary_imu_quat
            gyro_adr, _ = self.secondary_imu_gyro
            acc_adr, _ = self.secondary_imu_acc
            secondary_imu = (
                sensordata[quat_adr : quat_adr + 4],
                sensordata[gyro_adr : gyro_adr + 3],
                sensordata[acc_adr : acc_adr + 3],
            )
        return qpos, qvel, ctrl, gyro, acc, secondary_imu, forces

    @staticmethod
    def fill_imu_state(imu_state, quat, gyro, acc) -> None:
        imu_state.quaternion = quat.tolist()
        imu_state.gyroscope = gyro.tolist()
        imu_state.accelerometer = acc.tolist()
        if hasattr(imu_state, "rpy"):
            imu_state.rpy = quat_to_rpy(quat)

    @classmethod
    def fill_imu(cls, msg, quat, gyro, acc) -> None:
        cls.fill_imu_state(msg.imu_state, quat, gyro, acc)

    def make_lowstate(self, qpos, qvel, ctrl, gyro, acc):
        msg = self.dds.make_lowstate()
        if self.dds.has_mode_fields:
            msg.mode_pr = int(self.mode_pr)
            msg.mode_machine = int(self.mode_machine)
        msg.tick = int(self.tick)

        motor_count = min(self.base_motor_indices.size, len(msg.motor_state))
        for message_index in range(motor_count):
            motor_index = self.base_motor_indices[message_index]
            msg.motor_state[message_index].q = float(qpos[self.motor_qposadr[motor_index]])
            msg.motor_state[message_index].dq = float(qvel[self.motor_dofadr[motor_index]])
            msg.motor_state[message_index].tau_est = float(ctrl[motor_index])

        self.fill_imu(msg, qpos[3:7], gyro, acc)
        msg.wireless_remote = self.remote_bytes()
        msg.crc = self.crc.Crc(msg)

        self.tick += 1
        return msg

    def make_secondary_imu(self, quat, gyro, acc):
        if self.dds.make_secondary_imu is None:
            raise RuntimeError("secondary IMU is not supported by this robot")
        msg = self.dds.make_secondary_imu()
        self.fill_imu_state(msg, quat, gyro, acc)
        return msg

    def make_z1_lowstate(self, qpos, qvel, ctrl) -> MotorStates_:
        msg = MotorStates_()
        for motor_index in self.z1_motor_indices:
            state = unitree_go_msg_dds__MotorState_()
            state.mode = 1
            state.q = float(qpos[self.motor_qposadr[motor_index]])
            state.dq = float(qvel[self.motor_dofadr[motor_index]])
            state.tau_est = float(ctrl[motor_index])
            state.temperature = 0
            state.lost = 0
            msg.states.append(state)
        return msg

    def make_odom(self, qpos, qvel, gyro, acc) -> SportModeState_:
        msg = unitree_go_msg_dds__SportModeState_()
        msg.position = qpos[:3].tolist()
        msg.velocity = qvel[:3].tolist()
        self.fill_imu(msg, qpos[3:7], gyro, acc)
        return msg

    def publish_state_loop(self) -> None:
        timer = LoopTimer(1.0 / STATE_HZ)
        while self.alive:
            self.simulation_pause_pub.Write(String_("paused" if self.simulation_paused else "running"))
            self.simulation_speed_pub.Write(String_(str(self.simulation_speed)))
            qpos, qvel, ctrl, gyro, acc, secondary_imu, forces = self.state_snapshot()
            for hand, force in zip(self.hands, forces):
                hand.publish(qpos, qvel, force)
            self.lowstate_pub.Write(self.make_lowstate(qpos, qvel, ctrl, gyro, acc))
            if self.secondary_imu_pub is not None and secondary_imu is not None:
                self.secondary_imu_pub.Write(self.make_secondary_imu(*secondary_imu))
            if self.z1_lowstate_pub is not None:
                self.z1_lowstate_pub.Write(self.make_z1_lowstate(qpos, qvel, ctrl))
            self.odom_pub.Write(self.make_odom(qpos, qvel, gyro, acc))
            timer.sleep()

    # ----- Simulation loop and cleanup -----

    def simulate(self, sensors=()) -> None:
        timer = LoopTimer(1.0 / SIM_HZ)
        last_log = time.perf_counter()
        steps = 0

        while self.alive:
            paused = self.simulation_paused
            if not paused or sensors:
                with self.lock:
                    if not paused:
                        self.data.qfrc_applied[:] = 0.0
                        self.apply_band()
                        self.data.ctrl[:self.num_motor] = self.compute_ctrl()
                        for hand in self.hands:
                            hand.step(self.data, self.model.opt.timestep)
                        mujoco.mj_step(self.model, self.data)
                    for sensor in sensors:
                        sensor.update(self.model, self.data, paused=paused)

            if self.viewer_backend is not None and not self.viewer_backend.sync():
                self.alive = False
                break

            if not self.simulation_paused:
                steps += 1
            now = time.perf_counter()
            if now - last_log >= 1.0:
                if self.simulation_paused:
                    status(
                        [
                            ("state", "paused", "yellow"),
                            ("speed", f"{self.simulation_speed:g}x", "cyan"),
                            ("hint", "press space", "white"),
                            ("band", "on" if self.band_on else "off", "green" if self.band_on else "red"),
                        ]
                    )
                else:
                    command = self.policy_debug_viz.latest_command_input()
                    command_text = "--" if command is None else " ".join(f"{value:+.2f}" for value in command)
                    fields = [
                        ("state", "running", "green"),
                        ("speed", f"{self.simulation_speed:g}x", "cyan"),
                        ("t", f"{steps / SIM_HZ:6.2f}s", "cyan"),
                        ("height", f"{self.data.qpos[2]:.3f}m", "magenta"),
                        ("cmd", command_text, "white"),
                        (
                            "base_cmd",
                            "yes" if self.base_command_received else "no",
                            "green" if self.base_command_received else "yellow",
                        ),
                    ]
                    if self.z1_motor_indices.size:
                        fields.append(
                            (
                                "z1_cmd",
                                "yes" if self.z1_command_received else "no",
                                "green" if self.z1_command_received else "yellow",
                            )
                        )
                    fields.append(
                        (
                            "band",
                            "on" if self.band_on else "off",
                            "green" if self.band_on else "red",
                        )
                    )
                    status(fields)
                last_log = now
            timer.sleep(self.simulation_speed)

    def run(self) -> None:
        log(
            f"robot={self.config.robot.name} terrain={self.config.robot.terrain} "
            f"model={self.config.robot.xml_path}"
        )
        log(
            f"dds={self.dds.type} "
            f"topics: lowcmd={self.dds.lowcmd_topic}, lowstate={self.dds.lowstate_topic}, "
            f"secondary_imu={self.dds.secondary_imu_topic or 'none'}, odom={ODOM_TOPIC}"
        )
        log(
            f"actuators: base={self.base_motor_indices.size}, "
            f"z1={self.z1_motor_indices.size}, hands={self.model.nu - self.num_motor}"
        )
        if self.z1_motor_indices.size:
            log(f"z1 topics: lowcmd={Z1_LOWCMD_TOPIC}, lowstate={Z1_LOWSTATE_TOPIC}")
        log(f"sim={SIM_HZ}Hz state_pub={STATE_HZ}Hz viewer={self.config.viewer}")
        if self.viewer_backend is not None:
            log('simulation starts paused; press "space" to continue')
            log("simulation speed keys: = faster, - slower (0.5x, 1x, 2x, 3x, 4x, 5x, 6x, 7x, 8x)")
        if self.band_on:
            log(f"suspension bands enabled at z={self.band_z:.3f} m")

        self.state_thread.start()
        # Blocks until the selected viewer or simulation loop exits.
        if self.viewer_backend is None:
            self.simulate(self.sensors)
        else:
            self.viewer_backend.run(lambda: self.simulate(self.sensors))

    def close(self, *_args) -> None:
        if self.alive:
            log("shutting down...")
        self.alive = False
        console.stop()
        self.keyboard.stop()

        if self.state_thread.is_alive() and threading.current_thread() is not self.state_thread:
            self.state_thread.join(timeout=1.0)

    def cleanup(self) -> None:
        self.alive = False
        for hand in self.hands:
            hand.close()
        for sensor in self.sensors:
            sensor.close()
        for obj in (
            self.lowcmd_sub,
            self.controller_state_sub,
            self.z1_controller_state_sub,
            self.lowstate_pub,
            self.simulation_pause_pub,
            self.simulation_speed_pub,
            self.secondary_imu_pub,
            self.odom_pub,
            self.policy_debug_viz_sub,
            self.z1_lowcmd_sub,
            self.z1_lowstate_pub,
        ):
            if obj is None:
                continue
            try:
                obj.Close()
            except Exception:
                pass
