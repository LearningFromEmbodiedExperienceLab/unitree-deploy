import time

import numpy as np
from unitree_deploy.config.defaults import (
    CONTROLLER_STATE_TOPIC,
    HG_MODE_MACHINE,
    HG_MODE_PR,
    ODOM_TOPIC,
    RUN_POLICY_STATE,
    SIM_PAUSE_TOPIC,
    SIM_SPEED_TOPIC,
    sim_key_for_button,
)
from unitree_deploy.obs.base_obs import ObservationContext
from unitree_deploy.robot_model.robot_config import DEFAULT_ROBOT, policy_torque_ranges
from unitree_deploy.visualization.policy_debug_viz import POLICY_DEBUG_VIZ_TOPIC, policy_debug_viz_packet
from unitree_deploy.utils.yaml_utils import load_yaml
from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_
from unitree_deploy.runtime.controllers.checkpoints import PolicyManager, RuntimeConfig
from unitree_deploy.runtime.controllers.base_controller import BaseController
from unitree_deploy.runtime.state_machine import (
    load_state_machine_config,
    resolve_state_machine_path,
)
from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
from unitree_sdk2py.utils.crc import CRC
from unitree_deploy.runtime.transport.dds import resolve_low_level_dds
from unitree_deploy.runtime.transport.revo2 import Revo2Hand
from unitree_deploy.utils.terminal_status import ComponentConsole


console = ComponentConsole("controller", "bright_blue")


def log(message: str) -> None:
    console.log(message)


def status(fields) -> None:
    console.status(fields)


class Controller(BaseController):
    """Real-time Unitree controller shared by sim and real deployment.

    Data flow:
      LowState -> policy joint order -> observation -> ONNX policy -> raw joint order -> LowCmd
    """

    def __init__(self, config: RuntimeConfig):
        self.log = log
        self.ckpt_dir = config.ckpt_dir.expanduser().resolve()
        self.policy_manager = PolicyManager.load(
            self.ckpt_dir, config.multi_ckpt, motion_path=config.motion_path, providers=config.providers,
        )
        if config.multi_ckpt is None:
            self.ckpt_dir = self.active_profile.policy_yaml_path.parent
        self.robot = config.robot or self.active_profile.policy.config.get("robot", DEFAULT_ROBOT)
        self.dds = resolve_low_level_dds(self.robot)

        self.lowcmd_topic = self.dds.lowcmd_topic
        self.lowstate_topic = self.dds.lowstate_topic
        self.profile_torque_ranges = {
            name: policy_torque_ranges(profile.policy.config, profile.sdk_joint_order)
            for name, profile in self.policy_manager.profiles.items()
        }
        super().__init__(
            config, self.profile_torque_ranges[self.active_profile_name],
            self.active_profile.policy.policy_step_dt, target_dtype=np.float32,
        )
        self.raw_command = self.active_profile.command_default.copy()
        self.mode_machine = HG_MODE_MACHINE
        self.mode_pr = HG_MODE_PR
        self.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.gyro = np.zeros(3, dtype=np.float64)
        self.torso_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.torso_gyro = np.zeros(3, dtype=np.float64)
        self.has_torso_imu = False
        self.base_pos_w = np.zeros(3)
        self.base_lin_vel_w = np.zeros(3)
        self.odom_received_at = None
        self.command = self.active_profile.command_default.copy()
        self.last_policy_command = self.active_profile.command_default.copy()
        self.last_command_input: np.ndarray | None = None
        self.step_pressed_buttons: frozenset[str] = frozenset()

        state_machine_base = config.multi_ckpt.parent if config.multi_ckpt else self.ckpt_dir
        self.state_machine_path = resolve_state_machine_path(state_machine_base, config.state_machine)
        state_machine_config = load_state_machine_config(self.state_machine_path)
        self.revo2_hands = []
        specs = state_machine_config["states"]
        if any(spec["type"] == "revo2_cycle" for spec in specs.values()):
            if self.robot not in ("g1_revo2", "g1revo2") or self.num_joints != 29:
                raise ValueError("revo2_cycle requires --robot g1_revo2 and a 29-joint G1 checkpoint")
            if specs[state_machine_config.get("initial", "damped")]["type"] == "revo2_cycle":
                raise ValueError("Enter revo2_cycle from a nominal pose, not at startup")
            self.revo2_hands = [Revo2Hand(side, writable=True) for side in ("left", "right")]
        if config.mode == "real":
            self.enter_debug_mode()
        self._init_dds()
        self.init_state_machine(state_machine_config, CONTROLLER_STATE_TOPIC)
        self.simulation_paused = config.mode == "sim"
        self.simulation_pause_started = time.perf_counter() if self.simulation_paused else None
        self.policy_debug_viz_pub = None
        self.motion_ghost_settings = {}
        if config.mode == "sim":
            if config.multi_ckpt is not None:
                self.motion_ghost_settings = load_yaml(config.multi_ckpt).get("motion_ghost") or {}
            self.policy_debug_viz_pub = self.publisher(POLICY_DEBUG_VIZ_TOPIC, String_)
            self.subscribe(SIM_PAUSE_TOPIC, String_, self.on_simulation_pause)
            self.subscribe(SIM_SPEED_TOPIC, String_, self.on_simulation_speed)

    def _init_dds(self) -> None:
        self.low_cmd = self.dds.make_lowcmd()
        self.crc = CRC()
        self.lowstate_sub = self.subscribe(self.lowstate_topic, self.dds.lowstate_type, self.on_lowstate)
        if any(profile.uses_secondary_imu for profile in self.policy_manager.profiles.values()):
            if self.dds.secondary_imu_topic is None or self.dds.secondary_imu_type is None:
                raise ValueError(f"robot {self.robot!r} does not provide a secondary torso IMU")
            self.subscribe(self.dds.secondary_imu_topic, self.dds.secondary_imu_type, self.on_secondary_imu)
        # Sim references need the entry position even when the actor does not use odometry.
        if self.config.mode == "sim" or any(
            getattr(profile.policy, "requires_odometry", False)
            for profile in self.policy_manager.profiles.values()
        ):
            from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

            self.subscribe(ODOM_TOPIC, SportModeState_, self.on_odometry)
        self.lowcmd_pub = self.publisher(self.lowcmd_topic, self.dds.lowcmd_type)

    @property
    def active_profile(self):
        return self.policy_manager.active

    @property
    def active_profile_name(self) -> str:
        return self.policy_manager.active_name

    @property
    def obs_joint_order(self):
        return self.active_profile.obs_joint_order

    def update_command_from_remote(self) -> None:
        profile = self.active_profile
        self.raw_command[:] = profile.command_default
        joystick_command = np.asarray(
            [self.remote.ly, -self.remote.lx, -self.remote.rx],
            dtype=np.float64,
        )
        copy_dim = min(self.raw_command.size, joystick_command.size)
        joystick_command = joystick_command[:copy_dim]
        command_min = profile.command_min[:copy_dim]
        command_max = profile.command_max[:copy_dim]
        neutral = np.clip(0.0, command_min, command_max)
        scale = np.where(joystick_command < 0.0, neutral - command_min, command_max - neutral)
        joystick_command = neutral + np.clip(joystick_command, -1.0, 1.0) * scale
        self.raw_command[:copy_dim] = joystick_command
        np.clip(self.raw_command, profile.command_min, profile.command_max, out=self.command)

    # ----- Real-robot setup -----

    def enter_debug_mode(self) -> None:
        log("real mode: releasing current motion mode...")
        msc = MotionSwitcherClient()
        msc.SetTimeout(5.0)
        msc.Init()

        _, result = msc.CheckMode()
        while result["name"]:
            msc.ReleaseMode()
            _, result = msc.CheckMode()
            time.sleep(1.0)
        log("real mode: motion mode released")

    # ----- DDS input and controller state snapshot -----

    def on_simulation_speed(self, msg) -> None:
        with self.lock:
            self.simulation_speed = float(msg.data)

    def on_simulation_pause(self, msg) -> None:
        paused = msg.data == "paused"
        with self.lock:
            if paused and not self.simulation_paused:
                self.simulation_pause_started = time.perf_counter()
            elif not paused and self.simulation_paused:
                self.state_enter_t += time.perf_counter() - self.simulation_pause_started
                self.simulation_pause_started = None
            self.simulation_paused = paused

    def on_lowstate(self, msg) -> None:
        with self.lock:
            self.mode_machine = int(getattr(msg, "mode_machine", HG_MODE_MACHINE))
            self.mode_pr = int(getattr(msg, "mode_pr", HG_MODE_PR))

            for i in range(self.num_joints):
                state = msg.motor_state[i]
                self.q[i] = float(state.q)
                self.dq[i] = float(state.dq)

            self.quat[:] = np.asarray(msg.imu_state.quaternion[:4], dtype=np.float64)
            self.gyro[:] = np.asarray(msg.imu_state.gyroscope[:3], dtype=np.float64)
            self.remote.set(msg.wireless_remote)
            self.update_command_from_remote()
            self.has_low_state = True

    def on_secondary_imu(self, msg) -> None:
        with self.lock:
            self.torso_quat[:] = np.asarray(msg.quaternion[:4], dtype=np.float64)
            self.torso_gyro[:] = np.asarray(msg.gyroscope[:3], dtype=np.float64)
            self.has_torso_imu = True

    def on_odometry(self, msg) -> None:
        # rt/odommodestate: pelvis position and linear velocity in the IMU world frame.
        with self.lock:
            self.base_pos_w[:] = msg.position[:3]
            self.base_lin_vel_w[:] = msg.velocity[:3]
            self.odom_received_at = time.perf_counter()

    def observation(self) -> ObservationContext:
        with self.lock:
            profile = self.active_profile
            # Integer indexing copies the joint snapshot into observation order.
            q = self.q[profile.sdk_to_obs]
            dq = self.dq[profile.sdk_to_obs]
            if profile.uses_secondary_imu:
                quat = self.torso_quat.copy()
                gyro = self.torso_gyro.copy()
            else:
                quat = self.quat.copy()
                gyro = self.gyro.copy()
            # Allow five policy steps of latency, with a 100 ms minimum window.
            odom_timeout = max(0.1, 5 * profile.policy.policy_step_dt)
            odom_fresh = (
                self.odom_received_at is not None
                and time.perf_counter() - self.odom_received_at < odom_timeout
            )
            return ObservationContext(
                q=q,
                dq=dq,
                quat=quat,
                gyro=gyro,
                command=self.command.copy(),
                base_pos_w=self.base_pos_w.copy() if odom_fresh else None,
                base_lin_vel_w=self.base_lin_vel_w.copy() if odom_fresh else None,
                pressed_buttons=getattr(self, "step_pressed_buttons", frozenset()),
            )

    # ----- State-machine controls -----

    def transition(self, state: str, *, force: bool = False) -> None:
        self.state_machine.transition(state, force=force)

    def on_state_transition(self) -> None:
        self.last_command_input = None
        if self.state_machine.current.reset_policy_on_enter:
            self.active_profile.policy.reset()

    def activate_policy(self, name: str) -> None:
        """A configured state may select a profile without manual switch restrictions."""
        if name != self.active_profile_name:
            self._activate(name)

    def _activate(self, name: str | None) -> None:
        with self.lock:
            manager = self.policy_manager
            profile = manager.switch_next() if name is None else manager.switch_to(name)
            self.torque_ranges = self.profile_torque_ranges[profile.name]
            self.update_command_from_remote()
        log(f"policy -> {profile.name} ({profile.policy_yaml_path})")

    def switch_to_policy(self, name: str | None) -> bool:
        switch = self.policy_manager.switch
        if name == self.active_profile_name:
            return False
        allowed = (self.policy_manager.switch_allowed(self.state) if name is None
                   else self.state in switch.only_when)
        if not allowed:
            states = ", ".join(sorted(switch.only_when))
            log(f"policy switch ignored in state={self.state}; allowed states: {states}")
            return False
        reason = getattr(self.active_profile.policy, "switch_block_reason", None)
        if reason:
            log(f"policy switch ignored while {reason}")
            return False
        self._activate(name)
        if switch.on_switch:
            self.transition(switch.on_switch, force=True)
        return True

    def switch_to_next_policy(self) -> bool:
        return self.switch_to_policy(None)

    def _switch_from_remote(self) -> bool:
        switch = self.policy_manager.switch
        if not switch.enabled:
            return False
        if not switch.buttons:
            return self.button_pressed(switch.button) and self.switch_to_next_policy()
        with self.lock:
            pressed = [button for button in switch.buttons if self.remote.button_pressed(button)]
            # Consume conflicting requests and let the state machine handle other buttons.
            if len(pressed) != 1 or self.remote.pressed_edges:
                return False
        return self.switch_to_policy(switch.buttons[pressed[0]])

    # ----- DDS output -----

    def _write_joint_cmd(self, target_q, target_dq, kp, kd, enable):
        if self.dds.has_mode_fields:
            with self.lock:
                self.low_cmd.mode_pr = int(self.mode_pr)
                self.low_cmd.mode_machine = int(self.mode_machine)

        # Clear all motors first so any joints outside num_joints stay disabled.
        for cmd in self.low_cmd.motor_cmd:
            cmd.mode = 0
            cmd.q = cmd.dq = cmd.tau = cmd.kp = cmd.kd = 0.0

        for i in range(self.num_joints):
            cmd = self.low_cmd.motor_cmd[i]
            cmd.mode = 1 if enable else 0
            cmd.q = float(target_q[i])
            cmd.dq = float(target_dq[i])
            cmd.kp = float(kp[i])
            cmd.kd = float(kd[i])

        self.low_cmd.crc = self.crc.Crc(self.low_cmd)
        self.lowcmd_pub.Write(self.low_cmd)

    # ----- State dispatch -----

    def step(self) -> None:
        policy = self.active_profile.policy
        set_timing = getattr(policy, "set_simulation_timing", None)
        with self.lock:
            paused = self.simulation_paused
            if set_timing is not None:
                speed = self.simulation_speed
        if set_timing is not None:
            set_timing(paused, speed)
        if not paused:
            self.last_command_input = None
            if not self._switch_from_remote():
                self.state_machine.step()
        if self.policy_debug_viz_pub is not None:
            policy = self.active_profile.policy if self.state_machine.current.state_type == "policy" else None
            self.policy_debug_viz_pub.Write(String_(policy_debug_viz_packet(
                policy, self.motion_ghost_settings, self.last_policy_command,
                command_input=self.last_command_input,
            )))

    # ----- Main loop and cleanup -----

    def spin(self) -> None:
        log(
            f"robot={self.robot} mode={self.config.mode} joints={self.num_joints} "
            f"dds={self.dds.type} "
            f"topics: lowstate={self.lowstate_topic}, lowcmd={self.lowcmd_topic}"
        )
        log(
            f"policy={self.active_profile_name} "
            f"imu={self.active_profile.imu_source or 'lowstate'} "
            f"available={','.join(self.policy_manager.profiles)}"
        )
        log(f"state_machine={self.state_machine_path or 'default'} initial={self.state_machine.initial}")
        switch = self.policy_manager.switch
        bindings = switch.buttons or {switch.button: "next policy"}
        if switch.enabled and self.config.mode != "sim":
            log("policy switches: " + ", ".join(
                f"{button} -> {name}" for button, name in bindings.items()
            ))
        if self.config.mode == "sim":
            switch_hint = "".join(
                f", {sim_key_for_button(button)} -> {name}"
                for button, name in bindings.items()
            ) if switch.enabled else ""
            toggle_hints = "".join(
                f", {sim_key_for_button(term.button)} -> {term.button} ({spec['type']})"
                for spec, term in zip(
                    self.active_profile.policy.config.get("observations", ()),
                    self.active_profile.policy.observation.observations,
                )
                if hasattr(term, "button")
            )
            log(
                f"sim keymap: {sim_key_for_button('A')} -> A, "
                f"{sim_key_for_button('Start')} -> Start, "
                f"{sim_key_for_button('X')} -> Damping{switch_hint}{toggle_hints}, R -> reset sim"
            )
        if self.revo2_hands:
            log("Revo2 hand control enabled; both hands require fresh DDS feedback")
        if self.state_machine_path is None:
            control_hint = "A: damping/policy -> default pose, Start: default pose -> run policy, X: damping"
            log(control_hint)
        log("waiting for lowstate...")

        super().spin()

    def state_ready(self) -> bool:
        with self.lock:
            return self.has_low_state and (not self.active_profile.uses_secondary_imu or self.has_torso_imu)

    def report_status(self, ready: bool) -> None:
        command = self.last_command_input
        command_text = "--" if command is None else " ".join(f"{value:+.2f}" for value in command)
        imu_ready = not self.active_profile.uses_secondary_imu or self.has_torso_imu
        imu = (self.active_profile.imu_source or "lowstate") if imu_ready else "waiting for torso"
        status([
            ("state", self.state, "green" if self.state == RUN_POLICY_STATE else "yellow"),
            ("policy", self.active_profile_name, "cyan"),
            ("cmd", command_text, "white"),
            ("lowstate", "yes" if self.has_low_state else "no", "green" if self.has_low_state else "red"),
            ("imu", imu, "green" if imu_ready else "red"),
        ])

    def close_resources(self) -> None:
        if self.revo2_hands:
            self.state_machine.current.on_exit(self)
            for hand in self.revo2_hands:
                hand.close()
        console.stop()
        for profile in self.policy_manager.profiles.values():
            profile.policy.close()
        if self.policy_debug_viz_pub is not None:
            self.policy_debug_viz_pub.Write(String_(policy_debug_viz_packet(None, self.motion_ghost_settings)))
            self.policy_debug_viz_pub.Close()
