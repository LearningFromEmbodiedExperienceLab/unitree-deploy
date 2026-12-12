from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from unitree_deploy.config.defaults import (
    LOWSTATE_TOPIC,
    Z1_CONTROLLER_STATE_TOPIC,
    Z1_LOCAL_PORT,
    Z1_LOWCMD_TOPIC,
    Z1_LOWSTATE_TOPIC,
    Z1_ROBOT_IP,
    Z1_UDP_NAMESPACE,
    Z1_UDP_SERVICE_PATH,
)
from unitree_deploy.runtime.controllers.base_controller import BaseController
from unitree_deploy.utils.terminal_status import ComponentConsole
from unitree_deploy.utils.yaml_utils import load_yaml
from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import (
    LowState_ as GoLowState_,
    MotorCmds_,
    MotorStates_,
)


console = ComponentConsole("z1_controller", "magenta")


def log(message: str) -> None:
    console.log(message)


@dataclass(frozen=True)
class RuntimeConfig:
    mode: str
    net: str | None
    ckpt_dir: Path
    explicit_torque: bool = False


@dataclass(frozen=True)
class Z1ControlProfile:
    sdk_joint_order: list[str]
    sdk_to_obs: np.ndarray
    obs_to_sdk: np.ndarray
    default_q_obs: np.ndarray
    kp_fixed_stand: np.ndarray
    kd_fixed_stand: np.ndarray
    kp_impedance: np.ndarray
    kd_impedance: np.ndarray
    kd_damping: np.ndarray
    control_dt: float
    state_timeout: float
    state_machine: dict[str, Any]


def load_z1_profile(path: Path) -> Z1ControlProfile:
    config = load_yaml(path)
    joint_order = [str(name) for name in config["sdk_joint_order"]]
    identity = np.arange(len(joint_order), dtype=np.int64)
    return Z1ControlProfile(
        sdk_joint_order=joint_order,
        sdk_to_obs=identity,
        obs_to_sdk=identity,
        default_q_obs=np.asarray(config["default_qpos"], dtype=np.float64),
        kp_fixed_stand=np.asarray(config["kp_fixed_stand"], dtype=np.float64),
        kd_fixed_stand=np.asarray(config["kd_fixed_stand"], dtype=np.float64),
        kp_impedance=np.asarray(config["kp_impedance"], dtype=np.float64),
        kd_impedance=np.asarray(config["kd_impedance"], dtype=np.float64),
        kd_damping=np.asarray(config["kd_damping"], dtype=np.float64),
        control_dt=float(config["control_dt"]),
        state_timeout=float(config["state_timeout"]),
        state_machine=config["state_machine"],
    )


def z1_udp_service_command() -> list[str]:
    return [
        Z1_UDP_SERVICE_PATH,
        "--ns",
        Z1_UDP_NAMESPACE,
        "--ip",
        Z1_ROBOT_IP,
        "--localport",
        str(Z1_LOCAL_PORT),
    ]


class Z1Controller(BaseController):
    def __init__(self, config: RuntimeConfig) -> None:
        self.profile_path = config.ckpt_dir.expanduser().resolve() / "policy.yaml"
        self.profile = load_z1_profile(self.profile_path)
        super().__init__(config, "b2z1", self.profile.control_dt, target_dtype=np.float64)
        self.tau_est = np.zeros(self.num_joints, dtype=np.float64)
        self.temperature = np.zeros(self.num_joints, dtype=np.uint8)
        self.lost = np.zeros(self.num_joints, dtype=np.uint32)
        self.last_state_t = 0.0
        self.log = log
        self.bridge_process: subprocess.Popen | None = None

        self.low_cmd = MotorCmds_()
        self.low_cmd.cmds.extend(
            unitree_go_msg_dds__MotorCmd_() for _ in range(self.num_joints)
        )
        self.lowstate_sub = self.subscribe(Z1_LOWSTATE_TOPIC, MotorStates_, self.on_z1_state)
        self.lowcmd_pub = self.publisher(Z1_LOWCMD_TOPIC, MotorCmds_)
        self.base_state_sub = self.subscribe(LOWSTATE_TOPIC, GoLowState_, self.on_base_state)
        self.init_state_machine(self.profile.state_machine, Z1_CONTROLLER_STATE_TOPIC)

    @property
    def active_profile(self) -> Z1ControlProfile:
        return self.profile

    def start_udp_bridge(self) -> None:
        executable = Path(Z1_UDP_SERVICE_PATH)
        if not executable.is_file():
            raise FileNotFoundError(f"Z1 UDP service not found: {executable}")
        if not os.access(executable, os.X_OK):
            raise PermissionError(f"Z1 UDP service is not executable: {executable}")
        command = z1_udp_service_command()
        log(f"starting Z1 UDP bridge: {' '.join(command)}")
        self.bridge_process = subprocess.Popen(command)

    def on_z1_state(self, msg) -> None:
        if msg is None or len(msg.states) < self.num_joints:
            return
        states = msg.states[: self.num_joints]
        with self.lock:
            self.q[:] = [state.q for state in states]
            self.dq[:] = [state.dq for state in states]
            self.tau_est[:] = [state.tau_est for state in states]
            self.temperature[:] = [state.temperature for state in states]
            self.lost[:] = [state.lost for state in states]
            self.last_state_t = time.perf_counter()
            self.has_low_state = True

    def on_base_state(self, msg) -> None:
        with self.lock:
            self.remote.set(msg.wireless_remote)

    def state_ready(self, now: float | None = None) -> bool:
        if self.bridge_process is not None and self.bridge_process.poll() is not None:
            raise RuntimeError(f"Z1 UDP service exited with code {self.bridge_process.returncode}")
        now = time.perf_counter() if now is None else float(now)
        with self.lock:
            return (
                self.has_low_state
                and now - self.last_state_t <= self.profile.state_timeout
                and not np.any(self.lost)
            )

    def on_not_ready(self) -> None:
        if self.config.explicit_torque and self.has_low_state:
            self.send_joint_cmd(self.zero, self.zero, self.zero, enable=False)

    def _write_joint_cmd(self, target_q, target_dq, kp, kd, tau_ff, enable):
        for index, cmd in enumerate(self.low_cmd.cmds):
            cmd.mode = 1 if enable else 0
            cmd.q = float(target_q[index])
            cmd.dq = float(target_dq[index])
            cmd.tau = float(tau_ff[index])
            cmd.kp = float(kp[index])
            cmd.kd = float(kd[index])
        self.lowcmd_pub.Write(self.low_cmd)

    def spin(self) -> None:
        if self.config.mode == "real":
            self.start_udp_bridge()
        log(
            f"mode={self.config.mode} joints={self.num_joints} "
            f"topics: lowstate={Z1_LOWSTATE_TOPIC}, lowcmd={Z1_LOWCMD_TOPIC}"
        )
        log(f"profile={self.profile_path}")
        log("A: move to default pose, Start: impedance, X: damping")
        log("waiting for Z1 lowstate...")

        super().spin()

    def report_status(self, ready: bool) -> None:
        with self.lock:
            lost_count = int(np.count_nonzero(self.lost))
            max_tau = float(np.max(np.abs(self.tau_est)))
        console.status([
            ("state", self.state, "green" if ready else "yellow"),
            ("lowstate", "yes" if ready else "no", "green" if ready else "red"),
            ("lost", str(lost_count), "green" if lost_count == 0 else "red"),
            ("max_tau", f"{max_tau:.2f}", "white"),
        ])

    def close_resources(self) -> None:
        console.stop()
        if self.bridge_process is not None and self.bridge_process.poll() is None:
            self.bridge_process.terminate()
            try:
                self.bridge_process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self.bridge_process.kill()
                self.bridge_process.wait(timeout=2.0)
