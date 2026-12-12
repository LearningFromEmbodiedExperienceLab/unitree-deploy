import xml.etree.ElementTree as ET

import numpy as np

from unitree_deploy.robot_model.robot_config import ROBOT_MODEL_ROOT


def motor_torque_ranges(robot: str, joint_order: list[str]) -> np.ndarray:
    """Read the packaged motors' ctrlrange in DDS joint order without loading meshes."""
    xml = ET.parse(ROBOT_MODEL_ROOT / robot / f"{robot}.xml")
    motors = {motor.attrib["joint"]: motor for motor in xml.findall("actuator/motor")}
    return np.asarray([
        [float(bound) for bound in motors[joint].attrib["ctrlrange"].split()]
        for joint in joint_order
    ])


def clipped_pd_torque(target_q, target_dq, kp, kd, q, dq, tau_ff, ranges):
    torque = kp * (target_q - q) + kd * (target_dq - dq) + tau_ff
    return np.clip(torque, ranges[:, 0], ranges[:, 1])


class JointCommandSender:
    def configure_joint_commands(self, robot, joint_order):
        self.torque_ranges = motor_torque_ranges(robot, joint_order)
        self._send_command = self._send_explicit_torque if self.config.explicit_torque else self._send_motor_pd

    def send_joint_cmd(
        self,
        target_q: np.ndarray,
        kp: np.ndarray,
        kd: np.ndarray,
        *,
        enable: bool = True,
        target_dq: np.ndarray | None = None,
        tau_ff: np.ndarray | None = None,
    ) -> None:
        self._send_command(
            target_q, self.zero if target_dq is None else target_dq, kp, kd,
            self.zero if tau_ff is None else tau_ff, enable,
        )

    def _send_motor_pd(self, target_q, target_dq, kp, kd, tau_ff, enable):
        with self.lock:
            offset = kd * (target_dq - self.dq) + tau_ff
            position_term = kp * (target_q - self.q)
            limited = np.clip(position_term, self.torque_ranges[:, 0] - offset,
                              self.torque_ranges[:, 1] - offset)
            adjust = (kp != 0) & (limited != position_term)
            safe_q = np.array(target_q, dtype=np.float64, copy=True)
            safe_q[adjust] = self.q[adjust] + limited[adjust] / kp[adjust]
            # Velocity-controlled motors have no position term to adjust.
            adjust_dq = (kp == 0) & (kd != 0) & (limited != 0)
            if adjust_dq.any():
                target_dq = np.array(target_dq, dtype=np.float64, copy=True)
                target_dq[adjust_dq] += limited[adjust_dq] / kd[adjust_dq]
        self._write_joint_cmd(safe_q, target_dq, kp, kd, tau_ff, enable)

    def _send_explicit_torque(self, target_q, target_dq, kp, kd, tau_ff, enable):
        with self.lock:
            torque = clipped_pd_torque(
                target_q, target_dq, kp, kd, self.q, self.dq, tau_ff, self.torque_ranges,
            )
        self._write_joint_cmd(self.zero, self.zero, self.zero, self.zero, torque, enable)
