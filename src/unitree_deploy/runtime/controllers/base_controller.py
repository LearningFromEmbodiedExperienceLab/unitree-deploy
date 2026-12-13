"""Shared control loop and joint buffers for Unitree DDS controllers."""

import signal
import threading
import time
from abc import ABC, abstractmethod

import numpy as np
from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_

from unitree_deploy.runtime.state_machine import ControllerStateMachine
from unitree_deploy.runtime.timing import LoopTimer
from unitree_deploy.runtime.transport.remote import RemoteCommand


class BaseController(ABC):
    """Subclasses supply the profile, state input and device-specific command writer."""

    def __init__(self, config, torque_ranges, control_dt, *, target_dtype):
        self.config = config
        self.control_dt = control_dt
        self.simulation_speed = 1.0
        self.lock = threading.Lock()
        self.alive = True
        self.cleanup_done = False
        self.has_low_state = False
        self.remote = RemoteCommand()
        self.sdk_joint_order = self.active_profile.sdk_joint_order
        self.num_joints = len(self.sdk_joint_order)
        self.torque_ranges = torque_ranges
        self.zero = np.zeros(self.num_joints, dtype=np.float64)
        self.q = self.zero.copy()
        self.dq = self.zero.copy()
        self.target_sdk = np.zeros(self.num_joints, dtype=target_dtype)
        self._subscriptions = []
        self.controller_state_pub = None

    @property
    @abstractmethod
    def active_profile(self):
        """Provide the joint layout before calling the base constructor."""

    @abstractmethod
    def _write_joint_cmd(self, target_q, target_dq, kp, kd, enable):
        """Serialize and send one command in SDK order."""

    def send_joint_cmd(
        self,
        target_q: np.ndarray,
        kp: np.ndarray,
        kd: np.ndarray,
        *,
        enable: bool = True,
        target_dq: np.ndarray | None = None,
    ) -> None:
        # Keep PD on the motor: DDS round trips and Python scheduling add feedback jitter.
        # Estimate torque only to bound the targets. See TODO.md for the C++ follow-up.
        if target_dq is None:
            target_dq = self.zero
        if self.torque_ranges is not None:
            with self.lock:
                torque = kp * (target_q - self.q) + kd * (target_dq - self.dq)
            delta_tau = np.clip(torque, *self.torque_ranges.T) - torque

            over_limit = delta_tau != 0
            adjust_position = over_limit & (kp != 0)
            adjust_velocity = over_limit & (kp == 0) & (kd != 0)

            if adjust_position.any():
                target_q = np.array(target_q, dtype=np.float64, copy=True)
                target_q[adjust_position] += delta_tau[adjust_position] / kp[adjust_position]

            if adjust_velocity.any():
                target_dq = np.array(target_dq, dtype=np.float64, copy=True)
                target_dq[adjust_velocity] += delta_tau[adjust_velocity] / kd[adjust_velocity]

        self._write_joint_cmd(target_q, target_dq, kp, kd, enable)

    def subscribe(self, topic, message_type, callback):
        subscriber = ChannelSubscriber(topic, message_type)
        subscriber.Init(callback, 1)
        self._subscriptions.append(subscriber)
        return subscriber

    @staticmethod
    def publisher(topic, message_type):
        publisher = ChannelPublisher(topic, message_type)
        publisher.Init()
        return publisher

    def init_state_machine(self, config, state_topic):
        if self.config.mode == "sim":
            self.controller_state_pub = self.publisher(state_topic, String_)
        self.state_machine = ControllerStateMachine(self, config)
        signal.signal(signal.SIGINT, self.close)
        signal.signal(signal.SIGTERM, self.close)

    def button_pressed(self, name: str) -> bool:
        with self.lock:
            return self.remote.button_pressed(name)

    def reorder_policy_to_sdk(self, value: np.ndarray) -> np.ndarray:
        # The next state seeds its entry filter from this target in SDK order.
        np.take(value, self.active_profile.obs_to_sdk, out=self.target_sdk)
        return self.target_sdk

    def on_state_transition(self) -> None:
        """Reset controller-specific state on entry."""

    @abstractmethod
    def state_ready(self) -> bool:
        """Check whether the latest state can be used for control."""

    def step(self) -> None:
        self.state_machine.step()

    def report_status(self, ready: bool) -> None:
        """Report controller health once per second."""

    def spin(self) -> None:
        timer = LoopTimer(self.control_dt)
        last_log = time.perf_counter()
        while self.alive:
            ready = self.state_ready()
            if ready:
                self.step()
            if self.controller_state_pub is not None:
                self.controller_state_pub.Write(String_(self.state))

            now = time.perf_counter()
            if now - last_log >= 1.0:
                self.report_status(ready)
                last_log = now
            timer.sleep(self.simulation_speed)

    def close(self, *_args) -> None:
        self.alive = False

    def cleanup(self) -> None:
        if self.cleanup_done:
            return
        self.cleanup_done = True
        self.alive = False
        for subscriber in self._subscriptions:
            subscriber.Close()
        self.lowcmd_pub.Close()
        if self.controller_state_pub is not None:
            self.controller_state_pub.Close()
        self.close_resources()

    def close_resources(self) -> None:
        """Release resources owned by this controller after DDS input stops."""
