"""Independent simulated Revo2 position servos and fingertip contact feedback."""

import json
import threading

import mujoco
import numpy as np
from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorState_
from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_

from unitree_deploy.robot_model.revo2 import DIGITS, HandKinematics, motor_names
from unitree_deploy.runtime.transport.tactile import touch_topic


class SimHand:
    def __init__(self, model, side):
        self.kinematics = HandKinematics(model, side)
        self.actuators = np.array([model.actuator(n.removesuffix("_joint")).id for n in motor_names(side)])
        self.speed = model.actuator_user[self.actuators, 0]
        self.sites = [model.site(f"{side}_{digit}_touch").id for digit in DIGITS]
        self.pads = {model.site_bodyid[site]: i for i, site in enumerate(self.sites)}
        self.lock = threading.Lock()
        self.touch_seq = 0
        self.reset()

        prefix = f"rt/brainco/{side}"
        self.state_pub = ChannelPublisher(f"{prefix}/state", MotorStates_)
        self.state_pub.Init()
        self.touch_pub = ChannelPublisher(touch_topic(side), String_)
        self.touch_pub.Init()
        self.cmd_sub = ChannelSubscriber(f"{prefix}/cmd", MotorCmds_)
        self.cmd_sub.Init(self.on_command)

    def reset(self):
        with self.lock:
            self.target = np.zeros(len(self.actuators))
            self.rate = np.zeros(len(self.actuators))

    def on_command(self, msg):
        if len(msg.cmds) != len(self.actuators):
            return
        values = np.array([(motor.q, motor.dq) for motor in msg.cmds])
        if not np.all((0 <= values) & (values <= 1)):
            return
        with self.lock:
            self.target = values[:, 0] * self.kinematics.limits
            self.rate = values[:, 1] * self.speed

    def step(self, data, dt):
        current = data.ctrl[self.actuators]
        with self.lock:
            step = self.rate * dt
            data.ctrl[self.actuators] = current + np.clip(self.target - current, -step, step)

    def contact_forces(self, model, data):
        # mj_contactForce gives the wrench on geom2 in contact coordinates.
        # Report force exerted BY the pad, so compression reads positive Z.
        forces = np.zeros((len(DIGITS), 3))
        wrench = np.empty(6)
        for i, contact in enumerate(data.contact):
            if contact.efc_address < 0:
                continue
            for geom, sign in ((contact.geom1, 1), (contact.geom2, -1)):
                digit = self.pads.get(model.geom_bodyid[geom])
                if digit is None:
                    continue
                mujoco.mj_contactForce(model, data, i, wrench)
                world = contact.frame.reshape(3, 3).T @ wrench[:3]
                forces[digit] += sign * (data.site_xmat[self.sites[digit]].reshape(3, 3).T @ world)
        return forces

    def publish(self, qpos, qvel, forces):
        k = self.kinematics
        msg = MotorStates_()
        for q, dq in zip(np.clip(qpos[k.qpos] / k.limits, 0, 1), qvel[k.dofs] / self.speed):
            state = unitree_go_msg_dds__MotorState_()
            state.q = float(q)
            state.dq = float(dq)
            msg.states.append(state)
        self.state_pub.Write(msg)
        # MuJoCo provides contact forces but no calibrated capacitance model.
        self.touch_seq = (self.touch_seq + 1) & 0xff
        rows = [{"force3d": f, "proximity": None, "status": self.touch_seq << 8} for f in forces.tolist()]
        self.touch_pub.Write(String_(json.dumps(rows, allow_nan=False)))

    def close(self):
        self.cmd_sub.Close()
        self.state_pub.Close()
        self.touch_pub.Close()
