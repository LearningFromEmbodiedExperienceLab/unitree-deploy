import numpy as np

from .base_policy import BasePolicy


class WheelLeggedPolicy(BasePolicy):
    """Route scaled actor outputs to leg positions and wheel velocities."""

    def _load_action_config(self) -> None:
        super()._load_action_config()
        wheels = self.config["velocity_joint_names"]
        self.wheel_actions = np.asarray([self.action_joint_order.index(name) for name in wheels], dtype=np.intp)
        self.wheel_joints = self.action_to_obs_indices[self.wheel_actions]
        self.leg_actions = np.asarray(
            [i for i, name in enumerate(self.action_joint_order) if name not in wheels], dtype=np.intp
        )
        self.leg_joints = self.action_to_obs_indices[self.leg_actions]
        self.target_offset = self.default_joint_pos_action.copy()
        self.target_offset[self.wheel_actions] = 0.0
        self.target_min, self.target_max = np.asarray(self.config["action_target_clip"], dtype=np.float32).T
        self.target_dq = np.zeros_like(self.target_q)

    def _compute_action_targets(self) -> np.ndarray:
        targets = self.target_offset + self.action_scaling * self.action
        np.clip(targets, self.target_min, self.target_max, out=targets)
        self.target_q[self.leg_joints] = targets[self.leg_actions]
        self.target_dq[self.wheel_joints] = targets[self.wheel_actions]
        return self.target_q
