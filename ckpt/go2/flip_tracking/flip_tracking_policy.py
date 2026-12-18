from unitree_deploy.obs.motion_tracking_obs import MotionCommandObservation
from unitree_deploy.policy.base_policy import BasePolicy
from unitree_deploy.policy.motion_tracking.clip import Any4HDMIMotionClip
from unitree_deploy.policy.wheel_legged_policy import WheelLeggedPolicy


class FlipTrackingPolicy(BasePolicy):
    """Play one flip per D-pad press and hold the initial pose between clips."""

    pelvis_index = 0  # The clip contains only the root body.

    def _load_observations(self) -> None:
        super()._load_observations()
        for term in self.observation.observations:
            if isinstance(term, MotionCommandObservation):
                term.policy = self

        # Load before entering the control loop so triggering a flip never waits for disk I/O.
        self.clips = {
            button: Any4HDMIMotionClip(
                self.policy_yaml_path.parent / path, self.action_joint_order,
                dt=self.policy_step_dt, future_steps=[],
            )
            for button, path in self.config["motion_buttons"].items()
        }
        self.initial_reference = self.clips["DPadUp"].sample(advance=False)
        self.initial_reference["joint_vel"].fill(0.0)
        self.clip = None

    def reset(self) -> None:
        super().reset()
        self.clip = None

    def _compute_observation(self, context):
        if self.clip is None:
            pressed = context.pressed_buttons & self.clips.keys()
            if len(pressed) == 1:
                self.clip = self.clips[pressed.pop()]
                self.clip.reset()

        frame = self.initial_reference
        if self.clip is not None:
            frame = self.clip.sample()
            if self.clip.finished:
                self.clip = None
        self.motion_reference = {name: frame[name][0] for name in ("joint_pos", "joint_vel")}
        return super()._compute_observation(context)

    def _compute_action_targets(self):
        self.target_q[:] = self.motion_reference["joint_pos"] + self.action_scaling * self.action
        return self.target_q


class WheeledFlipTrackingPolicy(WheelLeggedPolicy, FlipTrackingPolicy):
    """Use reference wheel velocities as offsets for the four wheel actions."""

    def _compute_action_targets(self):
        self.target_offset[:] = self.motion_reference["joint_pos"]
        self.target_offset[self.wheel_actions] = self.motion_reference["joint_vel"][self.wheel_actions]
        return super()._compute_action_targets()
