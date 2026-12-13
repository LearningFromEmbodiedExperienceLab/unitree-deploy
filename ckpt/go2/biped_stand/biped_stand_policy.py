import numpy as np

from unitree_deploy.policy.base_policy import BasePolicy


class BipedStandPolicy(BasePolicy):
    """Restore the training-time free-leg transition for packed stand actors."""

    def _load_observations(self) -> None:
        super()._load_observations()
        self.stand_command = next(
            term for spec, term in zip(self.config["observations"], self.observation.observations)
            if spec["type"] == "stand_command"
        )
        self.stand_offset = np.asarray(self.config["stand_qpos_offset"], dtype=np.float32)
        self.progress_step = self.policy_step_dt / self.config["transition_time_s"]
        self.progress = 0.0

    def reset(self) -> None:
        super().reset()
        self.progress = 0.0

    @property
    def switch_block_reason(self) -> str | None:
        return "stand_command is active" if self.stand_command.buffer[-1, 0] else None

    def _compute_action_targets(self) -> np.ndarray:
        target = super()._compute_action_targets()
        command = float(self.stand_command.buffer[-1, 0])
        # ONNX adds the full offset and expects it in previous actions. Correct only
        # the motor target, using the progress from before this simulation step.
        target += (self.progress - command) * self.stand_offset
        self.progress += np.clip(command - self.progress, -self.progress_step, self.progress_step)
        return target
