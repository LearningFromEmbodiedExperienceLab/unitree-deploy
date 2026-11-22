from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

import numpy as np

from unitree_deploy.config.defaults import DAMPING_STATE
from ..config import parse_transitions


class ControllerState(ABC):
    """State lifecycle: on_enter per entry, step each tick, transitions by button or done."""

    state_type = "base"

    def __init__(self, name: str, config: Mapping[str, Any]) -> None:
        self.name = name
        self.reset_policy_on_enter = bool(config.get("reset_policy", True))
        self.transitions = parse_transitions(config.get("transitions", {}), name)

    def on_enter(self, controller) -> None:
        """Optional setup when entering the state."""

    def can_enter(self, controller) -> bool:
        return True

    @abstractmethod
    def step(self, controller) -> str | None:
        """Run one control tick; return a next state name or None to stay."""
        raise NotImplementedError

    def next_for_button(self, button: str) -> str | None:
        return self.transitions.get(button)

    def next_on_done(self) -> str | None:
        return self.transitions.get("done")

    @staticmethod
    def compute_policy_target(controller, policy, context) -> np.ndarray:
        target = policy.compute_target_q(context)
        controller.last_policy_command[:] = context.command
        for spec, term in zip(policy.config.get("observations", ()), policy.observation.observations):
            if spec["type"] == "command":
                controller.last_command_input = term.buffer[-1].astype(np.float32)
                break
        return target

    def on_motion_unavailable(self, controller, exc) -> str:
        controller.log(f"{exc}; returning to damping")
        return self.next_for_button("X") or DAMPING_STATE
