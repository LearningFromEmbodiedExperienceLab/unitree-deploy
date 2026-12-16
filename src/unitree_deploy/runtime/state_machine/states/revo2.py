"""Hold a G1 pose while both Revo2 hands follow smooth position targets."""

import math
import time

import numpy as np

from .pose import ImpedanceState


class Revo2CycleState(ImpedanceState):
    state_type = "revo2_cycle"

    def __init__(self, name, config):
        super().__init__(name, {"kp": "fixed_stand", "kd": "fixed_stand", **config})
        self.cycles = config.get("cycles", 3)
        self.period = float(config.get("period", 4.0))
        self.speed = float(config.get("speed", 0.5))
        self.closed = np.asarray(config.get("closed", [0.45, 0.35, 0.65, 0.65, 0.65, 0.65]), dtype=float)
        if type(self.cycles) is not int or self.cycles < 1:
            raise ValueError(f"{name}: cycles must be a positive integer")
        if not math.isfinite(self.period) or self.period <= 0 or not 0 < self.speed <= 1:
            raise ValueError(f"{name}: expected period > 0 and speed in (0, 1]")
        if self.closed.shape != (6,) or not np.all((self.closed >= 0) & (self.closed <= 1)):
            raise ValueError(f"{name}: closed must contain six normalized positions")
        if not self.next_on_done():
            raise ValueError(f"{name}: a done transition is required")
        self.finished = False

    def can_enter(self, controller):
        if any(hand.positions() is None for hand in controller.revo2_hands):
            controller.log("Revo2 cycle unavailable: missing or stale hand feedback")
            return False
        return True

    def on_enter(self, controller):
        super().on_enter(controller)
        self.start = [hand.positions() for hand in controller.revo2_hands]
        self.finished = False

    def step(self, controller):
        super().step(controller)
        hands = controller.revo2_hands
        if any(q is None for q in self.start) or any(hand.positions() is None for hand in hands):
            controller.log("Revo2 feedback lost; stopping the hand cycle")
            return self.next_on_done()

        # state_enter_t is adjusted by the controller across simulation pauses.
        elapsed = max(0.0, time.perf_counter() - controller.state_enter_t)
        opening = self.period / 2
        phase = min(max(elapsed - opening, 0.0), self.period * self.cycles)
        initial = 0.5 * (1 + math.cos(math.pi * min(elapsed / opening, 1.0)))
        flexion = 0.5 * (1 - math.cos(math.tau * phase / self.period))
        for hand, start in zip(hands, self.start):
            target = initial * np.asarray(start) + flexion * self.closed
            if not hand.publish_target(target, self.speed):
                controller.log(f"{hand.side} Revo2 write failed; stopping the hand cycle")
                return self.next_on_done()
        self.finished = elapsed >= opening + self.period * self.cycles
        return self.next_on_done() if self.finished else None

    def on_exit(self, controller):
        # The serial service latches its last target. Cancel a partial close on
        # interruption using fresh positions only. Never guess a missing pose.
        if not self.finished:
            for hand in controller.revo2_hands:
                q = hand.positions()
                if q is not None:
                    hand.publish_target(q, self.speed)
