"""Five Revo2 fingertips in one DDS sample, ordered from thumb to pinky."""

from dataclasses import dataclass
import json
from time import monotonic

import numpy as np
from unitree_sdk2py.core.channel import ChannelSubscriber
from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_

from unitree_deploy.robot_model.revo2 import DIGITS, SIDES

STALE_SECONDS = 0.25


def touch_topic(side: str) -> str:
    if side not in SIDES:
        raise ValueError(f"Invalid Revo2 side: {side}")
    return f"rt/brainco/{side}/touch"


@dataclass(frozen=True)
class TouchFrame:
    forces: np.ndarray     # (5, 3), local Fx, Fy, Fz in N
    proximity: np.ndarray  # (5, 3), raw self1, self2, mutual (NaN if unavailable)
    status: np.ndarray     # (5,), SDK status words


def decode_touch(payload: str) -> TouchFrame:
    rows = json.loads(payload)
    if not isinstance(rows, list) or len(rows) != len(DIGITS):
        raise ValueError("Expected five fingertip samples")
    forces = np.full((len(DIGITS), 3), np.nan)
    proximity = np.full_like(forces, np.nan)
    status = np.empty(len(DIGITS), dtype=np.uint16)
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or not {"status", "force3d", "proximity"} <= row.keys():
            raise ValueError("Missing fingertip fields")
        code = row["status"]
        if type(code) is not int or not 0 <= code <= 0xffff:
            raise ValueError("Expected uint16 status")
        status[i] = code
        if code & 0xff:
            continue
        force = row["force3d"]
        if force is not None:
            if not isinstance(force, list) or len(force) != 3 or any(
                type(v) not in (int, float) or not -1000 <= v <= 1000 for v in force
            ):
                raise ValueError("Expected finite [Fx, Fy, Fz] or null")
            forces[i] = force
        raw = row["proximity"]
        if raw is not None:
            if not isinstance(raw, list) or len(raw) != 3 or any(
                type(v) is not int or not 0 <= v <= 0xffffffff for v in raw
            ):
                raise ValueError("Expected three uint32 proximity readings or null")
            proximity[i] = raw
    return TouchFrame(forces, proximity, status)


class TactileReader:
    def __init__(self, side: str):
        self._latest = None
        self._sequence = None
        self._advanced = np.full(len(DIGITS), -np.inf)
        self._subscriber = ChannelSubscriber(touch_topic(side), String_)
        self._subscriber.Init(self._receive)

    def _receive(self, msg):
        now = monotonic()
        try:
            frame = decode_touch(msg.data)
        except (ValueError, OverflowError, RecursionError):
            self._latest = (now, "Invalid frame", None)
            return
        # The service can republish frozen sensor registers at a healthy DDS rate.
        # Require each high-byte counter to advance before trusting measurements.
        sequence = frame.status >> 8
        if self._sequence is not None:
            self._advanced[sequence != self._sequence] = now
        self._sequence = sequence
        stale = now - self._advanced > STALE_SECONDS
        status = "DDS live"
        if stale.any():
            frame.forces[stale] = np.nan
            frame.proximity[stale] = np.nan
            names = ", ".join(name for name, old in zip(DIGITS, stale) if old)
            status += f" · no new sample: {names}"
        self._latest = (now, status, frame)

    def read_touch(self) -> tuple[str, TouchFrame | None]:
        sample = self._latest
        if sample is None:
            return "Waiting for DDS", None
        timestamp, status, frame = sample
        if monotonic() - timestamp > STALE_SECONDS:
            return "Stale", None
        return status, frame

    def read(self):
        """Keep the force-only interface for existing callers."""
        status, frame = self.read_touch()
        return status, None if frame is None else frame.forces

    def close(self):
        self._subscriber.Close()
