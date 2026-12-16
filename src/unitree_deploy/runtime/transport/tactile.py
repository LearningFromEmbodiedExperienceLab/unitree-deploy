"""Read-only extension to brainco_hand_service: five sensor-local XYZ forces in N."""

import json
from time import monotonic

import numpy as np
from unitree_sdk2py.core.channel import ChannelSubscriber
from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_

from unitree_deploy.robot_model.revo2 import DIGITS


def decode_forces(payload: str) -> np.ndarray:
    rows = json.loads(payload)
    if not isinstance(rows, list) or len(rows) != len(DIGITS):
        raise ValueError("Expected five force vectors")
    result = np.full((len(DIGITS), 3), np.nan)
    for i, row in enumerate(rows):
        if row is None:  # A failed sensor is not a zero force.
            continue
        if not isinstance(row, list) or len(row) != 3 or any(type(v) not in (int, float) for v in row):
            raise ValueError("Expected numeric [Fx, Fy, Fz] or null")
        result[i] = row
        if not np.isfinite(result[i]).all() or np.abs(result[i]).max() > 1000:
            raise ValueError("Force outside sensor range")
    return result


class TactileReader:
    def __init__(self, side: str):
        self._latest = None
        self._subscriber = ChannelSubscriber(f"rt/brainco/{side}/force3d", String_)
        self._subscriber.Init(self._receive)

    def _receive(self, msg):
        try:
            forces = decode_forces(msg.data)
        except (ValueError, OverflowError, RecursionError):
            forces = None
        self._latest = (monotonic(), forces)

    def read(self):
        sample = self._latest
        if sample is None:
            return "Waiting for DDS", None
        timestamp, forces = sample
        if monotonic() - timestamp > 0.25:
            return "Stale", None
        if forces is None:
            return "Invalid frame", None
        return "DDS live", forces

    def close(self):
        self._subscriber.Close()
