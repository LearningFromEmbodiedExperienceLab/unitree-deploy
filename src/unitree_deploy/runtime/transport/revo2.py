"""PC client for Unitree brainco_hand_service. Initialize DDS once in the caller."""

from collections.abc import Sequence
from time import monotonic

from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_


FINGERS = ("thumb", "thumb_aux", "index", "middle", "ring", "pinky")


def make_command(positions: Sequence[float], speed: float) -> MotorCmds_:
    if len(positions) != len(FINGERS) or not all(0 <= q <= 1 for q in positions):
        raise ValueError("Expected six normalized positions in [0, 1]")
    if not 0 < speed <= 1:
        raise ValueError("Speed must be in (0, 1]")
    msg = MotorCmds_()
    for q in positions:
        motor = unitree_go_msg_dds__MotorCmd_()
        motor.q = float(q)
        motor.dq = float(speed)
        msg.cmds.append(motor)
    return msg


class Revo2Hand:
    def __init__(self, side: str, *, writable: bool = False):
        if side not in ("left", "right"):
            raise ValueError("Expected left or right")
        self.side = side
        self._latest = None
        self._publisher = None
        prefix = f"rt/brainco/{side}"
        self._subscriber = ChannelSubscriber(f"{prefix}/state", MotorStates_)
        self._subscriber.Init(self._on_state)
        if writable:
            self._publisher = ChannelPublisher(f"{prefix}/cmd", MotorCmds_)
            self._publisher.Init()

    def _on_state(self, msg: MotorStates_) -> None:
        q = tuple(motor.q for motor in msg.states)
        if len(q) == len(FINGERS) and all(0 <= value <= 1 for value in q):
            self._latest = (monotonic(), q)
        else:
            self._latest = None

    def positions(self) -> tuple[float, ...] | None:
        sample = self._latest
        if sample is None or monotonic() - sample[0] > 0.25:
            return None
        return sample[1]

    def publish_target(self, positions: Sequence[float], speed: float) -> bool:
        """Stream without waiting for DDS discovery in the body control loop."""
        if self._publisher is None or self.positions() is None:
            return False
        return self._publisher.Write(make_command(positions, speed))

    def send(self, positions: Sequence[float], speed: float) -> None:
        if self._publisher is None:
            raise RuntimeError("Read-only Revo2 client")
        msg = make_command(positions, speed)
        if self.positions() is None:
            raise RuntimeError(f"{self.side}: missing, invalid or stale feedback")
        if not self._publisher.Write(msg, timeout=0.2):
            raise RuntimeError(f"{self.side}: no matching command reader or DDS write failed")

    def close(self) -> None:
        self._subscriber.Close()
        if self._publisher is not None:
            self._publisher.Close()
