from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


class ObservationUnavailable(RuntimeError):
    """A policy input is missing or too old to run inference."""


@dataclass(frozen=True)
class ObservationContext:
    """Control-step snapshot: joints in observation order, quaternion in wxyz order.

    Optional base position and linear velocity are measured in the world frame.
    """

    q: np.ndarray
    dq: np.ndarray
    quat: np.ndarray
    gyro: np.ndarray
    command: np.ndarray
    base_pos_w: np.ndarray | None = None
    base_lin_vel_w: np.ndarray | None = None
    pressed_buttons: frozenset[str] = frozenset()


def _normalize_quaternion(quat) -> np.ndarray:
    quat_array = np.asarray(quat, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(quat_array))
    return quat_array / norm


def _quat_to_body_gravity(quat) -> np.ndarray:
    # Equivalent to R(q).T @ [0, 0, -1], written directly to avoid building a matrix per step.
    w, x, y, z = _normalize_quaternion(quat)
    return np.array(
        [
            2.0 * (y * w - x * z),
            -2.0 * (y * z + x * w),
            2.0 * (x * x + y * y) - 1.0,
        ],
        dtype=np.float32,
    )


class ObservationBase(ABC):
    """Base class for one observation term with optional history stacking.

    Declare base_dim on fixed-size terms or pass it to super().__init__.
    History is stored internally in chronological order:
        buffer = [t-K+1, ..., t-1, t]
    The flattened output order can be changed per policy term with history_order.
    """

    base_dim: int

    def __init__(
        self,
        *,
        base_dim: int | None = None,
        history_len: int,
        history_order: str = "oldest_first",
        dtype=np.float32,
    ) -> None:
        if base_dim is not None:
            self.base_dim = int(base_dim)
        elif not hasattr(self, "base_dim"):
            raise TypeError(f"{type(self).__name__} must define base_dim")
        self.history_len = int(history_len)
        if history_order not in ("oldest_first", "newest_first"):
            raise ValueError("history_order must be 'oldest_first' or 'newest_first'")
        self.history_order = history_order
        self.dtype = np.dtype(dtype)
        self.buffer = np.zeros((self.history_len, self.base_dim), dtype=self.dtype)
        self._scale = 1.0
        self._clip_min = None
        self._clip_max = None

    @property
    def size(self) -> int:
        return self.base_dim * self.history_len

    def set_scale(self, scale) -> None:
        scale_array = np.asarray(scale, dtype=self.dtype).reshape(-1)
        if scale_array.size != 1:
            raise ValueError(f"scale must be a single float, got {scale_array.shape}")
        self._scale = float(scale_array[0])

    def set_clip(self, clip) -> None:
        clip_range = np.asarray(clip, dtype=self.dtype)
        if clip_range.shape == (2,):
            clip_min = clip_range[0]
            clip_max = clip_range[1]
        elif clip_range.shape == (self.base_dim, 2):
            clip_min = clip_range[:, 0]
            clip_max = clip_range[:, 1]
        else:
            raise ValueError(
                f"clip must have shape (2,) or ({self.base_dim}, 2), got {clip_range.shape}"
            )
        if np.any(clip_min > clip_max):
            raise ValueError("clip lower bounds must be <= upper bounds")
        self._clip_min = clip_min
        self._clip_max = clip_max

    def reset(self) -> None:
        self.buffer.fill(0.0)

    def close(self) -> None:
        """Release any sensor reader owned by this term."""

    def prime(self, context: ObservationContext) -> None:
        """Fill every history frame with the current processed observation."""
        self.buffer[:] = self._compute_processed_current_obs(context)

    def update(self, context: ObservationContext) -> None:
        self._append(self._compute_processed_current_obs(context))

    def _append(self, current: np.ndarray) -> None:
        if self.history_len > 1:
            self.buffer[:-1] = self.buffer[1:]
        self.buffer[-1] = current

    def hold_columns(self, columns, values: np.ndarray) -> None:
        """Freeze selected joints across history using already processed values."""
        self.buffer[:, columns] = values[columns]

    def ordered_buffer(self) -> np.ndarray:
        if self.history_order == "newest_first":
            return self.buffer[::-1]
        return self.buffer

    @abstractmethod
    def compute(self, context: ObservationContext) -> np.ndarray:
        """Return base_dim raw values; the base class applies scale, clip, and history."""
        raise NotImplementedError

    def processed_values(self, context: ObservationContext) -> np.ndarray:
        """Read a processed frame without advancing history."""
        return self._process_values(self.compute(context))

    # Existing depth plugins call this name when sampling camera-time history.
    _compute_processed_current_obs = processed_values

    def _process_values(self, values) -> np.ndarray:
        current = np.asarray(values, dtype=self.dtype).reshape(-1)
        if current.size != self.base_dim:
            raise ValueError(f"observation term produced {current.size} values, expected {self.base_dim}")
        if self._scale != 1.0:
            current = current * self._scale
        if self._clip_min is None:
            return current
        return np.clip(current, self._clip_min, self._clip_max)


# ---------- Observation Terms ----------

class CommandObservation(ObservationBase):
    """Joystick command clipped into the policy command range (velocity_command semantics)."""

    def __init__(self, *, command_range, dtype=np.float32, **kwargs) -> None:
        command_range_array = np.asarray(command_range, dtype=dtype)
        num_commands = command_range_array.shape[0]
        super().__init__(base_dim=num_commands, dtype=dtype, **kwargs)
        self.command_min = command_range_array[:, 0]
        self.command_max = command_range_array[:, 1]
        self._current = np.empty(num_commands, dtype=self.dtype)

    def compute(self, context: ObservationContext) -> np.ndarray:
        joystick = np.asarray(context.command, dtype=self.dtype).reshape(-1)
        np.clip(joystick[: self.base_dim], self.command_min, self.command_max, out=self._current)
        return self._current


class ButtonToggleObservation(ObservationBase):
    """Binary observation toggled on each press of a remote button (for example, Select)."""

    base_dim = 1

    def __init__(
        self,
        *,
        button: str = "Select",
        initial: bool = False,
        off_value: float = 0.0,
        on_value: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.button = str(button)
        self._initial = bool(initial)
        self.off_value = float(off_value)
        self.on_value = float(on_value)
        self._active = self._initial
        self.toggled = False

    def reset(self) -> None:
        super().reset()
        self._active = self._initial
        self.toggled = False

    def compute(self, context: ObservationContext) -> np.ndarray:
        self.toggled = self.button in context.pressed_buttons
        if self.toggled:
            self._active = not self._active
        value = self.on_value if self._active else self.off_value
        return np.array([value], dtype=self.dtype)


class ProjectedGravityObservation(ObservationBase):
    base_dim = 3

    def compute(self, context: ObservationContext) -> np.ndarray:
        return _quat_to_body_gravity(context.quat).astype(self.dtype, copy=False)


class BaseLinearVelocityObservation(ObservationBase):
    """Measured world-frame base velocity expressed in the base frame."""

    base_dim = 3

    def compute(self, context: ObservationContext) -> np.ndarray:
        if context.base_lin_vel_w is None:
            raise ValueError("Base linear velocity requires world-frame velocity from odometry.")
        quat_xyzw = np.asarray(context.quat)[[1, 2, 3, 0]]
        return Rotation.from_quat(quat_xyzw).inv().apply(context.base_lin_vel_w)


class BaseAngularVelocityObservation(ObservationBase):
    base_dim = 3

    def compute(self, context: ObservationContext) -> np.ndarray:
        return np.asarray(context.gyro, dtype=self.dtype).reshape(-1)


class JointPositionObservation(ObservationBase):
    """Joint position observation.

    When *default_q* is provided, returns relative positions (joint_pos_rel):
        obs[i] = q[controlled_joint_indices[i]] - default_q[i]
    """

    def __init__(
        self,
        *,
        controlled_joint_indices: np.ndarray,
        default_q: np.ndarray | None = None,
        **kwargs,
    ) -> None:
        controlled_joint_indices = np.asarray(controlled_joint_indices, dtype=np.int64).reshape(-1)
        super().__init__(base_dim=controlled_joint_indices.size, **kwargs)
        self.controlled_joint_indices = controlled_joint_indices
        self.default_q = np.asarray(default_q, dtype=self.dtype) if default_q is not None else None

    def compute(self, context: ObservationContext) -> np.ndarray:
        q = np.asarray(context.q, dtype=self.dtype).reshape(-1)
        values = q[self.controlled_joint_indices]
        if self.default_q is not None:
            values = values - self.default_q
        return values


class JointVelocityObservation(ObservationBase):
    def __init__(
        self,
        *,
        controlled_joint_indices: np.ndarray,
        use_position_difference: bool = False,
        **kwargs,
    ) -> None:
        controlled_joint_indices = np.asarray(controlled_joint_indices, dtype=np.int64).reshape(-1)
        super().__init__(base_dim=controlled_joint_indices.size, **kwargs)
        self.controlled_joint_indices = controlled_joint_indices
        self.use_position_difference = bool(use_position_difference)
        self._previous_q = None

    def compute(self, context: ObservationContext) -> np.ndarray:
        dq = np.asarray(context.dq, dtype=self.dtype).reshape(-1)
        return dq[self.controlled_joint_indices]

    def reset(self) -> None:
        super().reset()
        self._previous_q = None


class PreviousActionObservation(ObservationBase):
    """Action history is updated after ONNX inference, not from the sensor snapshot."""

    def __init__(self, *, action_dim: int, **kwargs) -> None:
        super().__init__(base_dim=action_dim, **kwargs)

    def compute(self, context: ObservationContext) -> np.ndarray:
        return np.zeros(self.base_dim, dtype=self.dtype)

    def update(self, context: ObservationContext) -> None:
        del context

    def record_action(self, action) -> None:
        self._append(self._process_values(action))


# ---------- Observation Group Wrapper ----------

class ObservationGroup:
    """Assemble terms in YAML order into a reusable, flat observation vector.

    term_major:    [term A's history, term B's history, ...]
    history_major: [all terms at frame 0, all terms at frame 1, ...]
    Each term's history_order determines which frame comes first.
    """

    def __init__(
        self,
        observations: Sequence[ObservationBase],
        *,
        obs_group_concat_mode: str = "term_major",
        dtype=np.float32,
    ) -> None:
        self.observations = list(observations)
        if obs_group_concat_mode not in ("term_major", "history_major"):
            raise ValueError("obs_group_concat_mode must be 'term_major' or 'history_major'")
        self.obs_group_concat_mode = obs_group_concat_mode
        self.dtype = np.dtype(dtype)
        self._slices: list[tuple[ObservationBase, slice]] = []
        offset = 0
        for observation in self.observations:
            next_offset = offset + observation.size
            self._slices.append((observation, slice(offset, next_offset)))
            offset = next_offset
        self.output = np.zeros(offset, dtype=self.dtype)
        self.history_len = self.observations[0].history_len if self.observations else 0
        if self.obs_group_concat_mode == "history_major":
            for observation in self.observations:
                if observation.history_len != self.history_len:
                    raise ValueError("frame obs_group_concat_mode requires all observations to use the same history_len")

    @property
    def size(self) -> int:
        return int(self.output.size)

    def reset(self) -> None:
        for observation in self.observations:
            observation.reset()

    def prime(self, context: ObservationContext) -> None:
        for observation in self.observations:
            observation.prime(context)

    def update(self, context: ObservationContext) -> None:
        for observation in self.observations:
            observation.update(context)

    def compute(self) -> np.ndarray:
        if self.obs_group_concat_mode == "history_major":
            offset = 0
            for history_i in range(self.history_len):
                for observation in self.observations:
                    next_offset = offset + observation.base_dim
                    self.output[offset:next_offset] = observation.ordered_buffer()[history_i]
                    offset = next_offset
            return self.output

        for observation, output_slice in self._slices:
            self.output[output_slice] = observation.ordered_buffer().reshape(-1)
        return self.output
