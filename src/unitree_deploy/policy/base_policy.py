from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypeAlias

import numpy as np
import onnxruntime as ort

from ..utils.yaml_utils import load_yaml
from ..obs.base_obs import (
    ObservationBase,
    ObservationContext,
    ObservationGroup,
    PreviousActionObservation,
)

# Keep the original imports available to checkpoint plugins.
from .loader import DEFAULT_POLICY_CLASS, _load_observation_types, load_policy

ObservationRegistry: TypeAlias = Mapping[str, type[ObservationBase]]
ExecutionProvider: TypeAlias = str | tuple[str, dict[str, str]]


def create_policy_session(model_path: Path, providers: Sequence[ExecutionProvider] | None):
    session_providers = list(providers) if providers is not None else ["CPUExecutionProvider"]
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    return ort.InferenceSession(
        str(model_path),
        sess_options=session_options,
        providers=session_providers,
    )


class BasePolicy:
    """Base ONNX policy wrapper.

    Data flow:
      ObservationContext -> history-stacked observation vector -> ONNX action
      -> controlled joints -> full robot target_q in policy joint order

    Observation layout is configured in policy.yaml, not by subclassing the
    policy wrapper.
    """

    supports_motion_path = False

    def __init__(
        self,
        policy_yaml_path: str | Path,
        *,
        providers: Sequence[ExecutionProvider] | None = None,
        observation_types: ObservationRegistry | None = None,
    ) -> None:
        self.policy_yaml_path = Path(policy_yaml_path).expanduser().resolve()
        self.config = load_yaml(self.policy_yaml_path)

        self.observation_types = dict(observation_types) if observation_types else {}

        self._load_action_config()
        self._load_policy_config()
        self._load_observations()
        self._observation_needs_prime = self.obs_prime_on_reset

        self.model_path = (self.policy_yaml_path.parent / self.config["policy_path"]).resolve()
        self.session = create_policy_session(self.model_path, providers)

    # ----- Action, joint-order, and timing config -----

    def _load_action_config(self) -> None:
        self.obs_joint_order = list(self.config.get("obs_joint_order", []))
        self.action_joint_order = list(self.config.get("action_joint_order", []))
        self.sdk_joint_order = list(self.config.get("sdk_joint_order", self.obs_joint_order))
        if not self.obs_joint_order:
            raise KeyError("policy.yaml must define obs_joint_order")
        if not self.action_joint_order:
            raise KeyError("policy.yaml must define action_joint_order")

        self.obs_joint_index = {name: idx for idx, name in enumerate(self.obs_joint_order)}
        self.sdk_joint_index = {name: idx for idx, name in enumerate(self.sdk_joint_order)}
        self.sdk_to_obs_indices = np.asarray(
            [self.sdk_joint_index[name] for name in self.obs_joint_order],
            dtype=np.int64,
        )
        default_joint_pos_sdk = np.asarray(self.config["default_qpos"], dtype=np.float32)
        if default_joint_pos_sdk.size != len(self.sdk_joint_order):
            raise ValueError(
                f"default_qpos has {default_joint_pos_sdk.size} values, "
                f"expected {len(self.sdk_joint_order)} from sdk_joint_order"
            )
        self.default_joint_pos = default_joint_pos_sdk[self.sdk_to_obs_indices]
        self.physics_dt = float(self.config["physics_dt"])
        self.policy_step_dt = float(self.config["policy_step_dt"])
        self.decimation = int(self.config["decimation"])

        self.action_dim = int(self.config["action_dim"])
        self.action_clip = self._parse_action_clip(self.config.get("action_clip"))
        if self.action_dim != len(self.action_joint_order):
            raise ValueError(
                f"action_dim={self.action_dim} does not match action_joint_order "
                f"length={len(self.action_joint_order)}"
            )
        self.action_to_obs_indices = np.asarray(
            [self.obs_joint_index[name] for name in self.action_joint_order], dtype=np.int64,
        )
        self.default_joint_pos_action = self.default_joint_pos[self.action_to_obs_indices]

        # Full-length scales use SDK order, even when the actor controls all joints.
        scales = np.asarray(self.config["action_scale"], dtype=np.float32)
        if len(scales) == len(self.sdk_joint_order):
            scales = scales[[self.sdk_joint_index[name] for name in self.action_joint_order]]
        elif len(scales) != self.action_dim:
            raise ValueError(
                f"action_scale has {len(scales)} values, expected {len(self.sdk_joint_order)} "
                f"from sdk_joint_order or {self.action_dim} from action_joint_order"
            )
        self.action_scaling = scales
        self.obs_use_scaled_prev_action = bool(self.config.get("obs_use_scaled_prev_action", True))
        self.action = np.zeros(self.action_dim, dtype=np.float32)
        self.target_q = self.default_joint_pos.copy()

    @staticmethod
    def _parse_action_clip(value) -> float | None:
        if value is None:
            return None
        if isinstance(value, str) and value.strip().lower() in ("none", "null"):
            return None
        return float(value)

    # ----- ONNX input/output names -----

    def _load_policy_config(self) -> None:
        self.input_name = self.config["policy_input_name"]
        self.action_output_name = self.config["policy_output_name"]
        self.obs_prime_on_reset = bool(self.config.get("obs_prime_on_reset", False))

    # ----- Observation layout -----

    def _load_observations(self) -> None:
        observations = []
        self.previous_action_observation = None
        self._previous_action_terms = []

        for observation_spec in self.config["observations"]:
            observation = self._build_observation(observation_spec)
            observations.append(observation)
            if isinstance(observation, PreviousActionObservation):
                self.previous_action_observation = observation
                names = observation_spec.get("joint_names")
                indices = None if names is None else np.asarray(
                    [self.action_joint_order.index(name) for name in names], dtype=np.intp
                )
                self._previous_action_terms.append((observation, indices))

        if self.previous_action_observation is None:
            raise ValueError("observations must include type: prev_action")
        self.observation = ObservationGroup(
            observations,
            obs_group_concat_mode=self.config.get("obs_group_concat_mode", "term_major"),
        )

    def _build_observation(self, observation_spec: dict) -> ObservationBase:
        observation_type = observation_spec["type"]
        kwargs: dict[str, object] = {"history_len": int(observation_spec["history_len"])}
        if "history_order" in observation_spec:
            kwargs["history_order"] = str(observation_spec["history_order"])
        params = observation_spec.get("params", {})
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise TypeError(f"observation params for {observation_type!r} must be a mapping")
        clip = observation_spec.get("clip")
        scale = observation_spec.get("scale")

        if observation_type == "command":
            kwargs["command_range"] = observation_spec["command_range"]
        elif observation_type in ("joint_pos_rel", "joint_pos", "joint_vel"):
            indices = self.action_to_obs_indices
            if "joint_names" in observation_spec:
                indices = [self.obs_joint_index[name] for name in observation_spec["joint_names"]]
            kwargs["controlled_joint_indices"] = indices
            if observation_type == "joint_pos_rel":
                kwargs["default_q"] = self.default_joint_pos[indices]
        elif observation_type == "prev_action":
            kwargs["action_dim"] = len(observation_spec.get("joint_names", self.action_joint_order))
        if observation_type != "command":
            kwargs.update(params)

        try:
            observation_cls = self.observation_types[observation_type]
        except KeyError as exc:
            known_types = ", ".join(sorted(self.observation_types))
            raise KeyError(f"unknown observation type {observation_type!r}; known types: {known_types}") from exc

        observation = observation_cls(**kwargs)
        if scale is not None:
            observation.set_scale(scale)
        if clip is not None:
            observation.set_clip(clip)
        return observation

    # ----- Inference and history -----

    def reset(self) -> None:
        self.observation.reset()
        self._observation_needs_prime = self.obs_prime_on_reset

    def close(self) -> None:
        for term in self.observation.observations:
            term.close()

    def _infer_action(self, obs_vector: np.ndarray) -> np.ndarray:
        outputs = self.session.run(
            [self.action_output_name],
            {self.input_name: obs_vector[None, :]},
        )
        return np.asarray(outputs[0], dtype=np.float32).reshape(-1)

    def _compute_observation(self, context: ObservationContext) -> np.ndarray:
        if self._observation_needs_prime:
            self.observation.prime(context)
            self._observation_needs_prime = False
        else:
            self.observation.update(context)
        return self.observation.compute().astype(np.float32, copy=False)

    def _record_previous_action(self) -> None:
        previous = self.action * self.action_scaling if self.obs_use_scaled_prev_action else self.action
        for term, indices in self._previous_action_terms:
            term.record_action(previous if indices is None else previous[indices])

    def _clip_action(self) -> None:
        if self.action_clip is not None:
            np.clip(self.action, -self.action_clip, self.action_clip, out=self.action)

    def compute_target_q(self, context: ObservationContext) -> np.ndarray:
        obs = self._compute_observation(context)
        self.action[:] = self._infer_action(obs)
        # Locomotion actors observe the action before clipping.
        self._record_previous_action()
        self._clip_action()
        return self._compute_action_targets()

    def _compute_action_targets(self) -> np.ndarray:
        # Return full robot targets in obs_joint_order; the controller converts to sdk_joint_order.
        self.target_q[:] = self.default_joint_pos
        self.target_q[self.action_to_obs_indices] = (
            self.default_joint_pos_action + self.action_scaling * self.action
        )
        return self.target_q
