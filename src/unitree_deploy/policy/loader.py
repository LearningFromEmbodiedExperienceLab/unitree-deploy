"""Resolve policy and observation plugins declared in policy.yaml."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from ..obs.base_obs import ObservationBase
from ..utils.import_utils import import_module, import_symbol
from ..utils.yaml_utils import load_yaml

if TYPE_CHECKING:
    from .base_policy import BasePolicy, ExecutionProvider

DEFAULT_POLICY_CLASS = "unitree_deploy.policy.base_policy:BasePolicy"


def _load_observation_types(
    module_names: Sequence[str],
    type_specs: dict[str, str],
    search_dir: Path,
) -> dict[str, type[ObservationBase]]:
    observation_types = {}
    # Bare class names refer to built-in terms. Modules may override them.
    for type_name, import_spec in type_specs.items():
        if ":" not in import_spec:
            import_spec = f"unitree_deploy.obs:{import_spec}"
        observation_cls = import_symbol(import_spec, search_dir)
        if not issubclass(observation_cls, ObservationBase):
            raise TypeError(f"observation type {type_name!r} must resolve to an ObservationBase subclass")
        observation_types[type_name] = observation_cls

    for module_name in module_names:
        module = import_module(module_name, search_dir)
        module_types = getattr(module, "OBSERVATION_TYPES", None)
        if module_types is None:
            continue
        if not isinstance(module_types, dict):
            raise TypeError(f"{module_name}.OBSERVATION_TYPES must be a dict")
        observation_types.update(module_types)
    return observation_types


def load_policy(
    policy_yaml_path: str | Path,
    *,
    providers: Sequence[ExecutionProvider] | None = None,
    motion_path: Path | None = None,
) -> BasePolicy:
    """Load a policy and its plugins relative to the YAML directory."""
    from .base_policy import BasePolicy

    policy_yaml_path = Path(policy_yaml_path).expanduser().resolve()
    config = load_yaml(policy_yaml_path)
    if "observations" not in config:
        raise KeyError(f"{policy_yaml_path} must define an 'observations' list")

    search_dir = policy_yaml_path.parent
    policy_class_spec = config.get("policy_class", DEFAULT_POLICY_CLASS)
    policy_class = import_symbol(policy_class_spec, search_dir)
    if not issubclass(policy_class, BasePolicy):
        raise TypeError(f"{policy_class_spec!r} must resolve to a BasePolicy subclass")

    observation_modules = config.get("observation_modules", [])
    if observation_modules is None:
        observation_modules = []
    if not isinstance(observation_modules, list):
        raise TypeError("'observation_modules' must be a list")

    observation_type_specs = config.get("observation_types", {})
    if observation_type_specs is None:
        observation_type_specs = {}
    if not isinstance(observation_type_specs, dict):
        raise TypeError("'observation_types' must be a mapping")

    observation_types = _load_observation_types(
        observation_modules,
        observation_type_specs,
        search_dir,
    )

    kwargs = {}
    if motion_path is not None:
        if not policy_class.supports_motion_path:
            raise ValueError("--motion-path requires a policy that accepts a local reference clip")
        kwargs["motion_path"] = motion_path
    return policy_class(
        policy_yaml_path,
        providers=providers,
        observation_types=observation_types,
        **kwargs,
    )
