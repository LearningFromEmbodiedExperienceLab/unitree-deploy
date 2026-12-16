from __future__ import annotations

import copy
import hashlib
import re
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np


DEFAULT_ROBOT = "g1"
DEFAULT_TERRAIN = "flat"
DEFAULT_VIEWER = "mujoco"
VIEWER_CHOICES = ("mujoco",)
ROBOT_MODEL_ROOT = Path(__file__).parent
SCENE_ROOT = ROBOT_MODEL_ROOT / "scene"
AVAILABLE_ROBOTS = sorted(
    path.name for path in ROBOT_MODEL_ROOT.glob("*/")
    if path != SCENE_ROOT and not path.name.startswith("__")
)


@dataclass(frozen=True)
class RobotModel:
    """Resolved robot identity and MuJoCo XML path."""

    name: str
    xml_path: Path
    source_xml_path: Path
    config_dir: Path
    terrain: str
    terrain_xml_path: Path


def policy_torque_ranges(config: dict, joint_order: list[str]) -> np.ndarray | None:
    """Resolve symmetric policy limits in SDK joint order, or None when clipping is disabled."""
    clip = config.get("clip_torque", "torque_limits" in config)
    if not isinstance(clip, bool):
        raise ValueError("clip_torque must be true or false")
    if not clip:
        return None

    limits = config.get("torque_limits")
    if not isinstance(limits, dict) or not limits:
        raise ValueError("torque_limits must map joint patterns to positive torque limits")
    ranges = np.empty((len(joint_order), 2))
    for i, joint in enumerate(joint_order):
        matches = [value for pattern, value in limits.items() if re.fullmatch(pattern, joint)]
        if len(matches) != 1:
            raise ValueError(f"torque_limits must match {joint} exactly once, got {len(matches)} matches")
        limit = matches[0]
        if type(limit) not in (int, float) or not np.isfinite(limit) or limit <= 0:
            raise ValueError(f"torque_limits for {joint} must be finite and positive")
        ranges[i] = (-limit, limit)
    return ranges


def load_robot_model(
    robot: str = DEFAULT_ROBOT,
    model_xml: str | Path | None = None,
    terrain: str | Path = DEFAULT_TERRAIN,
) -> RobotModel:
    """Load a robot model with the given terrain."""
    if robot == "g1revo2":
        robot = "g1_revo2"
    if robot == "g1" and model_xml and Path(model_xml).suffix == ".urdf":
        from .revo2 import URDF_NAME

        if Path(model_xml).name == URDF_NAME:
            robot = "g1_revo2"
    if robot == "g1_revo2" and model_xml is None:
        from .revo2 import URDF_NAME

        model_xml = ROBOT_MODEL_ROOT / robot / URDF_NAME
        if not model_xml.is_file():
            raise FileNotFoundError(f"Clone xander-2077/g1_revo2 into {model_xml.parent} first")
    # Most scripts accept --robot for the default layout and --model-xml for one-off XML overrides.
    if model_xml is not None:
        xml_path = Path(model_xml).expanduser().resolve()
        if not xml_path.exists():
            raise FileNotFoundError(f"robot model XML not found: {xml_path}")
        return _robot_model_with_terrain(robot, xml_path, terrain)

    robot_dir = ROBOT_MODEL_ROOT / robot
    xml_path = robot_dir / f"{robot}.xml"
    if not xml_path.exists():
        xml_files = sorted(robot_dir.glob("*.xml")) if robot_dir.exists() else []
        if len(xml_files) == 1:
            xml_path = xml_files[0]
        else:
            choices = ", ".join(AVAILABLE_ROBOTS) or "none"
            raise FileNotFoundError(
                f"robot '{robot}' model not found at {xml_path}. Available robots: {choices}"
            )

    return _robot_model_with_terrain(robot, xml_path.resolve(), terrain)


# ---------- Helper functions ----------


def _robot_model_with_terrain(
    robot: str,
    source_xml_path: Path,
    terrain: str | Path,
) -> RobotModel:
    config_dir = ROBOT_MODEL_ROOT / "g1" if robot == "g1_revo2" else source_xml_path.parent
    terrain_xml_path = _resolve_terrain_xml(terrain)
    combined_xml_path = _compose_model_scene_xml(source_xml_path, terrain_xml_path, robot)
    return RobotModel(
        name=robot,
        xml_path=combined_xml_path,
        source_xml_path=source_xml_path,
        config_dir=config_dir,
        terrain=terrain_xml_path.stem.removesuffix("_terrain"),
        terrain_xml_path=terrain_xml_path,
    )


def _resolve_terrain_xml(terrain: str | Path) -> Path:
    terrain_name = str(terrain).strip()

    terrain_path = Path(terrain_name).expanduser()
    candidates: list[Path]
    if terrain_path.suffix == ".xml" or terrain_path.parent != Path("."):
        candidates = [terrain_path]
    else:
        candidates = [
            SCENE_ROOT / f"{terrain_name}.xml",
            SCENE_ROOT / f"{terrain_name}_terrain.xml",
        ]

    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.exists():
            return resolved

    terrains = sorted(path.stem.removesuffix("_terrain") for path in SCENE_ROOT.glob("*_terrain.xml"))
    choices = ", ".join(terrains) or "none"
    raise FileNotFoundError(f"terrain '{terrain_name}' not found. Available terrains: {choices}")


def _compose_model_scene_xml(source_xml_path: Path, terrain_xml_path: Path, robot: str) -> Path:
    if robot == "g1_revo2" and source_xml_path.suffix == ".urdf":
        from .revo2 import build_mjcf

        source_root = build_mjcf(source_xml_path)
    else:
        source_root = _load_mjcf_with_includes(source_xml_path)
    terrain_root = _load_mjcf_with_includes(terrain_xml_path)
    _absolutize_asset_files(terrain_root, terrain_xml_path.parent)
    source_bytes = ET.tostring(source_root, encoding="utf-8")
    terrain_bytes = ET.tostring(terrain_root, encoding="utf-8")
    cache_key = b"\0".join(
        [
            source_xml_path.as_posix().encode(),
            terrain_xml_path.as_posix().encode(),
            source_bytes,
            terrain_bytes,
        ]
    )
    digest = hashlib.sha256(cache_key).hexdigest()[:12]

    output_dir = Path(tempfile.gettempdir()) / "unitree-deploy-mujoco"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{robot}_{source_xml_path.stem}_{terrain_xml_path.stem}_{digest}.xml"
    if output_path.exists():
        return output_path

    _absolutize_compiler_dirs(source_root, source_xml_path.parent)
    _merge_mjcf_roots(source_root, terrain_root)

    tree = ET.ElementTree(source_root)
    ET.indent(tree, space="  ")
    tree.write(output_path, encoding="utf-8", xml_declaration=False)
    return output_path


def _load_mjcf_with_includes(xml_path: Path) -> ET.Element:
    root = ET.parse(xml_path).getroot()
    _expand_mjcf_includes(root, xml_path.parent)
    return root


def _expand_mjcf_includes(element: ET.Element, base_dir: Path) -> None:
    expanded_children: list[ET.Element] = []
    for child in list(element):
        if child.tag != "include":
            _expand_mjcf_includes(child, base_dir)
            expanded_children.append(child)
            continue

        include_file = child.get("file")
        if not include_file:
            raise ValueError("<include> element is missing required 'file' attribute")

        include_path = Path(include_file).expanduser()
        if not include_path.is_absolute():
            include_path = (base_dir / include_path).resolve()

        include_root = ET.parse(include_path).getroot()
        if include_root.tag != "mujoco":
            raise ValueError(f"included MJCF file must have a <mujoco> root: {include_path}")

        _expand_mjcf_includes(include_root, include_path.parent)
        expanded_children.extend(copy.deepcopy(include_child) for include_child in include_root)

    element[:] = expanded_children


def _merge_mjcf_roots(robot_root: ET.Element, terrain_root: ET.Element) -> None:
    if robot_root.tag != "mujoco" or terrain_root.tag != "mujoco":
        raise ValueError("robot and terrain XML files must both have a <mujoco> root")

    for terrain_section in terrain_root:
        robot_section = robot_root.find(terrain_section.tag)
        if robot_section is None:
            robot_root.append(copy.deepcopy(terrain_section))
            continue

        for child in terrain_section:
            robot_section.append(copy.deepcopy(child))


def _absolutize_compiler_dirs(root: ET.Element, base_dir: Path) -> None:
    compiler = root.find("compiler")
    if compiler is None:
        return

    for attr in ("meshdir", "texturedir", "assetdir"):
        value = compiler.get(attr)
        if not value:
            continue
        value_path = Path(value).expanduser()
        if not value_path.is_absolute():
            value_path = (base_dir / value_path).resolve()
        compiler.set(attr, value_path.as_posix())


def _absolutize_asset_files(root: ET.Element, base_dir: Path) -> None:
    files = root.findall("asset/.//*[@file]") + root.findall(".//flexcomp[@file]")
    for element in files:
        value_path = Path(element.attrib["file"]).expanduser()
        if not value_path.is_absolute():
            value_path = (base_dir / value_path).resolve()
        element.set("file", value_path.as_posix())
