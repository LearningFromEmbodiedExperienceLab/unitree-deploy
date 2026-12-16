"""Adapt the complete Mode 15 URDF to MuJoCo and the G1 DDS joint layout."""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


URDF_NAME = "g1_29dof_mode_15_revo2_touch_sim.urdf"
SIDES = ("left", "right")
DIGITS = ("thumb", "index", "middle", "ring", "pinky")
MOTORS = ("thumb_metacarpal", "thumb_proximal", "index_proximal", "middle_proximal",
          "ring_proximal", "pinky_proximal")
BODY_MOTORS = 29


def motor_names(side):
    return [f"{side}_{motor}_joint" for motor in MOTORS]


def _touch_site(root, side, digit):
    # Touch meshes have different link rotations (notably the right index).
    # Project the direction toward the tip onto the pad's tangent plane.
    pad = root.find(f".//body[@name='{side}_{digit}_touch_link']")
    tip = root.find(f".//body[@name='{side}_{digit}_tip_link']")
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, np.fromstring(pad.get("quat"), sep=" "))
    direction = np.fromstring(tip.get("pos"), sep=" ") - np.fromstring(pad.get("pos"), sep=" ")
    x = rotation.reshape(3, 3).T @ direction
    z = np.array([0, 0, 1]) if digit == "thumb" else np.array([1, 0, 0])
    y = np.cross(z, x)
    axes = np.concatenate((np.cross(y, z), y))
    ET.SubElement(pad, "site", name=f"{side}_{digit}_touch", xyaxes=" ".join(map(str, axes)),
                  size="0.0001", rgba="0 0 0 0")


def build_mjcf(path: Path) -> ET.Element:
    # Use MuJoCo's importer for inertias, collisions, fixed bodies and mesh transforms.
    spec = mujoco.MjSpec.from_file(str(path))
    root = ET.fromstring(spec.to_xml())
    root.find("compiler").set("meshdir", str(path.parent))
    # MuJoCo sometimes omits inferred MIME types after its first mesh load.
    # Keep the composed scene cache key independent of importer cache state.
    for mesh in root.findall("asset/mesh"):
        if mesh.get("content_type") == "model/stl":
            mesh.attrib.pop("content_type")
    urdf = ET.parse(path)
    g1 = ET.parse(Path(__file__).parent / "g1/g1.xml")
    pelvis = root.find(".//body[@name='pelvis']")
    pelvis.set("pos", "0 0 0.793")
    ET.SubElement(pelvis, "freejoint", name="floating_base_joint")
    pelvis.append(g1.find(".//camera[@name='tracking']"))
    torso = root.find(".//body[@name='torso_link']")
    for side in SIDES:
        torso.append(g1.find(f".//body[@name='{side}_gantry_attach']"))
    for imu in ("imu_in_pelvis", "imu_in_torso"):
        ET.SubElement(root.find(f".//body[@name='{imu}']"), "site", name=imu, size="0.001", group="5")
    root.append(g1.find("sensor"))
    torso.append(g1.find(".//camera[@name='d435_head']"))
    torso.append(g1.find(".//site[@name='d435_head']"))

    # Match the G1 visual/ghost (2) and collision (3) groups.
    for geom in root.findall(".//body/geom"):
        geom.set("group", "2" if geom.get("contype") == "0" else "3")

    actuators = ET.SubElement(root, "actuator")
    joints = {j.get("name"): j for j in root.findall(".//body/joint")}
    for motor in g1.findall("actuator/motor"):
        name = motor.get("joint")
        joint = joints[name]
        joint.set("armature", g1.find(f".//joint[@name='{name}']").get("armature", "0"))
        ET.SubElement(actuators, "motor", name=motor.get("name"), joint=name,
                      ctrlrange=joint.attrib["actuatorfrcrange"])
    if len(actuators) != BODY_MOTORS:
        raise ValueError("Expected 29 G1 body actuators")

    # Stabilize the very light phalanges at the bridge's 2 ms step.
    body_joints = {motor.get("joint") for motor in actuators}
    for name in joints.keys() - body_joints:
        joints[name].set("armature", "0.00005")

    # MuJoCo's URDF importer does not implement mimic. Keep the passive
    # phalanges physical and enforce their coupling with scalar constraints.
    equality = ET.SubElement(root, "equality")
    for j in urdf.findall("joint[mimic]"):
        mimic = j.find("mimic")
        ET.SubElement(equality, "joint", joint1=j.get("name"), joint2=mimic.get("joint"),
                      polycoef=f"{mimic.get('offset', '0')} {mimic.get('multiplier', '1')} 0 0 0",
                      solref="0.004 1")
    for side in SIDES:
        for digit in DIGITS:
            _touch_site(root, side, digit)
        for name in motor_names(side):
            joint = joints[name]
            # Simulation-only position servos. Keep URDF effort and position limits.
            ET.SubElement(actuators, "position", name=name.removesuffix("_joint"), joint=name,
                          kp="6", kv="0.05", ctrlrange=joint.get("range"),
                          user=urdf.find(f"joint[@name='{name}']/limit").get("velocity"),
                          forcerange=joint.get("actuatorfrcrange"))
    return root


class HandKinematics:
    """Map the six normalized DDS channels and URDF mimic constraints by joint name."""

    def __init__(self, model, side):
        ids = [model.joint(name).id for name in motor_names(side)]
        self.qpos = model.jnt_qposadr[ids]
        self.dofs = model.jnt_dofadr[ids]
        self.limits = model.jnt_range[ids, 1]
        self.mimics = []
        for i in range(model.neq):
            if model.eq_type[i] != mujoco.mjtEq.mjEQ_JOINT or model.eq_obj2id[i] not in ids:
                continue
            distal = model.eq_obj1id[i]
            self.mimics.append((model.jnt_qposadr[distal], model.jnt_qposadr[model.eq_obj2id[i]],
                                *model.eq_data[i, :2], model.jnt_range[distal, 1]))

    def apply(self, data, positions):
        data.qpos[self.qpos] = np.clip(positions, 0, 1) * self.limits
        for distal, parent, offset, ratio, limit in self.mimics:
            data.qpos[distal] = np.clip(offset + ratio * data.qpos[parent], 0, limit)
