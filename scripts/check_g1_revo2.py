"""Offline regression checks. Run with PYTHONPATH=src python scripts/check_g1_revo2.py."""

import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import yaml

from unitree_deploy.robot_model.revo2 import SIDES, URDF_NAME
from unitree_deploy.robot_model.robot_config import load_robot_model
from unitree_deploy.runtime.simulation.revo2 import SimHand
from unitree_deploy.runtime.transport.revo2 import make_command


def sim_hands(model):
    # Tests exercise the actual servo and contact calculations without opening DDS.
    module = "unitree_deploy.runtime.simulation.revo2"
    with patch(f"{module}.ChannelPublisher"), patch(f"{module}.ChannelSubscriber"):
        return [SimHand(model, side) for side in SIDES]


class Revo2ModelTest(unittest.TestCase):
    def test_models(self):
        self.assertEqual(load_robot_model("g1revo2").source_xml_path.name, URDF_NAME)
        self.assertEqual(load_robot_model("g1revo2").xml_path, load_robot_model("g1_revo2").xml_path)
        standard = mujoco.MjModel.from_xml_path(str(load_robot_model("g1").xml_path))
        self.assertEqual((standard.nq, standard.nu), (36, 29))
        for terrain in ("flat", "rough", "parkour"):
            robot = load_robot_model("g1_revo2", terrain=terrain)
            m = mujoco.MjModel.from_xml_path(str(robot.xml_path))
            self.assertEqual((m.nq, m.nu, m.neq), (58, 41, 10))
            order = yaml.safe_load((robot.config_dir / "visualizer.yaml").read_text())["state_joint_names"]
            self.assertEqual([m.joint(i).name for i in m.actuator_trnid[:29, 0]], order)
            self.assertEqual(m.sensor("secondary_imu_quat").dim[0], 4)
            self.assertEqual(sum(m.mesh(i).name.startswith("left_palm_") for i in range(m.nmesh)), 4)

    def test_servo_tracking(self):
        robot = load_robot_model("g1_revo2")
        m = mujoco.MjModel.from_xml_path(str(robot.xml_path))
        m.opt.timestep = 0.002
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        d = mujoco.MjData(m)
        hands = sim_hands(m)
        targets = [[0.5, 0.3, 1, 0.7, 0.4, 0.15], [0.25, 0.1, 0.2, 0.3, 0.4, 0.5]]
        for hand, target in zip(hands, targets):
            hand.on_command(make_command(target, 1.0))
        body = m.actuator_trnid[:29, 0]
        for _ in range(500):
            # Hold the unpowered body away from the floor during the hand test.
            d.qpos[:7] = [0, 0, 1, 1, 0, 0, 0]
            d.qpos[m.jnt_qposadr[body]] = 0
            d.qvel[:6] = 0
            d.qvel[m.jnt_dofadr[body]] = 0
            for hand in hands:
                hand.step(d, m.opt.timestep)
            mujoco.mj_step(m, d)
        self.assertFalse(d.warning.number.any())
        for hand, target in zip(hands, targets):
            k = hand.kinematics
            np.testing.assert_allclose(d.qpos[k.qpos] / k.limits, target, atol=0.01)
            self.assertEqual(len(k.mimics), 5)
            for distal, parent, offset, ratio, _ in k.mimics:
                self.assertAlmostEqual(d.qpos[distal], offset + ratio * d.qpos[parent], delta=0.01)

    def test_pad_contacts(self):
        robot = load_robot_model("g1_revo2")
        m = mujoco.MjModel.from_xml_path(str(robot.xml_path))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        scene = ET.parse(robot.xml_path)
        for hand in sim_hands(m):
            np.testing.assert_allclose(hand.contact_forces(m, d), 0)
            for site in hand.sites:
                # Each pad frame originates on its surface. Indent it by 1 mm.
                pos = d.site_xpos[site] + 0.002 * d.site_xmat[site].reshape(3, 3)[:, 2]
                ET.SubElement(scene.find("worldbody"), "geom", type="sphere", size="0.003",
                              pos=" ".join(map(str, pos)))
        m = mujoco.MjModel.from_xml_string(ET.tostring(scene.getroot(), encoding="unicode"))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        for hand in sim_hands(m):
            self.assertTrue(np.all(hand.contact_forces(m, d)[:, 2] > 0))


if __name__ == "__main__":
    unittest.main()
