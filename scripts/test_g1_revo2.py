"""Local G1 + Revo2 DDS test. Starts its own MuJoCo bridge on lo, without a viewer."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import threading
import time

import numpy as np
from unitree_sdk2py.core.channel import ChannelFactoryInitialize

from unitree_deploy.config.defaults import BAND_SITES
from unitree_deploy.robot_model.robot_config import load_robot_model
from unitree_deploy.runtime.controllers.checkpoints import RuntimeConfig
from unitree_deploy.runtime.controllers.policy_controller import Controller
from unitree_deploy.runtime.simulation.bridge import RuntimeConfig as BridgeConfig, SimBridge
from unitree_deploy.runtime.timing import LoopTimer
from unitree_deploy.runtime.transport.tactile import TactileReader


ROOT = Path(__file__).resolve().parents[1]


def run_test(controller, bridge, readers):
    timer = LoopTimer(controller.control_dt)
    deadline = time.monotonic() + 6
    while controller.alive and bridge.alive:
        if (controller.state_ready() and not controller.simulation_paused
                and all(h.positions() is not None for h in controller.revo2_hands)
                and all(r.read()[1] is not None for r in readers)):
            break
        if time.monotonic() >= deadline:
            raise RuntimeError("Timed out waiting for body, both hands and tactile DDS")
        timer.sleep()
    else:
        return

    controller.transition("move_to_default_qpos")
    cycle = controller.state_machine.states["hand_cycle"]
    deadline = time.monotonic() + 10 + (cycle.cycles + 0.5) * cycle.period
    started = False
    peaks = np.zeros((2, 6))
    max_force = 0.0
    closes = 0
    closed = False
    while controller.alive and bridge.alive:
        if time.monotonic() >= deadline:
            raise RuntimeError("Timed out during the hand test")
        controller.step()
        positions = [h.positions() for h in controller.revo2_hands]
        if any(q is None for q in positions):
            raise RuntimeError("Hand feedback lost")
        peaks = np.maximum(peaks, positions)
        if started and not closed and np.all(positions >= cycle.closed * 0.75):
            closed = True
        if closed and np.max(positions) < 0.1:
            closed = False
            closes += 1
        for reader in readers:
            status, forces = reader.read()
            if forces is None or not np.isfinite(forces).all():
                raise RuntimeError(f"Invalid tactile feedback: {status}")
            max_force = max(max_force, np.linalg.norm(forces, axis=1).max())

        if controller.state == "nominal":
            if started:
                break
            controller.transition("hand_cycle")
            started = True
        timer.sleep()
    else:
        return

    if not cycle.finished or not bridge.base_command_received or bridge.data.warning.number.any():
        raise RuntimeError("Cycle interrupted, no body command received or MuJoCo warning")
    print("Peak normalized positions (left, right):", peaks.round(3))
    print("Final positions:", np.round(positions, 3))
    print(f"Peak fingertip force: {max_force:.3f} N")
    with controller.lock:
        error = controller.q - controller.active_profile.default_q_sdk
    print(f"Final body pose RMS error: {np.sqrt(np.mean(error**2)):.4f} rad")
    if not np.isfinite(error).all() or np.max(np.abs(error)) > 0.35:
        raise RuntimeError("Body deviated from nominal pose")
    if closes != cycle.cycles or np.max(positions) > 0.1:
        raise RuntimeError("Incomplete close/open feedback")
    print(f"PASS: {closes} cycles, returned to nominal")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", type=int, default=0, help="Use the same DDS domain as Viser")
    args = parser.parse_args()
    ChannelFactoryInitialize(args.domain, "lo")
    with ExitStack() as stack:
        bridge = SimBridge(BridgeConfig(load_robot_model("g1_revo2"), "lo", "none", BAND_SITES, True))
        stack.callback(bridge.cleanup)
        controller = Controller(RuntimeConfig(
            mode="sim", net="lo", robot="g1_revo2", ckpt_dir=ROOT / "ckpt/g1/vanilla_ppo_flat",
            state_machine=ROOT / "ckpt/g1/revo2_state_machine.yaml",
        ))
        stack.callback(controller.cleanup)
        readers = []
        for hand in controller.revo2_hands:
            reader = TactileReader(hand.side)
            stack.callback(reader.close)
            readers.append(reader)
        bridge.simulation_paused = False
        worker = threading.Thread(target=bridge.run)
        worker.start()
        stack.callback(worker.join)
        stack.callback(bridge.close)
        run_test(controller, bridge, readers)


if __name__ == "__main__":
    main()
