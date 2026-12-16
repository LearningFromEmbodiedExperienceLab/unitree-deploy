"""Read G1/Revo2 feedback or send a single explicit target to one hand."""

import argparse
from contextlib import ExitStack
from time import monotonic, sleep

import numpy as np
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber

from unitree_deploy.robot_model.revo2 import DIGITS
from unitree_deploy.runtime.transport.tactile import TactileReader, touch_topic
from unitree_deploy.runtime.transport.dds import resolve_low_level_dds
from unitree_deploy.runtime.transport.revo2 import FINGERS, Revo2Hand, make_command


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--net", required=True, help="PC Ethernet interface")
    parser.add_argument("--side", choices=("left", "right", "both"), default="both")
    parser.add_argument("--check-g1", action="store_true", help="Also require fresh G1 lowstate")
    parser.add_argument("--check-touch", action="store_true", help="Require five valid force vectors per hand")
    parser.add_argument("--check-proximity", action="store_true", help="Also require five raw proximity triples")
    parser.add_argument("--target", type=float, nargs=6, metavar=FINGERS, help="Normalized positions [0, 1]")
    parser.add_argument("--speed", type=float, default=0.2, help="Normalized speed (0, 1], default 0.2")
    parser.add_argument("--send", action="store_true", help="Publish the target once. The service may hold it.")
    args = parser.parse_args()
    if args.send != (args.target is not None) or (args.send and args.side == "both"):
        parser.error("To move one hand specify --send, --target and --side left or right together")
    if args.send:
        try:
            make_command(args.target, args.speed)
        except ValueError as error:
            parser.error(str(error))

    ChannelFactoryInitialize(0, args.net)
    sides = ("left", "right") if args.side == "both" else (args.side,)
    with ExitStack() as stack:
        hands = []
        readers = {}
        for side in sides:
            hand = Revo2Hand(side, writable=args.send)
            stack.callback(hand.close)
            hands.append(hand)
            if args.check_touch or args.check_proximity:
                readers[side] = TactileReader(side)
                stack.callback(readers[side].close)

        last_body = float("-inf")

        def on_body(msg):
            nonlocal last_body
            last_body = monotonic()

        if args.check_g1:
            dds = resolve_low_level_dds("g1")
            body = ChannelSubscriber(dds.lowstate_topic, dds.lowstate_type)
            body.Init(on_body)
            stack.callback(body.Close)

        deadline = monotonic() + 5
        while True:
            feedback = {hand.side: hand.positions() for hand in hands}
            body_ok = monotonic() - last_body <= 0.25
            tactile = {side: reader.read_touch() for side, reader in readers.items()}
            touch_ok = all(
                frame is not None and np.isfinite(frame.forces).all()
                and (not args.check_proximity or np.isfinite(frame.proximity).all())
                for _, frame in tactile.values()
            )
            ready = None not in feedback.values() and (body_ok or not args.check_g1) and touch_ok
            if ready or monotonic() >= deadline:
                break
            sleep(0.02)

        if args.check_g1:
            print("rt/lowstate:", "OK" if body_ok else "missing or stale")
        print(" ".join(FINGERS))
        for side, values in feedback.items():
            print(side, [round(q, 3) for q in values] if values else "missing, invalid or stale")
        for side, (status, frame) in tactile.items():
            print(f"{touch_topic(side)}: {status}")
            if frame is not None:
                print("digit  [Fx Fy Fz] N  [self1 self2 mutual] raw  status")
                for name, force, prox, code in zip(DIGITS, frame.forces, frame.proximity, frame.status):
                    raw = [int(v) for v in prox] if np.isfinite(prox).all() else "—"
                    print(name, np.round(force, 3), raw, hex(int(code)))
        if not ready:
            raise SystemExit("DDS feedback check failed. No command sent.")
        if args.send:
            try:
                hands[0].send(args.target, args.speed)
            except RuntimeError as error:
                raise SystemExit(str(error)) from error
            print("Published one target. Motion completion is not confirmed.")


if __name__ == "__main__":
    main()
