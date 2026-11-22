import argparse
from pathlib import Path

from unitree_deploy.config.defaults import DEFAULT_MODE, DEFAULT_NET
from unitree_deploy.policy.base_policy import ExecutionProvider
from unitree_deploy.runtime.controllers.checkpoints import RuntimeConfig


def parse_args() -> RuntimeConfig:
    backends: dict[str, tuple[ExecutionProvider, ...] | None] = {
        "cpu": None,
        "cuda": ("CUDAExecutionProvider",),
        "tensorrt": ("TensorrtExecutionProvider", "CUDAExecutionProvider"),
        "tensorrt-fp16": (
            ("TensorrtExecutionProvider", {"trt_fp16_enable": "1"}),
            "CUDAExecutionProvider",
        ),
    }
    parser = argparse.ArgumentParser(description="Reusable Unitree controller for sim or real robot.")
    parser.add_argument("--mode", choices=("real", "sim"), default=DEFAULT_MODE)
    parser.add_argument("--net", default=DEFAULT_NET, help="DDS network interface. Use lo for local sim.")
    parser.add_argument("--robot", help="Robot name for logs. Defaults to controller.yaml robot.")
    parser.add_argument(
        "--ckpt",
        type=Path,
        help="Policy YAML file or checkpoint directory containing policy.yaml.",
    )
    parser.add_argument(
        "--multi-ckpt",
        type=Path,
        help="YAML manifest containing multiple ckpt directories.",
    )
    parser.add_argument(
        "--state-machine",
        type=Path,
        help="Optional YAML state machine. Uses state_machine.yaml beside the ckpt or multi-ckpt YAML, then the shared ckpt/state_machine.yaml.",
    )
    parser.add_argument("--motion-path", type=Path, help="Local any4hdmi .npz reference for a compatible policy.")
    parser.add_argument(
        "--inference-backend", choices=tuple(backends), default="cpu",
        help="ONNX Runtime policy inference backend (default: cpu).",
    )
    parser.add_argument(
        "--explicit-torque", action="store_true",
        help="Compute and clip PD torque on the host. Default: motor-side PD.",
    )
    parser.add_argument("--dryrun", action="store_true", help="Benchmark ONNX inference with synthetic inputs, then exit.")
    args = parser.parse_args()
    if args.ckpt is None and args.multi_ckpt is None:
        parser.error("one of --ckpt or --multi-ckpt is required")
    if args.motion_path is not None and args.multi_ckpt is not None:
        parser.error("--motion-path requires --ckpt; use motion_path in each policy YAML with --multi-ckpt")

    ckpt_dir = args.ckpt or args.multi_ckpt.expanduser().resolve().parent
    return RuntimeConfig(
        mode=args.mode,
        dryrun=args.dryrun,
        net=args.net,
        ckpt_dir=ckpt_dir,
        robot=args.robot,
        explicit_torque=args.explicit_torque,
        multi_ckpt=args.multi_ckpt,
        state_machine=args.state_machine,
        motion_path=args.motion_path.expanduser().resolve() if args.motion_path is not None else None,
        providers=backends[args.inference_backend],
    )


def main() -> None:
    config = parse_args()
    if config.dryrun:
        from unitree_deploy.runtime.controllers.dryrun import benchmark_inference

        benchmark_inference(config)
        return

    from unitree_deploy.runtime.controllers.policy_controller import Controller, console
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize

    if config.mode == "real":
        console.log(
            "WARNING: Please ensure there are no obstacles around the robot while running controller.py.",
            style="bold red",
        )
        input("Press Enter to continue...")

    if config.net:
        ChannelFactoryInitialize(0, config.net)
    else:
        ChannelFactoryInitialize(0)

    controller = Controller(config)
    try:
        controller.spin()
    finally:
        controller.cleanup()


if __name__ == "__main__":
    main()
