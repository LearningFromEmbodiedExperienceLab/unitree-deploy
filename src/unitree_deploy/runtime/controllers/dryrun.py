import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from unitree_deploy.policy.base_policy import create_policy_session
from unitree_deploy.runtime.controllers.checkpoints import RuntimeConfig, resolve_policy_yaml
from unitree_deploy.utils.terminal_status import color
from unitree_deploy.utils.yaml_utils import load_yaml


WARMUP_RUNS = 100
TIMED_RUNS = 1000


def styled(text: str, style: str) -> str:
    return color(text, style) if sys.stdout.isatty() else text


def benchmark_model(path: Path, output: str, providers) -> None:
    session = create_policy_session(path, providers)
    active = session.get_providers()
    if providers:
        first = providers[0]
        requested = first[0] if isinstance(first, tuple) else first
        if requested not in active:
            raise RuntimeError(f"{path}: {requested} did not initialize (active providers: {active})")

    inputs = {}
    types = {"tensor(float)": np.float32, "tensor(float16)": np.float16,
             "tensor(int64)": np.int64, "tensor(int32)": np.int32, "tensor(bool)": np.bool_}
    for item in session.get_inputs():
        shape = list(item.shape)
        if shape and not isinstance(shape[0], int):
            shape[0] = 1  # One robot per inference.
        if not all(isinstance(dim, int) for dim in shape) or item.type not in types:
            raise ValueError(f"Unsupported dryrun input {item.name}: {item.type} {item.shape}")
        inputs[item.name] = np.zeros(shape, dtype=types[item.type])

    outputs = [output]
    for _ in range(WARMUP_RUNS):
        session.run(outputs, inputs)
    elapsed_ms = np.empty(TIMED_RUNS)
    for i in range(elapsed_ms.size):
        start = perf_counter_ns()
        session.run(outputs, inputs)
        elapsed_ms[i] = (perf_counter_ns() - start) / 1e6
    print(f"{styled(path.name, 'cyan')} | providers={','.join(active)} | "
          f"warmup={WARMUP_RUNS} samples={elapsed_ms.size}")
    metrics = [
        ("mean", elapsed_ms.mean(), "green"),
        ("p50", np.median(elapsed_ms), "green"),
        ("p95", np.percentile(elapsed_ms, 95), "yellow"),
        ("max", elapsed_ms.max(), "magenta"),
    ]
    print("  ".join(f"{label}=" + styled(f"{value:.3f} ms", style) for label, value, style in metrics))


def benchmark_inference(config: RuntimeConfig) -> None:
    if config.multi_ckpt is None:
        paths = [resolve_policy_yaml(Path.cwd(), str(config.ckpt_dir.expanduser()))]
    else:
        manifest = config.multi_ckpt.expanduser().resolve()
        paths = [resolve_policy_yaml(manifest.parent, spec) for spec in load_yaml(manifest)["ckpts"].values()]
    for path in paths:
        policy = load_yaml(path)
        print(f"{styled('Dryrun ONNX inference', 'bright_blue')} | {path}")
        benchmark_model(path.parent / policy["policy_path"], policy["policy_output_name"], config.providers)
        if "depth_encoder_path" in policy:
            benchmark_model(path.parent / policy["depth_encoder_path"], "depth_image_latent", config.providers)
