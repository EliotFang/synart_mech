"""Bounded, user-invoked throughput measurement. Never defaults to a full run."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

REPOSITORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def nonnegative_int(value):
    value = int(value)
    if value < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--limit", type=int, choices=(10, 100, 1000), default=10,
                        help="Maximum real records for exactly one epoch; default: 10")
    parser.add_argument("--dataset-records", type=positive_int, required=True,
                        help="Actual full-dataset record count for extrapolation; no private dataset default")
    parser.add_argument("--estimate-epochs", type=positive_int, nargs="+", default=[1],
                        help="Epoch totals to estimate; default: one epoch")
    parser.add_argument("--device", help="Optional explicit override, e.g. cpu or cuda")
    parser.add_argument("--batch-size", type=positive_int)
    parser.add_argument("--num-workers", type=nonnegative_int)
    parser.add_argument("--cpu-threads", type=positive_int)
    parser.add_argument("--candidate-mode", choices=("sampled", "full"))
    parser.add_argument("--output", type=Path,
                        help="New JSON report; default: reports/batch_benchmark_TIMESTAMP.json")
    args = parser.parse_args(argv)
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("This bounded estimator is single-process. Use train under torchrun for DDP; do not infer multi-GPU scaling from it.")

    from synart_mech.learning import read_config, train
    import torch

    stamp = time.strftime("%Y%m%d_%H%M%S") + "_" + str(os.getpid())
    output = (args.output or REPOSITORY / "reports" / f"batch_benchmark_{stamp}.json").resolve()
    run_dir = output.parent / (output.stem + "_run")
    if output.exists() or run_dir.exists():
        parser.error("Report/run directory already exists. Choose a new --output; benchmark never reuses an old run.")
    config = read_config(args.config)
    config.update(max_records=args.limit, epochs=1, max_steps=0,
                  output_dir=str(run_dir), write_checkpoint=False,
                  save_every_steps=0, validation_manifest=None)
    for name in ("device", "batch_size", "num_workers", "cpu_threads", "candidate_mode"):
        value = getattr(args, name)
        if value is not None:
            config[name] = value
    if str(config.get("device", "cpu")) == "cpu":
        config["precision"] = "fp32"
    if args.num_workers is not None:
        config.pop("data_workers", None)
    output.parent.mkdir(parents=True, exist_ok=True)
    device = str(config.get("device", "cpu"))
    started = time.perf_counter()
    result = train(config)
    total_elapsed = time.perf_counter() - started
    seen = int(result.get("samples_seen", 0))
    training_elapsed = float(result.get("elapsed_seconds", 0))
    if not 0 <= seen <= args.limit:
        raise RuntimeError(f"Bounded benchmark expected 0..{args.limit} real samples, received {seen}")
    if not math.isfinite(training_elapsed) or training_elapsed <= 0:
        raise RuntimeError("Training did not return a positive elapsed_seconds")

    complete = seen > 0 and bool(result.get("completed_requested_epochs", False)) and not bool(result.get("interrupted", False))
    rates = {
        "training_real_samples_per_second": seen / training_elapsed,
        "end_to_end_real_samples_per_second": seen / total_elapsed,
    }
    estimates = []
    if complete:
        for epochs in args.estimate_epochs:
            training_seconds = args.dataset_records * epochs / rates["training_real_samples_per_second"]
            wall_seconds = args.dataset_records * epochs / rates["end_to_end_real_samples_per_second"]
            estimates.append({"epochs": epochs,
                              "training_seconds": training_seconds,
                              "training_days": training_seconds / 86400,
                              "training_weeks": training_seconds / 604800,
                              "end_to_end_scaled_seconds": wall_seconds,
                              "end_to_end_scaled_days": wall_seconds / 86400})
    gpu = None
    if device.startswith("cuda") and torch.cuda.is_available():
        index = torch.device(device).index
        index = torch.cuda.current_device() if index is None else index
        properties = torch.cuda.get_device_properties(index)
        gpu = {"name": properties.name, "total_memory_bytes": properties.total_memory}
    report = {
        "schema": "synart_mech_bounded_batch_benchmark_v1",
        "requested_limit": args.limit, "real_samples_seen": seen,
        "completed_bounded_epoch": complete,
        "assumed_full_dataset_records": args.dataset_records,
        "training_elapsed_seconds": training_elapsed,
        "end_to_end_elapsed_seconds": total_elapsed,
        "parameter_count": result.get("parameter_count"),
        "peak_cuda_memory_bytes": result.get("peak_cuda_memory_bytes"),
        "throughput": rates, "estimates": estimates,
        "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                    "torch": torch.__version__, "torch_cuda_build": torch.version.cuda,
                    "device": device, "gpu": gpu, "world_size": 1},
        "effective_config": config, "training_result": result,
        "run_directory": str(run_dir),
        "scope": "Measured bounded throughput; no validation, generation accuracy or full-dataset benchmark.",
        "limitations": [
            "10/100/1000 records may not represent the atom counts, event lengths and token lengths of the full dataset.",
            "Initialization, compilation, disk cache and data loading affect these short runs; compare 100 and 1000 before budgeting.",
            "Linear extrapolation is an estimate, not a runtime guarantee or multi-GPU scaling prediction.",
            "Sampled-candidate training loss/accuracy is not full-candidate or free-generation accuracy.",
            "Checkpoint writing and validation are disabled; real training that enables them adds overhead.",
            "Peak CUDA allocated memory is not necessarily total GPU reserved memory or total device usage.",
        ],
    }
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(output), "samples": seen, "estimates": estimates}, indent=2))
    if not complete:
        raise SystemExit("Run was interrupted/incomplete; report saved without full-dataset time estimates.")


if __name__ == "__main__":
    main()

