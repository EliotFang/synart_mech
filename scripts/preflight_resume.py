#!/usr/bin/env python3
"""Read-only CPU checkpoint/config preflight in the existing training environment.

Run with plain Python, not torchrun. No training, DDP initialization, feature
loading/recalculation, index building or checkpoint writes occur. An optional
JSON report may contain private paths: keep it outside published source.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Kept explicit for readable reports. A regression test compares this tuple to
# the trainer's actual lock list so changes cannot silently weaken the preflight.
SCHEDULE_KEYS = (
    "seed", "batch_size", "accumulation_steps", "batch_token_budget", "bucket_boundaries",
    "learning_rate", "weight_decay", "max_atoms", "candidate_mode", "center_top_k",
    "hard_negatives", "random_negatives", "max_candidates", "center_weight",
    "ranking_weight", "train_feasibility", "feasibility_weight", "train_stop",
    "stop_weight", "precision", "gradient_clip", "compile_encoder",
)
NOT_CHECKED = [
    "No forward, backward, optimizer step, training or inference was executed.",
    "No distributed communicator or CUDA tensor was created; an optional property probe may initialize the driver.",
    "GPU kernel compatibility, DDP communication, peak memory and throughput are untested.",
    "NPZ contents, full feature-file readability and atom-count cache validity are untested.",
    "No size index was built; a partial-epoch batch cursor is not checked against the sampler length.",
    "Shared-filesystem write permissions, quotas, job scheduling and all-worker I/O are untested.",
    "A compatible load is not a guarantee of error-free training or identical cross-version numerics.",
]


def _digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _scan_manifest(path, path_probe_records):
    """Scan JSON metadata, opening only a bounded prefix of feature paths.

    Feature files are opened and closed without reading NPZ headers or arrays.
    Full JSONL parsing/hash/count/group checks do not modify either input.
    """
    from synart_mech.data import _relative_path
    path = Path(path)
    digest = hashlib.sha256()
    count, paths_checked = 0, 0
    groups, labels, stops = set(), {0: 0, 1: 0}, {False: 0, True: 0}
    with path.open("rb") as stream:
        for line_number, raw in enumerate(stream, 1):
            digest.update(raw)
            text = raw.decode("utf-8-sig").strip()
            if not text or text.startswith("#"):
                continue
            row = json.loads(text)
            if not isinstance(row, dict):
                raise ValueError(f"Manifest line {line_number} is not an object: {path}")
            count += 1
            group = str(row.get("sequence_id", ""))
            if group:
                groups.add(group)
            if type(row.get("is_stop_label")) is bool:
                stops[row["is_stop_label"]] += 1
            provenance = row.get("label_provenance", (row.get("metadata") or {}).get("label_provenance", {}))
            if isinstance(provenance, dict):
                label, kind = row.get("feasibility_label"), provenance.get("kind")
                if (kind in ("experimental_success", "experimental_failure")
                        and not provenance.get("is_synthetic_negative", False)
                        and type(label) is int and label in (0, 1)
                        and label == int(kind == "experimental_success")):
                    labels[label] += 1
            if count <= path_probe_records:
                for key in ("source", "target"):
                    candidate = _relative_path(path.parent, row.get(key))
                    with candidate.open("rb"):
                        pass
                    paths_checked += 1
    if not count:
        raise ValueError(f"Empty manifest: {path}")
    return {"path": str(path), "records": count, "sha256": digest.hexdigest(),
            "feature_paths_opened_without_reading": paths_checked,
            "feature_path_probe_records": min(count, path_probe_records)}, groups, labels, stops


def _read_best_only(directory, checkpoint, validation, *, required, center_top_k):
    """Match resume selection gates without load_best's journal recovery writes."""
    from synart_mech.selection import (BEST_SCHEMA, SELECTION_POLICY, _score,
                                       _validation_identity, _checkpoint_identity)
    from synart_mech.learning import _evaluation_signature
    directory = Path(directory)
    for name in (".best.json.pending", ".best.json.pending.tmp", ".best.pt.pending"):
        if (directory / name).exists():
            raise ValueError("Pending best transaction requires inspection/recovery before preflight; no files were changed")
    metadata_path, weights_path = directory / "best.json", directory / "best.pt"
    if not metadata_path.exists() and not weights_path.exists():
        if required:
            raise ValueError("Full-validation best baseline is required before resume")
        return {"present": False, "required": required}
    if not metadata_path.is_file() or not weights_path.is_file():
        raise ValueError("best.pt and best.json must both exist")
    value = json.loads(metadata_path.read_text(encoding="utf-8"))
    if value.get("schema") != BEST_SCHEMA or value.get("selection_policy") != SELECTION_POLICY:
        raise ValueError("Unsupported best metadata format/policy")
    if _digest(weights_path) != value.get("checkpoint_sha256"):
        raise ValueError("best.pt hash disagrees with best.json")
    if list(_score(value["metrics"])) != value.get("score"):
        raise ValueError("best score disagrees with metrics")
    identity = _validation_identity(value["metrics"])
    if identity != value.get("validation_identity"):
        raise ValueError("best validation identity is inconsistent")
    if value["checkpoint_identity"] != _checkpoint_identity(checkpoint):
        raise ValueError("best belongs to different training data/model/world_size")
    if value["optimizer_step"] > checkpoint["progress"]["optimizer_step"]:
        raise ValueError("best is newer than the resumed checkpoint")
    if validation is None or identity["manifest_sha256"] != validation["sha256"]:
        raise ValueError("Validation manifest changed since best selection")
    if identity.get("center_top_k") != center_top_k:
        raise ValueError("Validation center_top_k differs from best")
    # update_best checks the full identity after the next epoch. Catch an
    # incompatible signature now rather than after a long continuation.
    if identity["evaluation_signature"] != _evaluation_signature(center_top_k):
        raise ValueError("best evaluation signature differs from the current evaluator")
    if identity["dataset_records"] != validation["records"]:
        raise ValueError("best validation record count differs")
    return {"present": True, "required": required, "epoch": value["epoch"],
            "optimizer_step": value["optimizer_step"], "checkpoint_sha256": value["checkpoint_sha256"]}


def _check_optimizer(torch, model, checkpoint, config):
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    # load_state_dict accepts malformed tensor shapes; catch these without step().
    states = 0
    for group in optimizer.param_groups:
        for key in ("lr", "weight_decay"):
            expected = config["learning_rate" if key == "lr" else key]
            if group[key] != expected:
                raise ValueError(f"Optimizer {key} differs from the locked config")
        for parameter in group["params"]:
            state = optimizer.state.get(parameter, {})
            if not state:
                continue  # Some parameters may never have received a gradient.
            states += 1
            for key in ("exp_avg", "exp_avg_sq"):
                tensor = state.get(key)
                if not isinstance(tensor, torch.Tensor) or tensor.shape != parameter.shape:
                    raise ValueError(f"AdamW {key} shape differs from its parameter")
                if tensor.device.type != "cpu" or not torch.isfinite(tensor).all():
                    raise ValueError(f"AdamW {key} is not finite CPU state")
            step = state.get("step")
            if isinstance(step, torch.Tensor):
                if step.numel() != 1 or not torch.isfinite(step).all() or step.item() < 0:
                    raise ValueError("Invalid AdamW step counter")
            elif not isinstance(step, (int, float)) or step < 0:
                raise ValueError("Missing/invalid AdamW step counter")
            if group.get("amsgrad"):
                maximum = state.get("max_exp_avg_sq")
                if not isinstance(maximum, torch.Tensor) or maximum.shape != parameter.shape:
                    raise ValueError("Invalid AdamW AMSGrad state shape")
    if checkpoint["progress"]["optimizer_step"] and not states:
        raise ValueError("Nonzero optimizer_step but AdamW has no parameter state")
    return {"loaded": True, "parameters_with_state": states,
            "parameter_groups": len(optimizer.param_groups), "optimizer_step_executed": False}


def _runtime_environment(torch, config, world_size, probe_cuda):
    """Build/platform checks and optional CUDA properties; never CUDA tensors."""
    device = torch.device(config["device"])
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Training supports CPU or CUDA")
    backend = None
    if world_size > 1:
        from synart_mech.runtime import resolve_distributed_backend
        backend = resolve_distributed_backend(device.type, config.get("ddp_backend"))
    environment = {"python": platform.python_version(), "platform": platform.system(),
                   "torch": str(torch.__version__), "torch_cuda_build": torch.version.cuda,
                   "distributed_available": torch.distributed.is_available(),
                   "gloo_available": torch.distributed.is_gloo_available(),
                   "nccl_available": torch.distributed.is_nccl_available(),
                   "requested_device": str(device), "resolved_ddp_backend": backend,
                   "cuda_probe_requested": bool(probe_cuda)}
    if not probe_cuda:
        return environment
    available, count = torch.cuda.is_available(), torch.cuda.device_count()
    environment.update(cuda_available=available, cuda_device_count=count)
    if device.type != "cuda":
        return environment  # A CPU experiment does not require CUDA hardware.
    if not available:
        raise ValueError("CUDA was requested, but --probe-cuda found CUDA unavailable")
    indices = list(range(world_size)) if world_size > 1 else [device.index or 0]
    if count < world_size or max(indices) >= count:
        raise ValueError("Visible CUDA device count is insufficient for --world-size/requested device")
    devices = []
    for index in indices:
        properties = torch.cuda.get_device_properties(index)
        # CUDA native bf16 requires Ampere or newer (compute capability >= 8).
        # Do not call is_bf16_supported's emulation fallback: it can allocate a
        # tensor on older PyTorch releases, violating this tool's read-only scope.
        native_bf16 = properties.major >= 8 and torch.version.cuda is not None
        if config["precision"] == "bf16" and not native_bf16:
            raise ValueError(f"CUDA device {index} lacks native bf16 support; retain an fp32 run configuration")
        devices.append({"index": index, "name": properties.name,
                        "compute_capability": [properties.major, properties.minor],
                        "total_memory_bytes": properties.total_memory,
                        "native_bf16_architecture": native_bf16})
    environment["selected_cuda_devices"] = devices
    return environment

def preflight(checkpoint_path, config_path, *, world_size, expect_epoch=None,
              stage="resume", path_probe_records=8, probe_cuda=False):
    if type(world_size) is not int or world_size < 1:
        raise ValueError("world_size must be a positive integer")
    if stage not in ("baseline", "resume"):
        raise ValueError("stage must be baseline or resume")
    if type(path_probe_records) is not int or path_probe_records < 0:
        raise ValueError("path_probe_records must be nonnegative")
    if expect_epoch is not None and (type(expect_epoch) is not int or expect_epoch < 0):
        raise ValueError("expect_epoch must be nonnegative")
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise ValueError("Run preflight once with plain Python, not torchrun")
    try:
        import torch
    except (ImportError, OSError) as error:
        raise RuntimeError(
            "Cannot import PyTorch in this environment. Missing runtime libraries "
            "(for example CUDA/cuDNN/CUPTI) or a mismatched environment can cause this. "
            "Use the original training interpreter, retain its CUDA_HOME/LD_LIBRARY_PATH, "
            "and source gpu_env.sh where applicable. Preflight installs nothing. "
            f"Original error: {error}"
        ) from error
    import numpy as np
    from synart_mech.learning import CHECKPOINT_SCHEMA, read_config
    from synart_mech.model import MechanismModel, ModelConfig
    from synart_mech.trainer import _resolved_config
    if torch.distributed.is_initialized():
        raise ValueError("Preflight must run outside an initialized process group")
    config_path, checkpoint_path = Path(config_path).resolve(), Path(checkpoint_path).resolve()
    config = _resolved_config(read_config(config_path))
    if stage == "resume" and not config["write_checkpoint"] and config.get("validation_manifest"):
        raise ValueError("Checkpoint-free benchmark must omit validation_manifest")
    environment = _runtime_environment(torch, config, world_size, probe_cuda)
    environment["numpy"] = np.__version__
    fingerprint = _digest(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError(f"Incompatible checkpoint schema; expected {CHECKPOINT_SCHEMA}")
    if checkpoint.get("world_size") != world_size:
        raise ValueError("Checkpoint world_size differs from --world-size")
    mismatches = [key for key in SCHEDULE_KEYS if checkpoint["config"].get(key) != config.get(key)]
    if mismatches:
        raise ValueError("Resume requires unchanged settings: " + ", ".join(mismatches))
    progress = checkpoint["progress"]
    for key in ("epoch", "batch_cursor", "optimizer_step", "effective_records"):
        if type(progress.get(key)) is not int or progress[key] < 0:
            raise ValueError(f"Invalid checkpoint progress.{key}")
    if expect_epoch is not None and (progress["epoch"] != expect_epoch or progress["batch_cursor"] != 0):
        raise ValueError("Checkpoint is not at the requested completed epoch boundary")
    if stage == "resume" and config["epochs"] <= progress["epoch"]:
        raise ValueError("Requested total epochs must exceed the saved epoch for resume")
    if stage == "resume" and config["max_steps"] and config["max_steps"] <= progress["optimizer_step"]:
        raise ValueError("max_steps would stop resume before any new training")
    train, groups, labels, stops = _scan_manifest(config["train_manifest"], path_probe_records)
    if checkpoint["manifest_sha256"] != train["sha256"]:
        raise ValueError("Training manifest hash changed")
    effective = min(train["records"], config["max_records"] or train["records"])
    if progress["effective_records"] != effective:
        raise ValueError("effective_records/max_records changed")
    if config["train_feasibility"] and not all(labels.values()):
        raise ValueError("Feasibility training needs experimental labels from both classes")
    if config["train_stop"] and not all(stops.values()):
        raise ValueError("STOP training needs explicit labels from both classes")
    validation = None
    if config.get("validation_manifest"):
        validation, val_groups, _, _ = _scan_manifest(config["validation_manifest"], path_probe_records)
        if groups & val_groups:
            raise ValueError("Training/validation sequence_id overlap")
    elif config["require_best_on_resume"]:
        raise ValueError("require_best_on_resume needs validation_manifest")
    model_values = dict(config.get("model", {}))
    model_values["activation_checkpointing"] = config["activation_checkpointing"]
    model_config = ModelConfig.from_dict(model_values, preset=config.get("model_preset"))
    saved_config = ModelConfig.from_dict(checkpoint["model_config"])
    if model_config.to_dict() != saved_config.to_dict():
        raise ValueError("Model config differs from checkpoint")
    model = MechanismModel(model_config)  # CPU only, no forward/backward.
    model.load_state_dict(checkpoint["model"], strict=True)
    optimizer = _check_optimizer(torch, model, checkpoint, config)
    rank_rng = checkpoint.get("rank_rng", [])
    if len(rank_rng) != world_size:
        raise ValueError("Checkpoint lacks matching per-rank RNG state")
    for entry in rank_rng:
        torch.Generator(device="cpu").set_state(entry["torch"])
        random.Random().setstate(entry["python"])
        cuda_rng = entry.get("cuda")
        if cuda_rng is not None and (not isinstance(cuda_rng, torch.Tensor)
                                    or cuda_rng.dtype != torch.uint8 or cuda_rng.ndim != 1):
            raise ValueError("Invalid serialized CUDA RNG state")
    best = _read_best_only(config["output_dir"], checkpoint, validation,
                          required=stage == "resume" and config["require_best_on_resume"],
                          center_top_k=config["evaluation_center_top_k"]) if validation else {"checked": False}
    if _digest(checkpoint_path) != fingerprint:
        raise ValueError("Checkpoint changed during preflight; retry after the producing job ends")

    return {"status": "compatible_for_checked_cpu_load", "stage": stage,
            "checkpoint": str(checkpoint_path), "checkpoint_sha256": fingerprint,
            "config": str(config_path), "world_size": world_size,
            "epoch": progress["epoch"], "batch_cursor": progress["batch_cursor"],
            "optimizer_step": progress["optimizer_step"], "requested_total_epochs": config["epochs"],
            "locked_settings_checked": list(SCHEDULE_KEYS), "strict_model_state_load": True,
            "parameter_count": sum(value.numel() for value in model.parameters()),
            "optimizer": optimizer, "rank_rng_states": len(rank_rng), "train_manifest": train,
            "validation_manifest": validation, "effective_records": effective, "best": best,
            "environment": environment, "not_checked": NOT_CHECKED,
            "private_report": "May contain filesystem paths; do not publish with source"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--expect-epoch", type=int)
    parser.add_argument("--stage", choices=("baseline", "resume"), default="resume")
    parser.add_argument("--path-probe-records", type=int, default=8,
                        help="Open source/target files for only this manifest prefix, without reading arrays")
    parser.add_argument("--probe-cuda", action="store_true",
                        help="Check CUDA availability/count/native bf16 properties for CUDA configs; no tensors or DDP")
    parser.add_argument("--output", type=Path, help="Optional PRIVATE JSON report; parent must exist, file must be new")
    args = parser.parse_args()
    report_path = args.output
    if report_path is not None and (report_path.exists() or not report_path.parent.is_dir()):
        parser.error("--output must be a new file in an existing private directory")
    try:
        report = preflight(args.checkpoint, args.config, world_size=args.world_size,
                           expect_epoch=args.expect_epoch, stage=args.stage,
                           path_probe_records=args.path_probe_records, probe_cuda=args.probe_cuda)
        status = 0
    except Exception as error:
        report = {"status": "failed", "error": f"{type(error).__name__}: {error}",
                  "not_checked": NOT_CHECKED, "private_report": "May contain private paths"}
        status = 2
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if report_path is not None:
        with report_path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text + "\n")
    print(text)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
