"""Source-only supervised objectives and portable, resumable training.

Synthetic event corruptions teach ranking, never experimental feasibility.
"""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import time

import numpy as np
import torch
from torch.nn import functional as F

from .data import ReactionDataset
from .model import MechanismModel, ModelConfig


INPUT_KEYS = ("atomic_numbers", "atom_stereo", "atom_stereo_verified_mask", "component_id", "coordinates", "frames",
              "frame_quality", "geometry_mask", "modality_mask", "orbital_direction_mask",
              "esp", "esp_mask", "steric", "steric_mask", "orbital", "orbital_mask")
DELTAS = (-2, -1, 1, 2)


def tensor_input(record, device="cpu"):
    """An explicit allowlist prevents BE/target tensors entering the encoder."""
    source = {key: torch.as_tensor(np.array(record["source"][key], copy=True), device=device)[None]
              for key in INPUT_KEYS if key in record["source"]}
    for key in ("esp", "steric", "orbital", "coordinates", "frames"):
        source[key] = source[key].float()
    n = len(record["source"]["atomic_numbers"])
    condition = record.get("condition", {})
    inputs = {"source": source, "atom_mask": torch.ones(1, n, device=device, dtype=torch.bool),
            "temperature_kelvin": torch.tensor([condition.get("temperature_kelvin", 0)], device=device),
            "temperature_mask": torch.tensor([condition.get("temperature_mask", False)], device=device)}
    values = record.get("conditions", condition.get("conditions"))
    mask = record.get("condition_mask", condition.get("condition_mask"))
    if values is not None:
        values, mask = np.asarray(values), np.asarray(mask)
        if values.ndim != 1 or mask.shape != values.shape or not np.isin(mask, (0, 1)).all():
            raise ValueError("Extra conditions require a vector and explicit matching boolean mask")
        if not np.isfinite(values[mask.astype(bool)]).all():
            raise ValueError("Known extra conditions must be finite")
        inputs["conditions"] = torch.as_tensor(np.where(mask, values, 0), device=device, dtype=torch.float32)[None]
        inputs["condition_mask"] = torch.as_tensor(mask, device=device, dtype=torch.bool)[None]
    elif mask is not None:
        raise ValueError("condition_mask without conditions")
    return inputs


def edit_tuples(event):
    return [(int(e.i), int(e.j), int(e.delta)) for e in event.edits]


def edit_tensor(edits, device):
    values = torch.tensor(edits, device=device, dtype=torch.long).reshape(1, -1, 3)
    return values, torch.ones(values.shape[:2], device=device, dtype=torch.bool)


def candidate_edits(be, centers=None):
    """BE supplies external prefix bounds, not learned input features.

    Prefixes need not conserve electrons; only complete committed events do.
    V1 accepts integral bond orders 0..3 and nonbonding electron counts 0..8.
    """
    n = len(be)
    centers = range(n) if centers is None else sorted(set(int(i) for i in centers))
    actions = []
    for i in centers:
        for j in centers:
            if j < i:
                continue
            bound = 8 if i == j else 3
            for delta in DELTAS:
                if 0 <= be[i, j] + delta <= bound:
                    actions.append((i, j, delta))
    return actions


def prefix_matrix(be, prefix):
    result = np.array(be, copy=True)
    for i, j, delta in prefix:
        result[i, j] += delta
        if i != j:
            result[j, i] += delta
    return result


def canonical_candidates(be, prefix, centers=None):
    """Shared train/inference action grammar; centers are inference pruning only."""
    candidates = candidate_edits(prefix_matrix(be, prefix), centers)
    if prefix:
        last_pair, last_sign = prefix[-1][:2], np.sign(prefix[-1][2])
        candidates = [x for x in candidates if x[:2] >= last_pair
                      and (x[:2] != last_pair or np.sign(x[2]) == last_sign)]
    return candidates


def _synthetic_alternative(edits, n, rng):
    """Atom permutation preserves electron-change sum, not chemical feasibility."""
    if not edits or n < 2:
        return None
    for _ in range(12):
        permutation = rng.permutation(n)
        changed = sorted((min(int(permutation[i]), int(permutation[j])),
                          max(int(permutation[i]), int(permutation[j])), d) for i, j, d in edits)
        if changed != sorted(edits):
            return changed
    return None


def batch_objective_impl(model, batch, **options):
    from .objectives import batch_objective_impl as implementation
    return implementation(model, batch, **options)


def batch_objective(model, batch, **options):
    """Use model.forward so DDP can track every parameter used in the objective."""
    return model(batch, objective_options=options)


def record_objective(model, record, **options):
    """Compatibility wrapper: the B=1 case uses the SAME batched objective."""
    from .batching import collate_records
    base = model.module if hasattr(model, "module") else model
    batch = collate_records([record], max_atoms=options.get("max_atoms", 256),
                            max_event_edits=base.config.max_event_edits)
    loss, tensors = batch_objective(model, batch, **options)
    metrics = {key: float(value.detach()) for key, value in tensors.items()}
    feasibility = bool(options.get("train_feasibility", False) and record.get("feasibility_mask", False))
    stopping = bool(options.get("train_stop", False) and record.get("is_stop_label") is not None)
    metrics.update(tokens=int(metrics["tokens"]), tokens_correct_teacher_forced=int(metrics["tokens_correct"]),
                   feasibility_supervised=feasibility, stop_supervised=stopping,
                   feasibility_label_used=record.get("feasibility_label") if feasibility else None,
                   stop_label_used=record.get("is_stop_label") if stopping else None,
                   generator_supervised=bool(batch["generator_mask"][0]),
                   ranking_negative_kind="synthetic_atom_permutation")
    return loss, metrics


def read_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    for name in ("train_manifest", "validation_manifest", "test_manifest", "output_dir", "size_index_path"):
        if config.get(name):
            config[name] = str((path.parent / config[name]).resolve())
    return config


def manifest_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_metadata(path):
    """Metadata-only audit does not load large NPZ arrays."""
    groups, feasibility_counts, stop_counts = set(), {0: 0, 1: 0}, {False: 0, True: 0}
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            row = json.loads(line)
            if type(row.get("is_stop_label")) is bool:
                stop_counts[row["is_stop_label"]] += 1
            group = str(row.get("sequence_id", ""))
            if group:
                groups.add(group)
            provenance = row.get("label_provenance", (row.get("metadata") or {}).get("label_provenance", {}))
            if not isinstance(provenance, dict):
                continue
            label = row.get("feasibility_label")
            kind = provenance.get("kind")
            if kind in ("experimental_success", "experimental_failure") and not provenance.get("is_synthetic_negative", False):
                if type(label) is int and label in (0, 1) and label == int(kind == "experimental_success"):
                    feasibility_counts[label] += 1
    return groups, feasibility_counts, stop_counts


CHECKPOINT_SCHEMA = "synart_mech_tri_physics_batch_v2"


def save_checkpoint(path, model, optimizer, *, config, progress, fingerprint,
                    world_size=1, rank_rng=None, parameter_count=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if rank_rng is None:
        rank_rng = [{"torch": torch.get_rng_state(), "python": random.getstate(),
                     "cuda": torch.cuda.get_rng_state() if next(model.parameters()).is_cuda else None}]
    value = {"schema": CHECKPOINT_SCHEMA, "model_config": model.config.to_dict(),
             "model": model.state_dict(), "optimizer": optimizer.state_dict(),
             "config": config, "progress": progress, "manifest_sha256": fingerprint,
             "world_size": world_size, "batch_size": config.get("batch_size", 1),
             "accumulation_steps": config.get("accumulation_steps", 8),
             "rank_rng": rank_rng, "parameter_count": parameter_count,
             "feasibility_calibrated": False,
             "supervision": {"feasibility_labels_seen": progress.get("feasibility_labels_seen", {}),
                             "stop_labels_seen": progress.get("stop_labels_seen", {})}}
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def load_model(checkpoint, device="cpu"):
    value = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if value.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError(f"Checkpoint schema incompatible with batch_v2: found {value.get('schema')!r}, "
                         f"expected {CHECKPOINT_SCHEMA!r}. Directory/preset labels such as v0.3 "
                         "do not identify checkpoint schema; incompatible weights cannot be silently loaded.")
    model = MechanismModel(ModelConfig.from_dict(value["model_config"])).to(device)
    model.load_state_dict(value["model"], strict=True)
    return model, value


def train(config, resume=None, weights_only=False):
    from .trainer import train as batch_train
    return batch_train(config, resume, weights_only)


def _evaluation_collective_error(error, *, phase, world, rank, collective_device):
    """All ranks rendezvous even when a shard has no records or one load fails.

    This handles Python/data/model exceptions, not a killed process or failed
    communicator; those remain subject to the process-group timeout.
    """
    import torch.distributed as dist
    if world == 1:
        if error is not None:
            raise error
        return
    failed = torch.tensor(int(error is not None), device=collective_device, dtype=torch.int32)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    if failed.item():
        messages = [None] * world
        local = None if error is None else f"rank {rank}: {type(error).__name__}: {error}"
        dist.all_gather_object(messages, local)
        detail = "; ".join(message for message in messages if message is not None)
        raise RuntimeError(f"Distributed evaluation failed during {phase}: {detail}") from error


def _evaluation_signature(center_top_k):
    """Fixed objective definition: comparable across resume, batch size and ranks."""
    return {
        "implementation": "full_canonical_teacher_forced_v1",
        "candidate_mode": "full",
        "precision": "fp32",
        "allow_tf32": False,
        "center_top_k": center_top_k,
        "objective": {
            "seed": 0, "center_weight": 0.2, "ranking_weight": 0.2,
            "train_feasibility": False, "feasibility_weight": 1.0,
            "train_stop": False, "stop_weight": 1.0,
        },
    }


def evaluate_distributed(checkpoint, manifest, *, device="cpu", world=1, rank=0,
                         limit=None, batch_size=1, max_atoms=256, model=None,
                         center_top_k=32):
    """Evaluate a complete/limited manifest once across disjoint rank shards.

    The caller owns process-group initialization and CUDA device selection. A
    supplied live model is reused (DDP is unwrapped); no second CUDA copy is
    loaded. Unequal/empty shards never perform a DDP forward. Every rank gets
    the same globally reduced report. Training/evaluation module modes and
    Python/NumPy/Torch RNG states are restored, including on ordinary errors.

    limit=None means every record; zero is rejected rather than silently
    standing for full data. Metrics use the complete canonical candidate set.
    """
    import torch.distributed as dist
    from .batching import collate_records
    if isinstance(world, bool) or not isinstance(world, int) or world < 1:
        raise ValueError("world must be a positive integer")
    if isinstance(rank, bool) or not isinstance(rank, int) or not 0 <= rank < world:
        raise ValueError("rank must be an integer in [0, world)")
    if world > 1:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("Distributed evaluation requires an initialized process group")
        if dist.get_world_size() != world or dist.get_rank() != rank:
            raise ValueError("Evaluation world/rank disagree with the initialized process group")
    collective_device = (torch.device("cuda", torch.cuda.current_device())
                         if world > 1 and "nccl" in str(dist.get_backend()).lower()
                         else torch.device("cpu"))

    # Exchange argument errors before any rank begins loading/evaluating a shard.
    error = None
    try:
        for name, value in (("batch_size", batch_size), ("max_atoms", max_atoms),
                            ("center_top_k", center_top_k)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"Evaluation {name} must be a positive integer")
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
            raise ValueError("Evaluation limit must be a positive integer or None for full data")
        requested_device = torch.device(device)
        if requested_device.type not in ("cpu", "cuda"):
            raise ValueError("Evaluation supports cpu or cuda devices")
        cuda_devices = ([requested_device.index if requested_device.index is not None
                         else torch.cuda.current_device()] if requested_device.type == "cuda" else [])
    except Exception as caught:
        error = caught
    _evaluation_collective_error(error, phase="arguments", world=world, rank=rank,
                                 collective_device=collective_device)

    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    matmul_precision = torch.get_float32_matmul_precision()
    tf32_enabled = torch.backends.cuda.matmul.allow_tf32
    base, module_modes = None, []
    try:
        # Isolate checkpoint model construction too: initialization consumes RNG.
        with torch.random.fork_rng(devices=cuda_devices):
            error, checkpoint_metadata = None, {}
            try:
                if model is None:
                    if checkpoint is None:
                        raise ValueError("Provide a checkpoint or a live model for evaluation")
                    base, checkpoint_metadata = load_model(checkpoint, requested_device)
                else:
                    base = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
                torch.set_float32_matmul_precision("highest")
                torch.backends.cuda.matmul.allow_tf32 = False
                parameter = next(base.parameters())
                actual_device = parameter.device
                if (actual_device.type != requested_device.type or
                    (requested_device.index is not None and actual_device.index != requested_device.index)):
                    raise ValueError(f"Live model is on {actual_device}, evaluation requested {requested_device}")
                if any(value.is_floating_point() and value.dtype != torch.float32 for value in base.parameters()):
                    raise ValueError("Fixed fp32 evaluation requires fp32 model parameters; no implicit weight casting")
                module_modes = [(module, module.training) for module in base.modules()]
                base.eval()
                dataset = ReactionDataset(manifest)
                dataset_records = len(dataset)
                count = dataset_records if limit is None else min(dataset_records, limit)
                if count < 1:
                    raise ValueError("Evaluation manifest must contain at least one record")
                fingerprint = manifest_hash(manifest)
                signature = _evaluation_signature(center_top_k)
            except Exception as caught:
                error = caught
            _evaluation_collective_error(error, phase="setup", world=world, rank=rank,
                                         collective_device=collective_device)
            if world > 1:
                # Different manifests/limits could otherwise create different
                # numbers of collective rounds and a deadlock or invalid report.
                identity = (fingerprint, dataset_records, count, batch_size, max_atoms, signature,
                            base.config.to_dict(), checkpoint_metadata.get("progress", {}))
                identities = [None] * world
                dist.all_gather_object(identities, identity)
                if any(item != identities[0] for item in identities[1:]):
                    raise ValueError("Ranks disagree on evaluation manifest/configuration/checkpoint progress")

            keys = ("loss_sum", "weight", "tokens", "tokens_correct", "center_hits", "center_total")
            totals = torch.zeros(len(keys) + 1, dtype=torch.float64, device=collective_device)
            indices = range(rank, count, world)
            largest_shard = (count + world - 1) // world
            rounds = (largest_shard + batch_size - 1) // batch_size
            options = dict(signature["objective"], candidate_mode="full", max_atoms=max_atoms,
                           center_top_k=center_top_k)
            with torch.inference_mode(), torch.autocast(device_type=actual_device.type, enabled=False):
                for round_index in range(rounds):
                    error = None
                    start = round_index * batch_size
                    batch_indices = list(indices[start:start + batch_size])
                    try:
                        if batch_indices:
                            records = [dataset[index] for index in batch_indices]
                            batch = collate_records(records, max_atoms=max_atoms,
                                                    max_event_edits=base.config.max_event_edits)
                            _, metrics = batch_objective(base, batch, **options)
                            values = torch.stack([torch.as_tensor(metrics[key], device=actual_device).detach()
                                                  .to(dtype=torch.float64).reshape(()) for key in keys])
                            if not torch.isfinite(values).all().item():
                                raise ValueError("Non-finite full-candidate evaluation metric")
                            totals[:len(keys)] += values.to(collective_device)
                            totals[-1] += len(batch_indices)
                    except Exception as caught:
                        error = caught
                    _evaluation_collective_error(error, phase=f"batch round {round_index}",
                                                 world=world, rank=rank,
                                                 collective_device=collective_device)
            if world > 1:
                dist.all_reduce(totals, op=dist.ReduceOp.SUM)
            values = dict(zip((*keys, "evaluated_records"), totals.cpu().tolist()))
            evaluated = int(round(values["evaluated_records"]))
            if evaluated != count or not math.isclose(values["weight"], count, rel_tol=0, abs_tol=1e-6):
                raise RuntimeError("Evaluation coverage/weight mismatch: records were lost or duplicated")
            report = {
                "records": evaluated, "evaluated_records": evaluated,
                "dataset_records": dataset_records, "full_dataset": evaluated == dataset_records,
                "manifest_sha256": fingerprint,
                "mean_loss": values["loss_sum"] / max(1., values["weight"]),
                "teacher_forced_token_accuracy": values["tokens_correct"] / max(1., values["tokens"]),
                "center_recall_at_k": (values["center_hits"] / values["center_total"]
                                       if values["center_total"] else None),
                "center_top_k": center_top_k, "candidate_mode": "full",
                "evaluation_signature": signature,
                "metric_totals": values,
                "scope": ("full canonical candidate teacher-forced diagnostic, "
                          "not free-generation accuracy or calibrated feasibility"),
            }
            for key in ("epoch", "optimizer_step"):
                if key in checkpoint_metadata.get("progress", {}):
                    report[key] = checkpoint_metadata["progress"][key]
            return report
    finally:
        # Restore individual flags, not just root.train(): mixed frozen/eval
        # submodule modes must survive a validation call without modification.
        for module, training in module_modes:
            module.training = training
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.set_float32_matmul_precision(matmul_precision)
        torch.backends.cuda.matmul.allow_tf32 = tf32_enabled


def evaluate(checkpoint, manifest, *, device="cpu", limit=100, batch_size=2, max_atoms=256,
             center_top_k=32):
    """Single-process compatibility entry; use limit=None for complete evaluation."""
    return evaluate_distributed(checkpoint, manifest, device=device, world=1, rank=0,
                                limit=limit, batch_size=batch_size, max_atoms=max_atoms,
                                center_top_k=center_top_k)
