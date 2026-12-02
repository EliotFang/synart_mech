"""True mini-batch training with optional torchrun DDP and exact batch cursors."""
from __future__ import annotations

from contextlib import nullcontext
from datetime import timedelta
from functools import partial
from itertools import islice
import json
import os
from pathlib import Path
import random
import signal
import shutil
import time
import warnings

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from .batching import BucketBatchSampler, collate_records
from .data import ReactionDataset
from .runtime import resolve_distributed_backend
from .model import MechanismModel, ModelConfig

SUM_METRICS = ("loss_sum", "weight", "policy_sum", "center_sum", "ranking_sum",
               "feasibility_sum", "stop_sum", "tokens", "tokens_correct",
               "center_hits", "center_total", "feasibility_0", "feasibility_1", "stop_0", "stop_1")


class _LimitedDataset:
    def __init__(self, dataset, count):
        self.dataset, self.count = dataset, count
    def __len__(self):
        return self.count
    def __getitem__(self, index):
        return self.dataset[index]


class _RemainingBatches:
    def __init__(self, sampler, start):
        self.sampler, self.start = sampler, start
    def __iter__(self):
        return islice(iter(self.sampler), self.start, None)
    def __len__(self):
        return max(0, len(self.sampler) - self.start)


def _resolved_config(supplied):
    config = dict(supplied)
    config.setdefault("activation_checkpointing", config.get("model", {}).get("activation_checkpointing", False))
    defaults = dict(device="cpu", precision="fp32", seed=2026, epochs=1, max_steps=0,
                    batch_size=1, accumulation_steps=8, batch_token_budget=0,
                    bucket_boundaries=[64, 128, 256], cpu_threads=4, max_atoms=256,
                    max_records=0, pin_memory=True, prefetch_factor=2, persistent_workers=False,
                    learning_rate=3e-4, weight_decay=.01, gradient_clip=1.,
                    save_every_steps=200, candidate_mode="sampled", center_top_k=32,
                    hard_negatives=32, random_negatives=16, max_candidates=256,
                    center_weight=.2, ranking_weight=.2, train_feasibility=False,
                    feasibility_weight=1., train_stop=False, stop_weight=1.,
                    compile_encoder=False, activation_checkpointing=False, write_checkpoint=True)
    for key, value in defaults.items():
        config.setdefault(key, value)
    config.setdefault("num_workers", config.get("data_workers", 0))
    config.setdefault("multiprocessing_context", "spawn")
    config.setdefault("save_best", True)
    config.setdefault("require_best_on_resume", False)
    config.setdefault("evaluation_center_top_k", 32)
    for name in ("batch_size", "accumulation_steps", "cpu_threads", "max_atoms", "epochs"):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name in ("max_records", "max_steps", "batch_token_budget", "num_workers"):
        if type(config[name]) is not int or config[name] < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if config["precision"] not in ("fp32", "bf16"):
        raise ValueError("precision must be fp32 or bf16")
    if config["candidate_mode"] not in ("sampled", "full"):
        raise ValueError("candidate_mode must be sampled or full")
    validation_limit = config.get("validation_limit", 100)
    if validation_limit is not None and (type(validation_limit) is not int or validation_limit < 1):
        raise ValueError("validation_limit must be a positive integer or null for full validation; zero is invalid")
    for key in ("save_best", "require_best_on_resume"):
        if type(config[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    return config


def _trim_resumed_logs(directory, optimizer_step):
    """Archive unsaved log tails before appending a restarted checkpoint segment."""
    for name in ("metrics.jsonl", "validation.jsonl"):
        path = directory / name
        if not path.exists():
            continue
        temporary = path.with_name(path.name + ".resume.tmp")
        changed = False
        with path.open(encoding="utf-8") as source, temporary.open("w", encoding="utf-8") as destination:
            for line in source:
                try:
                    keep = json.loads(line)["optimizer_step"] <= optimizer_step
                except (ValueError, KeyError, TypeError):
                    keep = False  # A crash can leave a partial final JSON line.
                if keep:
                    destination.write(line if line.endswith("\n") else line + "\n")
                else:
                    changed = True
        if changed:
            archive = path.with_name(f"{path.stem}.pre_resume_{time.time_ns()}.jsonl")
            shutil.copyfile(path, archive)
            os.replace(temporary, path)
        else:
            temporary.unlink()

def _rank_zero_call(action, world, rank):
    """Propagate filesystem/selection failure before any rank starts more work."""
    result, error = None, None
    if rank == 0:
        try:
            result = action()
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}"
    if world > 1:
        payload = [error]
        dist.broadcast_object_list(payload, src=0)
        error = payload[0]
    if error is not None:
        raise RuntimeError(f"Rank-zero operation failed: {error}")
    return result

def _sync_stop_request(stop, device, world):
    """Return a collective control-flow snapshot without clearing new signals.

    A signal handler may set stop["requested"] while the collective runs. Never
    overwrite that sticky local request with a stale false result. Callers use
    the returned immutable snapshot for the current save/break/validation branch;
    a signal arriving later is handled at the next shared synchronization point.
    """
    flag = torch.tensor(int(bool(stop["requested"])), device=device)
    if world > 1:
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    requested = bool(flag.item())
    if requested:
        stop["requested"] = True
    return requested

def _rng_state(device):
    return {"torch": torch.get_rng_state(), "python": random.getstate(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def _restore_rng(value, device):
    torch.set_rng_state(value["torch"])
    random.setstate(value["python"])
    if value.get("cuda") is not None and device.type == "cuda":
        torch.cuda.set_rng_state(value["cuda"], device)


def train(supplied_config, resume=None, weights_only=False):
    from .learning import load_model, save_checkpoint, manifest_hash, manifest_metadata, evaluate_distributed
    config = _resolved_config(supplied_config)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0")) if world > 1 else 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    requested = str(config["device"])
    if requested.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; choose device=cpu for CPU smoke")
        device = torch.device("cuda", local_rank if world > 1 else (torch.device(requested).index or 0))
        torch.cuda.set_device(device)
    else:
        device = torch.device(requested)
        if device.type != "cpu":
            raise ValueError("This training loop supports CPU or CUDA")
    if config["precision"] == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("CUDA device lacks bf16 support; select fp32")
    owns_group = False
    if world > 1:
        backend = resolve_distributed_backend(device.type, config.get("ddp_backend"))
        if not dist.is_initialized():
            dist.init_process_group(backend=backend, timeout=timedelta(seconds=int(config.get("ddp_timeout_seconds", 180))))
            owns_group = True
        if dist.get_world_size() != world or dist.get_rank() != rank:
            raise ValueError("torchrun environment differs from initialized process group")
    try:
        return _train(config, resume, weights_only, device, world, rank)
    finally:
        if owns_group:
            dist.destroy_process_group()


def _train(config, resume, weights_only, device, world, rank):
    from .learning import load_model, save_checkpoint, manifest_hash, manifest_metadata, evaluate_distributed
    torch.set_num_threads(config["cpu_threads"])
    seed = config["seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    out = Path(config["output_dir"])
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    if world > 1:
        if device.type == "cuda":
            dist.barrier(device_ids=[device.index])
        else:
            dist.barrier()
    if (out / "last.pt").exists() and resume is None:
        raise ValueError("output_dir already contains last.pt; use --resume or a fresh output_dir")
    if weights_only and ((out / "last.pt").exists() or (out / "metrics.jsonl").exists()):
        raise ValueError("weights-only requires a fresh output_dir")
    if weights_only and not resume:
        raise ValueError("weights-only requires a checkpoint")
    dataset = ReactionDataset(config["train_manifest"])
    count = min(len(dataset), config["max_records"] or len(dataset))
    if count < 1:
        raise ValueError("Empty training dataset")
    fingerprint = manifest_hash(config["train_manifest"])
    index_path = Path(config.get("size_index_path") or out / "atom_counts.npz")
    # Rank zero builds a metadata-only index; no feature computation occurs.
    if rank == 0:
        counts = dataset.atom_counts(cache_path=index_path, limit=count)
    if world > 1:
        if device.type == "cuda":
            dist.barrier(device_ids=[device.index])
        else:
            dist.barrier()
    if rank != 0:
        counts = dataset.atom_counts(cache_path=index_path, limit=count)
    if max(counts) > config["max_atoms"]:
        raise ValueError(f"Dataset contains {max(counts)}-atom records above max_atoms={config['max_atoms']}; "
                         "raise the explicit limit/token budget after memory validation. No records were dropped.")
    if config.get("validation_manifest") or config["train_feasibility"] or config["train_stop"]:
        groups, labels, stops = manifest_metadata(config["train_manifest"])
        if config["train_feasibility"] and not all(labels.values()):
            raise ValueError("Feasibility requires experimental labels from BOTH classes")
        if config["train_stop"] and not all(stops.values()):
            raise ValueError("STOP requires explicit true AND false labels")
        if config.get("validation_manifest"):
            val_groups, _, _ = manifest_metadata(config["validation_manifest"])
            if groups & val_groups:
                raise ValueError("Training/validation sequence_id overlap")
    model_values = dict(config.get("model", {}))
    model_values["activation_checkpointing"] = config["activation_checkpointing"]
    model_config = ModelConfig.from_dict(model_values, preset=config.get("model_preset"))
    model = MechanismModel(model_config).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    trainable_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    if rank == 0:
        print(json.dumps({"model_preset": config.get("model_preset", "small/explicit"),
                          "parameter_count": parameter_count, "trainable_parameter_count": trainable_count,
                          "world_size": world, "batch_size_per_rank": config["batch_size"],
                          "accumulation_steps": config["accumulation_steps"]}), flush=True)
    checkpoint = None
    if resume:
        restored, checkpoint = load_model(resume, str(device))
        if checkpoint.get("world_size") != world:
            raise ValueError("Checkpoint world_size differs; single/multi-rank resume is not interchangeable")
        if restored.config.to_dict() != model.config.to_dict():
            raise ValueError("Model config differs from checkpoint")
        model = restored
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    progress = {"epoch": 0, "batch_cursor": 0, "optimizer_step": 0, "samples_seen": 0,
                "effective_records": count, "feasibility_labels_seen": {"0": 0, "1": 0},
                "stop_labels_seen": {"0": 0, "1": 0}}
    if checkpoint is not None and not weights_only:
        if checkpoint["manifest_sha256"] != fingerprint:
            raise ValueError("Manifest changed; resume requires identical data manifest")
        if checkpoint["progress"]["effective_records"] != count:
            raise ValueError("max_records changed during resume")
        schedule_keys = ("seed", "batch_size", "accumulation_steps", "batch_token_budget", "bucket_boundaries",
                         "learning_rate", "weight_decay", "max_atoms", "candidate_mode", "center_top_k",
                         "hard_negatives", "random_negatives", "max_candidates",
                         "center_weight", "ranking_weight", "train_feasibility", "feasibility_weight",
                         "train_stop", "stop_weight", "precision", "gradient_clip", "compile_encoder")
        for key in schedule_keys:
            if checkpoint["config"].get(key) != config.get(key):
                raise ValueError(f"Resume requires unchanged {key}; use a new experiment")
        optimizer.load_state_dict(checkpoint["optimizer"])
        progress = dict(checkpoint["progress"])
        def prepare_resume():
            _trim_resumed_logs(out, progress["optimizer_step"])
            if config.get("validation_manifest"):
                from .selection import validate_best_for_resume
                validate_best_for_resume(out, checkpoint, config["validation_manifest"],
                                         required=config["require_best_on_resume"],
                                         center_top_k=config["evaluation_center_top_k"])
            elif config["require_best_on_resume"]:
                raise ValueError("require_best_on_resume requires validation_manifest")
        _rank_zero_call(prepare_resume, world, rank)
    if config["compile_encoder"]:
        if not hasattr(torch, "compile"):
            warnings.warn("torch.compile unavailable; using eager", RuntimeWarning)
        else:
            try:
                compiled = torch.compile(model.encode, dynamic=True, fullgraph=False)
                object.__setattr__(model, "_compiled_encode", compiled)
            except Exception as error:
                warnings.warn(f"torch.compile setup failed; using eager: {error}", RuntimeWarning)
    wrapped = (DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None,
                       find_unused_parameters=bool(config.get("ddp_find_unused_parameters", True)))
               if world > 1 else model)
    random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    if checkpoint is not None and not weights_only:
        rank_rng = checkpoint.get("rank_rng", [])
        if len(rank_rng) != world:
            raise ValueError("Checkpoint lacks matching per-rank RNG state")
        _restore_rng(rank_rng[rank], device)
    limited = _LimitedDataset(dataset, count)
    sampler = BucketBatchSampler(limited, counts, batch_size=config["batch_size"],
                  token_budget=config["batch_token_budget"], boundaries=tuple(config["bucket_boundaries"]),
                  num_replicas=world, rank=rank, seed=seed, shuffle=True)
    options = {key: config[key] for key in ("max_atoms", "candidate_mode", "center_top_k", "hard_negatives",
                  "random_negatives", "max_candidates", "center_weight", "ranking_weight", "train_feasibility",
                  "feasibility_weight", "train_stop", "stop_weight")}
    write_checkpoint = config["write_checkpoint"]
    if not write_checkpoint and config.get("validation_manifest"):
        raise ValueError("Checkpoint-free benchmark must omit validation_manifest")
    def save():
        if not write_checkpoint:
            return
        local_rng = _rng_state(device)
        rank_rng = [None] * world
        if world > 1:
            dist.all_gather_object(rank_rng, local_rng)
        else:
            rank_rng[0] = local_rng
        _rank_zero_call(lambda: save_checkpoint(out / "last.pt", model, optimizer,
                       config=config, progress=progress, fingerprint=fingerprint,
                       world_size=world, rank_rng=rank_rng, parameter_count=parameter_count), world, rank)
    stop = {"requested": False}
    previous_handlers = {}
    def request_stop(signum, frame):
        stop["requested"] = True
    for sig in (signal.SIGINT, signal.SIGTERM):
        previous_handlers[sig] = signal.signal(sig, request_stop)
    if rank == 0:
        snapshot = dict(config, resolved_model=model.config.to_dict(), parameter_count=parameter_count, world_size=world)
        (out / "config.snapshot.json").write_text(json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    model.train()
    last_validation = None
    try:
        for epoch in range(progress["epoch"], config["epochs"]):
            if config["max_steps"] and progress["optimizer_step"] >= config["max_steps"]:
                break
            sampler.set_epoch(epoch)
            start = progress["batch_cursor"] if epoch == progress["epoch"] else 0
            progress["epoch"] = epoch
            remaining = _RemainingBatches(sampler, start)
            kwargs = dict(num_workers=config["num_workers"], pin_memory=bool(config["pin_memory"]),
                          collate_fn=partial(collate_records, max_atoms=config["max_atoms"],
                                             max_event_edits=model.config.max_event_edits),
                          generator=torch.Generator().manual_seed(seed + epoch + 100000 + rank))
            if config["num_workers"]:
                kwargs.update(prefetch_factor=int(config["prefetch_factor"]),
                              persistent_workers=bool(config["persistent_workers"]),
                              multiprocessing_context=config["multiprocessing_context"])
            loader = DataLoader(limited, batch_sampler=remaining, **kwargs)
            optimizer.zero_grad(set_to_none=True)
            group_metrics = torch.zeros(len(SUM_METRICS), device=device, dtype=torch.float64)
            accumulated = 0
            for batch_index, batch in enumerate(loader):
                stop_for_batch = _sync_stop_request(stop, device, world)
                boundary = ((batch_index + 1) % config["accumulation_steps"] == 0
                            or batch_index + 1 == len(remaining) or stop_for_batch)
                sync = wrapped.no_sync() if world > 1 and not boundary else nullcontext()
                autocast = torch.autocast("cuda", dtype=torch.bfloat16) if config["precision"] == "bf16" and device.type == "cuda" else nullcontext()
                with sync:
                    with autocast:
                        loss, metrics = wrapped(batch, objective_options=dict(options, seed=seed + epoch * count))
                    # DDP averages gradients over ranks. At the boundary normalize
                    # the SUM by the global real-record count, including uneven batches.
                    (loss * metrics["weight"].to(loss.dtype)).backward()
                group_metrics += torch.stack([metrics[key].to(device=device, dtype=torch.float64) for key in SUM_METRICS])
                accumulated += 1
                progress["batch_cursor"] += 1
                if not boundary:
                    continue
                if world > 1:
                    dist.all_reduce(group_metrics, op=dist.ReduceOp.SUM)
                sums = {key: float(value) for key, value in zip(SUM_METRICS, group_metrics.cpu().tolist())}
                global_weight = sums["weight"]
                if global_weight <= 0:
                    raise RuntimeError("All ranks received padding-only batches")
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.mul_(world / global_weight)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"])
                if not torch.isfinite(norm):
                    raise FloatingPointError("Nonfinite gradients; no optimizer update")
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                progress["optimizer_step"] += 1
                progress["samples_seen"] += int(global_weight)
                for name in ("feasibility", "stop"):
                    for label in (0, 1):
                        progress[name + "_labels_seen"][str(label)] += int(sums[f"{name}_{label}"])
                report = {**progress, "loss": sums["loss_sum"] / global_weight,
                          "samples_in_update": int(global_weight), "world_size": world,
                          "candidate_mode": config["candidate_mode"],
                          "action_metric_scope": "full_canonical_candidates" if config["candidate_mode"] == "full" else "sampled_candidates_only",
                          "teacher_forced_token_accuracy": sums["tokens_correct"] / max(1, sums["tokens"]),
                          "center_recall_at_k": sums["center_hits"] / sums["center_total"] if sums["center_total"] else None,
                          "center_top_k": config["center_top_k"], "elapsed_seconds": time.perf_counter() - started,
                          "parameter_count": parameter_count}
                if rank == 0:
                    with (out / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(report) + "\n")
                    print(json.dumps(report), flush=True)
                group_metrics.zero_()
                accumulated = 0
                stop_after_update = _sync_stop_request(stop, device, world)
                if (config["save_every_steps"] > 0 and progress["optimizer_step"] % config["save_every_steps"] == 0) or stop_after_update:
                    save()
                if stop_after_update or (config["max_steps"] and progress["optimizer_step"] >= config["max_steps"]):
                    break
            if progress["batch_cursor"] >= len(sampler):
                progress["epoch"], progress["batch_cursor"] = epoch + 1, 0
            save()
            stop_after_save = _sync_stop_request(stop, device, world)
            epoch_finished = progress["batch_cursor"] == 0 and progress["epoch"] == epoch + 1
            if config.get("validation_manifest") and not stop_after_save and epoch_finished:
                # Every rank evaluates disjoint indices. The unwrapped live model
                # avoids loading a second CUDA model/optimizer after saving last.pt.
                # evaluate_distributed restores training mode and all RNG streams.
                if world > 1:
                    if device.type == "cuda":
                        dist.barrier(device_ids=[device.index])
                    else:
                        dist.barrier()
                last_validation = evaluate_distributed(
                    out / "last.pt", config["validation_manifest"], device=device,
                    world=world, rank=rank, model=model,
                    limit=config.get("validation_limit", 100),
                    batch_size=int(config.get("evaluation_batch_size", 1)),
                    max_atoms=config["max_atoms"], center_top_k=config["evaluation_center_top_k"])
                last_validation.update(epoch=progress["epoch"], optimizer_step=progress["optimizer_step"],
                                       split="validation")
                def record_validation():
                    if config["save_best"] and last_validation["full_dataset"]:
                        from .selection import update_best
                        selection = update_best(out / "last.pt", out, last_validation, split="validation")
                        last_validation["best_updated"] = selection["updated"]
                        last_validation["best_epoch"] = selection["best"]["epoch"]
                        if selection["updated"]:
                            print(json.dumps({"saved_best": str(out / "best.pt"),
                                              "epoch": selection["best"]["epoch"],
                                              "score": selection["best"]["score"]}), flush=True)
                    else:
                        last_validation["best_updated"] = False
                        last_validation["best_selection_skipped"] = "disabled" if not config["save_best"] else "validation_subset"
                    with (out / "validation.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(last_validation, allow_nan=False) + "\n")
                _rank_zero_call(record_validation, world, rank)
                if world > 1:
                    payload = [last_validation]
                    dist.broadcast_object_list(payload, src=0)
                    last_validation = payload[0]
            stop_after_validation = _sync_stop_request(stop, device, world)
            if stop_after_validation or (config["max_steps"] and progress["optimizer_step"] >= config["max_steps"]):
                break
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    duration = torch.tensor(time.perf_counter() - started, device=device, dtype=torch.float64)
    peak = torch.tensor(torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                        device=device, dtype=torch.float64)
    if world > 1:
        dist.all_reduce(duration, op=dist.ReduceOp.MAX)
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    result = {**progress, "completed_requested_epochs": progress["epoch"] >= config["epochs"],
              "interrupted": stop["requested"], "elapsed_seconds": duration.item(), "world_size": world,
              "parameter_count": parameter_count, "trainable_parameter_count": trainable_count,
              "peak_cuda_memory_bytes": int(peak.item()), "candidate_mode": config["candidate_mode"],
              "checkpoint": str(out / "last.pt") if write_checkpoint else None,
              "rank": rank, "validation": last_validation}
    if rank == 0:
        (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
