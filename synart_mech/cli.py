"""Portable command line; heavy ML imports occur only for ML subcommands."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def emit(value, output=None):
    text = json.dumps(value, indent=2, ensure_ascii=False)
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    print(text)


def _positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer (use --all for a full evaluation)")
    return number


def _evaluate_command(args, parser):
    """Keep process ownership explicit; only rank 0 selects checkpoints or writes."""
    from datetime import timedelta
    import torch
    import torch.distributed as dist
    from .learning import evaluate_distributed
    from .runtime import resolve_distributed_backend

    if args.select_best_dir and (not args.all_records or args.split != "validation"):
        parser.error("--select-best-dir requires --all --split validation; test cannot select best")
    try:
        environment_world = int(os.environ.get("WORLD_SIZE", "1"))
        world = environment_world if args.distributed else 1
        rank = int(os.environ.get("RANK", "0")) if args.distributed else 0
        local_rank = int(os.environ.get("LOCAL_RANK", "0")) if args.distributed else 0
    except ValueError:
        parser.error("WORLD_SIZE, RANK and LOCAL_RANK must be integers")
    if environment_world > 1 and not args.distributed:
        parser.error("torchrun with WORLD_SIZE > 1 requires evaluate --distributed")
    if world < 1 or not 0 <= rank < world or local_rank < 0:
        parser.error("Invalid distributed WORLD_SIZE/RANK/LOCAL_RANK")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        parser.error("evaluate supports cpu or cuda devices")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA was requested but is unavailable")
        index = local_rank if world > 1 else (device.index if device.index is not None else 0)
        if index >= torch.cuda.device_count():
            parser.error("CUDA device index / LOCAL_RANK is outside the visible device list")
        # NCCL collectives (including object collectives) use the current device.
        torch.cuda.set_device(index)
        device = torch.device("cuda", index)
    owns_group = False
    try:
        if world > 1:
            backend = resolve_distributed_backend(device.type)
            if dist.is_initialized():
                if dist.get_world_size() != world or dist.get_rank() != rank:
                    raise ValueError("Existing process group does not match WORLD_SIZE/RANK")
            else:
                dist.init_process_group(
                    backend=backend,
                    init_method="env://", world_size=world, rank=rank,
                    timeout=timedelta(seconds=args.timeout_seconds))
                owns_group = True
        result = evaluate_distributed(
            args.checkpoint, args.manifest, device=str(device), world=world, rank=rank,
            limit=None if args.all_records else args.limit, batch_size=args.batch_size,
            max_atoms=args.max_atoms, center_top_k=args.center_top_k)
        result = dict(result, split=args.split)
        write_error = None
        if rank == 0:
            try:
                if args.select_best_dir:
                    from .selection import update_best
                    result["best_selection"] = update_best(
                        args.checkpoint, args.select_best_dir, result, split=args.split)
                emit(result, args.output)
            except Exception as exc:
                if world == 1:
                    raise
                write_error = f"{type(exc).__name__}: {exc}"
        if world > 1:
            # A failed rank-0 best.json/output write must not strand other ranks.
            payload = [write_error]
            dist.broadcast_object_list(payload, src=0)
            if payload[0] is not None:
                raise RuntimeError("Rank 0 evaluation output failed: " + payload[0])
    finally:
        if owns_group:
            dist.destroy_process_group()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="synart-mech", description="ESP/steric/orbital event generator with a BE ledger")
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("audit", help="Check existing prepared JSONL/NPZ without recomputing")
    audit.add_argument("--manifest", required=True)
    audit.add_argument("--limit", type=int)
    audit.add_argument("--output")
    prepare = sub.add_parser("prepare", help="Compute CPU physics for mapped reaction text/JSONL; resumable")
    prepare.add_argument("--input", required=True)
    prepare.add_argument("--output-dir", required=True)
    prepare.add_argument("--config")
    prepare.add_argument("--workers", type=_positive_int)
    prepare.add_argument("--threads", type=_positive_int)
    prepare.add_argument("--limit", type=_positive_int)
    prepare.add_argument("--retry-failed", action="store_true")
    prepare.add_argument("--xtb", help="Executable name or path; otherwise config / XTB_EXECUTABLE / PATH")
    source = sub.add_parser("prepare-source", help="Compute one source SMILES without a target or model")
    source.add_argument("--smiles", required=True)
    source.add_argument("--output-dir", required=True)
    source.add_argument("--config")
    source.add_argument("--threads", type=_positive_int)
    source.add_argument("--xtb")
    quality = sub.add_parser("quality", help="Read-only physics, label, mask and provenance checks; no xTB")
    quality.add_argument("--manifest", required=True)
    quality.add_argument("--limit", type=_positive_int)
    quality.add_argument("--max-atoms", type=_positive_int, default=256)
    quality.add_argument("--max-event-edits", type=_positive_int, default=32)
    quality.add_argument("--allow-missing-modalities", action="store_true")
    quality.add_argument("--require-metadata", action="store_true")
    quality.add_argument("--check-rdkit", action="store_true")
    quality.add_argument("--clean-manifest", help="New manifest containing only checked valid rows; never edits NPZ")
    quality.add_argument("--output", help="New JSON report path")
    quality.add_argument("--max-issues", type=_positive_int, default=1000)
    train = sub.add_parser("train", help="Train from scratch or resume a synart_mech batch_v2 checkpoint")
    train.add_argument("--config", required=True)
    train.add_argument("--resume")
    train.add_argument("--weights-only", action="store_true")
    evaluate = sub.add_parser("evaluate", help="Teacher-forced validation diagnostic")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--manifest", required=True)
    limits = evaluate.add_mutually_exclusive_group()
    limits.add_argument("--limit", type=_positive_int, default=100,
                        help="Positive record limit; default 100, never use 0 for all")
    limits.add_argument("--all", dest="all_records", action="store_true",
                        help="Evaluate every record in the manifest without a fixed count")
    evaluate.add_argument("--distributed", action="store_true",
                          help="Use all torchrun ranks; world_size=1 stays single-process")
    evaluate.add_argument("--split", choices=("validation", "test"), default="validation")
    evaluate.add_argument("--select-best-dir",
                          help="Select best.pt/best.json after --all --split validation only")
    evaluate.add_argument("--center-top-k", type=_positive_int, default=32)
    evaluate.add_argument("--timeout-seconds", type=_positive_int, default=7200)
    evaluate.add_argument("--device", default="cpu")
    evaluate.add_argument("--output")
    evaluate.add_argument("--batch-size", type=_positive_int, default=2)
    evaluate.add_argument("--max-atoms", type=_positive_int, default=256)
    parameters = sub.add_parser("parameters", help="Print actual unique model parameter counts without training")
    parameters.add_argument("--preset", choices=("small", "scaled", "v03_large", "flower_scale"))
    parameters.add_argument("--config")
    predict = sub.add_parser("predict", help="Generate elementary-event candidates from source NPZ or SMILES")
    predict.add_argument("--checkpoint", required=True)
    input_group = predict.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--source", help="Source NPZ only; no target required")
    input_group.add_argument("--source-smiles", help="Source-only SMILES; computes CPU features before loading weights")
    predict.add_argument("--preprocess-config", help="Physics settings for source SMILES / built-in new-state backend")
    predict.add_argument("--source-cache-dir", default=".cache/source")
    predict.add_argument("--builtin-physics", action="store_true", help="Use packaged xTB backend for new search states")
    predict.add_argument("--temperature-k", type=float)
    predict.add_argument("--device", default="cpu")
    predict.add_argument("--beam-width", type=int, default=5)
    predict.add_argument("--steps", type=int, default=1)
    predict.add_argument("--max-edits", type=int, default=12)
    predict.add_argument("--center-top-k", type=int, default=32)
    predict.add_argument("--edit-beam", type=int, default=8)
    predict.add_argument("--ranking-weight", type=float, default=1.0)
    predict.add_argument("--length-penalty", type=float, default=0.0)
    predict.add_argument("--max-expansions", type=_positive_int, default=1000)
    predict.add_argument("--proposals-per-state", type=_positive_int)
    predict.add_argument("--feature-refresh", choices=("eager", "on_expand"), default="eager")
    predict.add_argument("--feature-timeout", type=_positive_int, default=600)
    predict.add_argument("--no-smiles", action="store_true", help="Omit optional connectivity-SMILES rendering")
    predict.add_argument("--bookkeeping-only", action="store_true", help="Disable optional RDKit validation; output is not chemically validated")
    predict.add_argument("--electronic-config", help="JSON electronic-state policy: off, audit, enforce or repair; default off")
    predict.add_argument("--feature-command-json", help="JSON file with a physics backend argv list, required for novel multi-step states")
    predict.add_argument("--physics-settings-json", help="JSON object with version, method, conformer policy and units, required with a physics backend")
    predict.add_argument("--cache-dir", default=".cache/physics")
    predict.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "audit":
        from .data import audit_dataset
        report = audit_dataset(args.manifest, args.limit)
        emit(report, args.output)
        if report["records_invalid"]:
            raise SystemExit(2)
    elif args.command == "prepare":
        from .preprocessing import prepare_reactions
        report = prepare_reactions(args.input, args.output_dir, args.config,
                                   workers=args.workers, threads=args.threads, limit=args.limit,
                                   retry_failed=args.retry_failed, xtb_executable=args.xtb)
        emit(report)
        if report.get("failed_records", 0):
            raise SystemExit(2)
    elif args.command == "prepare-source":
        from .preprocessing import prepare_source
        path = prepare_source(args.smiles, args.output_dir, args.config,
                              threads=args.threads, xtb_executable=args.xtb)
        emit({"source_npz": str(path), "target_used": False})
    elif args.command == "quality":
        from .quality import audit_prepared
        report = audit_prepared(args.manifest, args.limit, max_atoms=args.max_atoms,
                                max_event_edits=args.max_event_edits,
                                require_complete_modalities=not args.allow_missing_modalities,
                                require_metadata=args.require_metadata, check_rdkit=args.check_rdkit,
                                clean_manifest=args.clean_manifest, report_path=args.output,
                                max_issues=args.max_issues)
        emit(report)
        if report["records_invalid"]:
            raise SystemExit(2)
    elif args.command == "train":
        from .learning import read_config, train
        if args.weights_only and not args.resume:
            parser.error("--weights-only requires --resume CHECKPOINT")
        result = train(read_config(args.config), args.resume, args.weights_only)
        if result["rank"] == 0:
            emit(result)
    elif args.command == "evaluate":
        _evaluate_command(args, parser)
    elif args.command == "parameters":
        from .model import MechanismModel, ModelConfig
        from .learning import read_config
        config = read_config(args.config) if args.config else {}
        model_values = dict(config.get("model", {}))
        if "activation_checkpointing" in config:
            model_values["activation_checkpointing"] = config["activation_checkpointing"]
        model = MechanismModel(ModelConfig.from_dict(model_values,
                               preset=args.preset or config.get("model_preset")))
        emit({"parameter_count": sum(p.numel() for p in model.parameters()),
              "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
              "resolved_model": model.config.to_dict()})
    else:
        from .pipeline import predict_input
        if args.temperature_k is not None:
            import math
            if not math.isfinite(args.temperature_k) or args.temperature_k <= 0:
                parser.error("--temperature-k must be a positive finite Kelvin value")
        command = json.loads(Path(args.feature_command_json).read_text(encoding="utf-8-sig")) if args.feature_command_json else None
        settings = json.loads(Path(args.physics_settings_json).read_text(encoding="utf-8-sig")) if args.physics_settings_json else None
        electronic = json.loads(Path(args.electronic_config).read_text(encoding="utf-8-sig")) if args.electronic_config else None
        emit(predict_input(args.checkpoint, source=args.source, source_smiles=args.source_smiles,
                     preprocess_config=args.preprocess_config, source_cache_dir=args.source_cache_dir,
                     builtin_physics=args.builtin_physics, temperature_kelvin=args.temperature_k,
                     device=args.device, beam_width=args.beam_width, max_steps=args.steps,
                     max_edits=args.max_edits, center_top_k=args.center_top_k, edit_beam=args.edit_beam,
                     check_valence=not args.bookkeeping_only, cache_dir=args.cache_dir, feature_command=command,
                     physics_settings=settings, max_expansions=args.max_expansions,
                     proposals_per_state=args.proposals_per_state, feature_refresh=args.feature_refresh,
                     feature_timeout=args.feature_timeout, include_smiles=not args.no_smiles,
                     electronic_constraints=electronic,
                     ranking_weight=args.ranking_weight, length_penalty=args.length_penalty), args.output)


if __name__ == "__main__":
    main()
