"""Persistent best-checkpoint selection from comparable full validation only.

The ordering deliberately follows the requested policy: center recall, then
teacher-forced action accuracy, then lower loss. It is not a test-set selector
or a claim of free-generation accuracy. No model architecture is changed.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil


BEST_SCHEMA = "synart_mech_best_v1"
SELECTION_POLICY = ["center_recall_at_k:max", "teacher_forced_token_accuracy:max", "mean_loss:min"]


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path, value):
    with Path(path).open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _validation_identity(metrics):
    count = metrics.get("evaluated_records", metrics.get("records"))
    total = metrics.get("dataset_records")
    if metrics.get("full_dataset") is not True or type(count) is not int or count < 1 or count != total:
        raise ValueError("best selection requires completed FULL validation, not a sampled/subset metric")
    if metrics.get("candidate_mode") != "full":
        raise ValueError("best selection requires full canonical candidates")
    digest = metrics.get("manifest_sha256")
    signature = metrics.get("evaluation_signature")
    if not isinstance(digest, str) or len(digest) != 64 or not isinstance(signature, dict) or not signature:
        raise ValueError("Validation report lacks manifest hash or evaluation_signature")
    return {"manifest_sha256": digest, "dataset_records": total,
            "candidate_mode": "full", "evaluation_signature": signature,
            "center_top_k": metrics.get("center_top_k")}


def _score(metrics):
    center = metrics.get("center_recall_at_k")
    center = 0.0 if center is None else float(center)
    accuracy = float(metrics["teacher_forced_token_accuracy"])
    loss = float(metrics["mean_loss"])
    if not all(math.isfinite(value) for value in (center, accuracy, loss)):
        raise ValueError("Nonfinite validation metric cannot select best")
    if not 0 <= center <= 1 or not 0 <= accuracy <= 1:
        raise ValueError("Validation recall/accuracy must lie within [0, 1]")
    return (center, accuracy, -loss)


def _checkpoint_identity(value):
    from .learning import CHECKPOINT_SCHEMA
    if value.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("Best checkpoint must use the current batch_v2 checkpoint schema")
    return {"schema": value["schema"], "model_config": value["model_config"],
            "training_manifest_sha256": value["manifest_sha256"], "world_size": value["world_size"]}


def _recover_pending(directory):
    """Finish a journalled pair update interrupted between two atomic renames."""
    pending_json = directory / ".best.json.pending"
    if not pending_json.exists():
        return
    metadata = json.loads(pending_json.read_text(encoding="utf-8"))
    if metadata.get("schema") != BEST_SCHEMA:
        raise ValueError("Invalid pending best metadata; preserve files for inspection")
    expected = metadata["checkpoint_sha256"]
    pending_pt, best_pt = directory / ".best.pt.pending", directory / "best.pt"
    if pending_pt.exists() and _hash(pending_pt) == expected:
        os.replace(pending_pt, best_pt)
    elif not best_pt.exists() or _hash(best_pt) != expected:
        raise ValueError("Interrupted best update has no matching checkpoint; preserve files for inspection")
    os.replace(pending_json, directory / "best.json")


def load_best(output_dir):
    """Read and verify a previous selection; missing both files means no baseline."""
    directory = Path(output_dir)
    _recover_pending(directory)
    metadata_path, checkpoint_path = directory / "best.json", directory / "best.pt"
    if not metadata_path.exists() and not checkpoint_path.exists():
        return None
    if not metadata_path.exists() or not checkpoint_path.exists():
        raise ValueError("best.pt and best.json must both exist; rebuild the full-validation baseline explicitly")
    value = json.loads(metadata_path.read_text(encoding="utf-8"))
    if value.get("schema") != BEST_SCHEMA or value.get("selection_policy") != SELECTION_POLICY:
        raise ValueError("Unsupported best.json format/policy; do not compare incompatible historical metrics")
    if _hash(checkpoint_path) != value.get("checkpoint_sha256"):
        raise ValueError("best.pt hash disagrees with best.json; do not silently use an unrelated checkpoint")
    if list(_score(value["metrics"])) != value.get("score"):
        raise ValueError("best.json score disagrees with its metrics")
    if _validation_identity(value["metrics"]) != value.get("validation_identity"):
        raise ValueError("best.json validation identity is inconsistent")
    return value


def validate_best_for_resume(output_dir, checkpoint, manifest, *, required=False, center_top_k=32):
    """Reject future/incomparable selections without discarding a valid baseline."""
    from .learning import manifest_hash
    previous = load_best(output_dir)
    if previous is None:
        if required:
            raise ValueError("A full-validation best baseline is required before resume; evaluate the frozen checkpoint with --all --select-best-dir first")
        return None
    if previous["checkpoint_identity"] != _checkpoint_identity(checkpoint):
        raise ValueError("Existing best belongs to different training data/model/world_size")
    if previous["optimizer_step"] > checkpoint["progress"]["optimizer_step"]:
        raise ValueError("Existing best is newer than the resumed checkpoint; use a separate run directory")
    if previous["validation_identity"]["manifest_sha256"] != manifest_hash(manifest):
        raise ValueError("Validation manifest changed since best selection; use a separate experiment")
    if previous["validation_identity"].get("center_top_k") != center_top_k:
        raise ValueError("Validation center_top_k differs from the saved best baseline")
    return previous


def update_best(checkpoint, output_dir, metrics, *, split="validation"):
    """Rank-zero only. Persist both files, keeping older best when score ties/drops."""
    if split != "validation":
        raise ValueError("Test metrics must NEVER select best or tune training")
    identity, score = _validation_identity(metrics), _score(metrics)
    directory, source = Path(output_dir), Path(checkpoint)
    directory.mkdir(parents=True, exist_ok=True)
    previous = load_best(directory)
    if previous is not None and previous["validation_identity"] != identity:
        raise ValueError("Cannot compare different validation splits, subsets, signatures or center K")
    import torch
    checksum = _hash(source)
    state = torch.load(source, map_location="cpu", weights_only=True)
    checkpoint_identity = _checkpoint_identity(state)
    progress = state["progress"]
    epoch, step = int(progress["epoch"]), int(progress["optimizer_step"])
    if int(progress.get("batch_cursor", 0)) != 0:
        raise ValueError("Best selection requires an epoch-boundary checkpoint, not a partial epoch")
    for name, actual in (("epoch", epoch), ("optimizer_step", step)):
        if name in metrics and metrics[name] != actual:
            raise ValueError(f"Evaluation {name} differs from checkpoint; rerun validation on the exact checkpoint")
    if previous is not None and previous["checkpoint_identity"] != checkpoint_identity:
        raise ValueError("Cannot compare checkpoints from different model/data/world_size")
    del state  # Do not retain another optimizer/model copy beside live training.
    if previous is not None and score <= tuple(previous["score"]):
        return {"updated": False, "best": previous}
    metadata = {"schema": BEST_SCHEMA, "selection_policy": SELECTION_POLICY,
                "score": list(score), "epoch": epoch, "optimizer_step": step,
                "checkpoint": "best.pt", "checkpoint_sha256": checksum,
                "source_checkpoint": str(source.resolve()), "checkpoint_identity": checkpoint_identity,
                "validation_identity": identity, "metrics": dict(metrics), "split": "validation"}
    pending_pt, pending_json = directory / ".best.pt.pending", directory / ".best.json.pending"
    shutil.copyfile(source, pending_pt)
    with pending_pt.open("rb+") as stream:
        os.fsync(stream.fileno())
    if _hash(pending_pt) != checksum:
        raise ValueError("Checkpoint changed during best copy; no new best was committed")
    journal_temporary = directory / ".best.json.pending.tmp"
    _write_json(journal_temporary, metadata)
    os.replace(journal_temporary, pending_json)
    # Pending JSON acts as recovery journal if the process dies between renames.
    os.replace(pending_pt, directory / "best.pt")
    os.replace(pending_json, directory / "best.json")
    return {"updated": True, "best": metadata}
