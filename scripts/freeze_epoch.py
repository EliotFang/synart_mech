"""Freeze an already completed epoch checkpoint; never stops a running job."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def freeze(checkpoint, output, *, epoch, world_size):
    import torch
    from synart_mech.learning import CHECKPOINT_SCHEMA
    source, destination = Path(checkpoint).resolve(), Path(output).resolve()
    if source == destination:
        raise ValueError("Snapshot output must differ from the live checkpoint")
    if epoch < 1 or world_size < 1:
        raise ValueError("epoch/world_size must be positive")
    before = checksum(source)
    value = torch.load(source, map_location="cpu", weights_only=True)
    progress = value.get("progress", {})
    if value.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("Snapshot requires a batch_v2 checkpoint; directory version names are not schemas")
    if progress.get("epoch") != epoch or progress.get("batch_cursor") != 0:
        raise ValueError(f"Checkpoint is not a completed epoch {epoch}; wait for the job to finish normally")
    if value.get("world_size") != world_size:
        raise ValueError("Checkpoint world_size differs from the requested resume allocation")
    result = {"epoch": epoch, "optimizer_step": progress["optimizer_step"], "world_size": world_size,
              "sha256": before, "checkpoint": str(destination)}
    del value
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if checksum(destination) == before:
            return dict(result, already_exists=True)
        raise FileExistsError("Snapshot already exists with different contents; never overwrite a frozen checkpoint silently")
    temporary = destination.with_name(destination.name + ".snapshot.tmp")
    shutil.copyfile(source, temporary)
    if checksum(temporary) != before or checksum(source) != before:
        temporary.unlink(missing_ok=True)
        raise ValueError("Checkpoint changed while snapshotting; wait until the training job has ended")
    # This command is intended after job completion, not concurrently with writers.
    with temporary.open("rb+") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, destination)
    return dict(result, already_exists=False)


def main(argv=None):
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--world-size", type=int, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(freeze(args.checkpoint, args.output, epoch=args.epoch, world_size=args.world_size), indent=2))


if __name__ == "__main__":
    main()
