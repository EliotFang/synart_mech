#!/usr/bin/env python3
"""Derive a full-validation continuation config without changing training settings.

This script uses only the Python standard library. It does not import torch,
read or rewrite checkpoints, train a model, or access feature arrays.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


PATH_FIELDS = ("train_manifest", "validation_manifest", "test_manifest", "output_dir", "size_index_path")
ALLOWED_CHANGES = {"epochs", "validation_limit", "evaluation_batch_size", "require_best_on_resume"}


def prepare(source: Path, destination: Path, *, epochs: int) -> dict:
    source = source.expanduser().resolve()
    destination = destination.expanduser().resolve()
    if source == destination:
        raise ValueError("Use a new output filename; the original training config is preserved")
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing configuration: {destination}")
    original = json.loads(source.read_text(encoding="utf-8-sig"))
    if epochs <= int(original.get("epochs", 0)):
        raise ValueError("--epochs must be larger than the source config's total epoch count")
    if not original.get("validation_manifest"):
        raise ValueError("The source config needs the actual clean validation_manifest")
    # Keep path spelling and resolution unchanged; do not silently redirect a run.
    if source.parent != destination.parent:
        relative = [key for key in PATH_FIELDS if original.get(key) and
                    not Path(str(original[key])).is_absolute()]
        if relative:
            raise ValueError("Output must be beside source to preserve relative paths: " + ", ".join(relative))
    result = dict(original)
    result.update(epochs=epochs, validation_limit=None, evaluation_batch_size=1,
                  require_best_on_resume=True)
    changed = {key for key in result if result.get(key) != original.get(key)}
    if changed - ALLOWED_CHANGES:
        raise AssertionError("Unexpected training-setting changes")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return {"source": str(source), "output": str(destination),
            "changed_fields": sorted(changed), "epochs": epochs,
            "output_dir": result.get("output_dir"),
            "note": "Resume keeps the checkpoint world size; this script never edits a checkpoint"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="The config actually used for the completed run")
    parser.add_argument("--output", required=True, type=Path, help="New continuation config, preferably beside source")
    parser.add_argument("--epochs", type=int, required=True, help="Total target epochs, not additional epochs")
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output, epochs=args.epochs), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
