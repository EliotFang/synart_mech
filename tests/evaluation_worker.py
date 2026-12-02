"""Bounded CPU/Gloo worker, invoked only by test_distributed_evaluation.py."""
from __future__ import annotations

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from synart_mech.data import ReactionDataset
from synart_mech.learning import evaluate_distributed, load_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    arguments = parser.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.set_num_threads(1)
    checkpoint = arguments.workspace / "snapshot.pt"
    manifest = arguments.workspace / "training.jsonl"
    model, _ = load_model(checkpoint)
    model.train()
    # Independently compute the same single-process reference before collective work.
    reference = evaluate_distributed(None, manifest, model=model, limit=None, batch_size=1, max_atoms=16)
    dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    try:
        rng = torch.get_rng_state()
        full = evaluate_distributed(None, manifest, model=model, world=world, rank=rank,
                                    limit=None, batch_size=1, max_atoms=16)
        assert model.training
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
        for key in ("mean_loss", "teacher_forced_token_accuracy", "center_recall_at_k"):
            assert abs(full[key] - reference[key]) < 1e-6, (key, full[key], reference[key])
        assert full["records"] == 3 and full["metric_totals"]["weight"] == 3
        # rank 1 has no records but must participate in every collective.
        limited = evaluate_distributed(None, manifest, model=model, world=world, rank=rank,
                                       limit=1, batch_size=2, max_atoms=16)
        original = ReactionDataset.__getitem__

        def broken_record(dataset, index):
            if rank == 1 and index == 1:
                raise OSError("deliberate data error")
            return original(dataset, index)

        with patch.object(ReactionDataset, "__getitem__", broken_record):
            try:
                evaluate_distributed(None, manifest, model=model, world=world, rank=rank,
                                     limit=None, batch_size=1, max_atoms=16)
            except RuntimeError as error:
                data_error = str(error)
                assert "deliberate data error" in data_error and "rank 1" in data_error
            else:
                raise AssertionError("A failing rank must make every rank raise")
        dist.barrier()
        # One rank cannot load its checkpoint: no other rank should enter the data loop.
        try:
            evaluate_distributed(checkpoint if rank == 0 else arguments.workspace / "absent.pt",
                                 manifest, world=world, rank=rank, limit=None, max_atoms=16)
        except RuntimeError as error:
            setup_error = str(error)
            assert "rank 1" in setup_error
        else:
            raise AssertionError("A setup failure must propagate to every rank")
        dist.barrier()
        report = dict(full=full, limited=limited, data_error=data_error, setup_error=setup_error)
        (arguments.workspace / f"evaluation_rank_{rank}.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
