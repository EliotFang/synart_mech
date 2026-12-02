"""Small user-run persistence tests; no feature calculation or model training."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from synart_mech.learning import CHECKPOINT_SCHEMA, manifest_hash
from synart_mech.selection import load_best, update_best, validate_best_for_resume
from scripts.freeze_epoch import freeze

ROOT = Path(__file__).resolve().parents[1]


class BestSelectionTests(unittest.TestCase):
    def setUp(self):
        (ROOT / ".tmp").mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / ".tmp", prefix="best-tests-")
        self.root = Path(self.temporary.name)
        self.manifest = self.root / "validation_clean.jsonl"
        self.manifest.write_text("{}\n{}\n", encoding="utf-8")
        self.state = {"schema": CHECKPOINT_SCHEMA, "model_config": {"d_model": 16},
                      "manifest_sha256": "a" * 64, "world_size": 4,
                      "model": {"weight": torch.tensor([1.])}, "optimizer": {},
                      "progress": {"epoch": 3, "batch_cursor": 0, "optimizer_step": 30}}
        self.source = self.root / "snapshot.pt"
        torch.save(self.state, self.source)
        self.metrics = {"records": 2, "evaluated_records": 2, "dataset_records": 2,
                        "full_dataset": True, "manifest_sha256": manifest_hash(self.manifest),
                        "candidate_mode": "full", "center_top_k": 32,
                        "evaluation_signature": {"version": "test", "precision": "fp32"},
                        "center_recall_at_k": .8, "teacher_forced_token_accuracy": .7, "mean_loss": 1.,
                        "epoch": 3, "optimizer_step": 30}
        self.output = self.root / "run"

    def tearDown(self):
        self.temporary.cleanup()

    def test_persistent_baseline_better_worse_and_ties(self):
        first = update_best(self.source, self.output, self.metrics)
        self.assertTrue(first["updated"])
        original = (self.output / "best.pt").read_bytes()
        worse = dict(self.metrics, center_recall_at_k=.79, teacher_forced_token_accuracy=1., mean_loss=.1)
        self.assertFalse(update_best(self.source, self.output, worse)["updated"])
        self.assertFalse(update_best(self.source, self.output, self.metrics)["updated"])
        self.assertEqual((self.output / "best.pt").read_bytes(), original)
        better = dict(self.metrics, teacher_forced_token_accuracy=.75)
        self.assertTrue(update_best(self.source, self.output, better)["updated"])
        self.assertEqual(load_best(self.output)["score"], [.8, .75, -1.])

    def test_test_subset_and_nonfinite_metrics_rejected(self):
        with self.assertRaisesRegex(ValueError, "Test metrics"):
            update_best(self.source, self.output, self.metrics, split="test")
        with self.assertRaisesRegex(ValueError, "FULL validation"):
            update_best(self.source, self.output, dict(self.metrics, full_dataset=False))
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            update_best(self.source, self.output, dict(self.metrics, mean_loss=float("nan")))

    def test_split_signature_or_checkpoint_mismatch_rejected(self):
        update_best(self.source, self.output, self.metrics)
        for key, value in (("manifest_sha256", "b" * 64), ("center_top_k", 16),
                           ("evaluation_signature", {"version": "changed"})):
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, "Cannot compare"):
                update_best(self.source, self.output, dict(self.metrics, **{key: value}))
        with self.assertRaisesRegex(ValueError, "epoch differs"):
            update_best(self.source, self.output, dict(self.metrics, epoch=4))
        state = copy.deepcopy(self.state)
        state["progress"]["batch_cursor"] = 2
        torch.save(state, self.source)
        with self.assertRaisesRegex(ValueError, "epoch-boundary"):
            update_best(self.source, self.output, self.metrics)

    def test_resume_requires_baseline_and_rejects_future_best(self):
        with self.assertRaisesRegex(ValueError, "baseline is required"):
            validate_best_for_resume(self.output, self.state, self.manifest, required=True)
        update_best(self.source, self.output, self.metrics)
        self.assertIsNotNone(validate_best_for_resume(self.output, self.state, self.manifest, required=True))
        older = copy.deepcopy(self.state)
        older["progress"]["optimizer_step"] = 20
        with self.assertRaisesRegex(ValueError, "newer"):
            validate_best_for_resume(self.output, older, self.manifest)

    def test_best_pair_recovers_crash_between_atomic_renames(self):
        import os
        real_replace = os.replace
        def fail_json_commit(source, destination):
            if Path(destination).name == "best.json":
                raise OSError("simulated crash after checkpoint commit")
            return real_replace(source, destination)
        with patch("synart_mech.selection.os.replace", side_effect=fail_json_commit):
            with self.assertRaisesRegex(OSError, "simulated crash"):
                update_best(self.source, self.output, self.metrics)
        self.assertTrue((self.output / ".best.json.pending").exists())
        recovered = load_best(self.output)
        self.assertEqual(recovered["epoch"], 3)
        self.assertFalse((self.output / ".best.json.pending").exists())

    def test_partial_journal_write_does_not_hide_existing_valid_best(self):
        update_best(self.source, self.output, self.metrics)
        def interrupted_write(path, value):
            Path(path).write_text('{"partial":', encoding="utf-8")
            raise OSError("interrupted journal write")
        with patch("synart_mech.selection._write_json", side_effect=interrupted_write):
            with self.assertRaisesRegex(OSError, "interrupted journal"):
                update_best(self.source, self.output, dict(self.metrics, mean_loss=.5))
        self.assertFalse((self.output / ".best.json.pending").exists())
        self.assertEqual(load_best(self.output)["score"], [.8, .7, -1.])
    def test_tampered_best_rejected(self):
        update_best(self.source, self.output, self.metrics)
        (self.output / "best.pt").write_bytes(b"not the selected checkpoint")
        with self.assertRaisesRegex(ValueError, "hash disagrees"):
            load_best(self.output)

    def test_snapshot_requires_completed_epoch_and_preserves_existing(self):
        destination = self.root / "frozen.pt"
        self.assertFalse(freeze(self.source, destination, epoch=3, world_size=4)["already_exists"])
        self.assertTrue(freeze(self.source, destination, epoch=3, world_size=4)["already_exists"])
        with self.assertRaisesRegex(ValueError, "world_size"):
            freeze(self.source, self.root / "wrong_world.pt", epoch=3, world_size=2)
        with self.assertRaisesRegex(ValueError, "not a completed"):
            freeze(self.source, self.root / "wrong_epoch.pt", epoch=4, world_size=4)
        destination.write_bytes(b"preserve this existing snapshot")
        with self.assertRaises(FileExistsError):
            freeze(self.source, destination, epoch=3, world_size=4)


if __name__ == "__main__":
    unittest.main()
