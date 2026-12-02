"""User-run standard-library tests for deriving an unchanged training schedule."""
import json
from pathlib import Path
import tempfile
import unittest

from scripts.prepare_resume_config import prepare, ALLOWED_CHANGES

ROOT = Path(__file__).resolve().parents[1]


class ResumeConfigTests(unittest.TestCase):
    def test_only_evaluation_and_epoch_fields_change_and_existing_files_survive(self):
        (ROOT / ".tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp", prefix="resume-config-") as folder:
            directory = Path(folder)
            source, destination = directory / "actual.json", directory / "continued.json"
            original = {"epochs": 2, "batch_size": 2, "accumulation_steps": 2,
                        "batch_token_budget": 64, "learning_rate": .005, "max_atoms": 32,
                        "precision": "fp32", "model_preset": "small", "world_size": 2,
                        "train_manifest": "../train/training.jsonl", "validation_manifest": "../val/training_clean.jsonl",
                        "output_dir": "../run", "size_index_path": "../run/atom_counts.npz",
                        "validation_limit": 1000, "evaluation_batch_size": 1}
            source.write_text(json.dumps(original), encoding="utf-8")
            before = source.read_bytes()
            result = prepare(source, destination, epochs=4)
            after = json.loads(destination.read_text(encoding="utf-8"))
            for key in set(original) - ALLOWED_CHANGES:
                self.assertEqual(after[key], original[key], key)
            self.assertIsNone(after["validation_limit"])
            self.assertTrue(after["require_best_on_resume"])
            self.assertEqual(after["epochs"], 4)
            self.assertEqual(source.read_bytes(), before)
            self.assertTrue(set(result["changed_fields"]) <= ALLOWED_CHANGES)
            with self.assertRaises(FileExistsError):
                prepare(source, destination, epochs=4)
            with self.assertRaises(ValueError):
                prepare(source, source, epochs=4)
            with self.assertRaisesRegex(ValueError, "larger"):
                prepare(source, directory / "wrong.json", epochs=2)
            with self.assertRaisesRegex(ValueError, "relative paths"):
                prepare(source, directory / "elsewhere" / "new.json", epochs=4)


if __name__ == "__main__":
    unittest.main()
