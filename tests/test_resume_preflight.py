"""User-run CPU-only resume preflight tests; never perform training steps."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import random
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from scripts.preflight_resume import preflight, SCHEDULE_KEYS, _runtime_environment
from synart_mech.learning import CHECKPOINT_SCHEMA, _evaluation_signature, manifest_hash
from synart_mech.model import MechanismModel, ModelConfig
from synart_mech.selection import update_best
from synart_mech.trainer import _resolved_config

ROOT = Path(__file__).resolve().parents[1]


class ResumePreflightTests(unittest.TestCase):
    def setUp(self):
        (ROOT / ".tmp").mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / ".tmp", prefix="preflight-")
        self.root = Path(self.temporary.name)
        self.run = self.root / "run"
        self.run.mkdir()
        # Placeholder files demonstrate preflight never reads an NPZ array.
        (self.root / "source.npz").write_bytes(b"not an npz; path-only probe")
        (self.root / "target.npz").write_bytes(b"not an npz; path-only probe")
        self.train, self.val = self.root / "train.jsonl", self.root / "val.jsonl"
        row = {"source": "source.npz", "target": "target.npz", "sequence_id": "train"}
        self.train.write_text(json.dumps(row) + "\n", encoding="utf-8")
        self.val.write_text(json.dumps(dict(row, sequence_id="validation")) + "\n", encoding="utf-8")
        model_values = dict(d_model=8, heads=2, token_layers=1, atom_layers=1,
                            fusion_layers=1, decoder_layers=1, scorer_layers=1, dropout=0.)
        self.config = _resolved_config({"model": model_values, "epochs": 2,
                                       "train_manifest": str(self.train), "validation_manifest": str(self.val),
                                       "output_dir": str(self.run), "require_best_on_resume": False})
        model = MechanismModel(ModelConfig.from_dict(model_values))
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.config["learning_rate"],
                                     weight_decay=self.config["weight_decay"])
        # Construct legal AdamW state without calling forward/backward/step.
        parameter = next(model.parameters())
        optimizer.state[parameter] = {"step": torch.tensor(1.), "exp_avg": torch.zeros_like(parameter),
                                      "exp_avg_sq": torch.zeros_like(parameter)}
        self.state = {"schema": CHECKPOINT_SCHEMA, "model_config": model.config.to_dict(),
                      "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "manifest_sha256": manifest_hash(self.train), "config": copy.deepcopy(self.config),
                      "world_size": 1, "rank_rng": [{"torch": torch.get_rng_state(),
                                                      "python": random.getstate(), "cuda": None}],
                      "progress": {"epoch": 1, "batch_cursor": 0, "optimizer_step": 1,
                                   "effective_records": 1}}
        self.checkpoint, self.config_path = self.run / "last.pt", self.root / "resume.local.json"
        self._write()

    def tearDown(self):
        self.temporary.cleanup()

    def _write(self):
        torch.save(self.state, self.checkpoint)
        self.config_path.write_text(json.dumps(self.config), encoding="utf-8")

    def _check(self, **kwargs):
        return preflight(self.checkpoint, self.config_path, world_size=1, **kwargs)

    def _files(self):
        return {str(path.relative_to(self.root)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in self.root.rglob("*") if path.is_file()}

    def _best(self):
        metrics = {"records": 1, "evaluated_records": 1, "dataset_records": 1,
                   "full_dataset": True, "manifest_sha256": manifest_hash(self.val),
                   "candidate_mode": "full", "center_top_k": 32,
                   "evaluation_signature": _evaluation_signature(32),
                   "center_recall_at_k": .5, "teacher_forced_token_accuracy": .5,
                   "mean_loss": 1., "epoch": 1, "optimizer_step": 1}
        update_best(self.checkpoint, self.run, metrics)

    def test_success_is_read_only_and_does_not_run_model_or_cuda(self):
        before = self._files()
        with patch("synart_mech.model.MechanismModel.forward", side_effect=AssertionError("forward forbidden")), \
                patch("torch.optim.AdamW.step", side_effect=AssertionError("step forbidden")), \
                patch("torch.distributed.init_process_group", side_effect=AssertionError("DDP forbidden")), \
                patch("torch.cuda.is_available", side_effect=AssertionError("CUDA probe forbidden")), \
                patch("synart_mech.data.load_state", side_effect=AssertionError("NPZ load forbidden")), \
                patch("synart_mech.data.ReactionDataset.atom_counts", side_effect=AssertionError("index forbidden")):
            report = self._check(expect_epoch=1)
        self.assertEqual(report["status"], "compatible_for_checked_cpu_load")
        self.assertTrue(report["strict_model_state_load"])
        self.assertFalse(report["optimizer"]["optimizer_step_executed"])
        self.assertEqual(report["train_manifest"]["feature_paths_opened_without_reading"], 2)
        self.assertEqual(self._files(), before)
        self.assertTrue(report["not_checked"])

    def test_lock_list_tracks_trainer(self):
        tree = ast.parse((ROOT / "synart_mech" / "trainer.py").read_text(encoding="utf-8"))
        assignments = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                       and any(isinstance(target, ast.Name) and target.id == "schedule_keys"
                               for target in node.targets)]
        self.assertEqual(len(assignments), 1)
        self.assertEqual(tuple(ast.literal_eval(assignments[0].value)), SCHEDULE_KEYS)

    def test_world_schema_and_schedule_mismatch(self):
        with self.assertRaisesRegex(ValueError, "world_size"):
            preflight(self.checkpoint, self.config_path, world_size=2)
        self.config["batch_size"] += 1
        self._write()
        with self.assertRaisesRegex(ValueError, "batch_size"):
            self._check()
        self.config["batch_size"] -= 1
        self.state["schema"] = "unsupported"
        self._write()
        with self.assertRaisesRegex(ValueError, "schema"):
            self._check()

    def test_epoch_and_partial_epoch_gates(self):
        self.config["epochs"] = 1
        self._write()
        self.assertEqual(self._check(stage="baseline")["epoch"], 1)
        with self.assertRaisesRegex(ValueError, "total epochs"):
            self._check()
        self.config["epochs"] = 2
        self.state["progress"]["batch_cursor"] = 1
        self._write()
        with self.assertRaisesRegex(ValueError, "completed epoch"):
            self._check(expect_epoch=1)

    def test_manifest_and_effective_record_gates(self):
        self.state["manifest_sha256"] = "0" * 64
        self._write()
        with self.assertRaisesRegex(ValueError, "manifest hash"):
            self._check()
        self.state["manifest_sha256"] = manifest_hash(self.train)
        self.state["progress"]["effective_records"] = 2
        self._write()
        with self.assertRaisesRegex(ValueError, "effective_records"):
            self._check()

    def test_strict_model_and_optimizer_state_shapes(self):
        key = next(iter(self.state["model"]))
        original = self.state["model"][key]
        self.state["model"][key] = torch.zeros(1)
        self._write()
        with self.assertRaises(RuntimeError):
            self._check()
        self.state["model"][key] = original
        state = next(iter(self.state["optimizer"]["state"].values()))
        state["exp_avg"] = torch.zeros(1)
        self._write()
        with self.assertRaisesRegex(ValueError, "AdamW exp_avg shape"):
            self._check()

    def test_missing_rng_and_feature_file_detected(self):
        rank_rng = self.state["rank_rng"]
        self.state["rank_rng"] = []
        self._write()
        with self.assertRaisesRegex(ValueError, "per-rank RNG"):
            self._check()
        self.state["rank_rng"] = rank_rng
        self._write()
        (self.root / "source.npz").unlink()
        with self.assertRaises(FileNotFoundError):
            self._check()

    def test_baseline_then_required_best_is_read_only(self):
        self.config["require_best_on_resume"] = True
        self._write()
        self.assertFalse(self._check(stage="baseline")["best"]["present"])
        with self.assertRaisesRegex(ValueError, "baseline is required"):
            self._check()
        self._best()
        before = self._files()
        with patch("synart_mech.selection.load_best", side_effect=AssertionError("recovery forbidden")):
            self.assertTrue(self._check()["best"]["present"])
        self.assertEqual(before, self._files())
        (self.run / ".best.json.pending").write_text("{}", encoding="utf-8")
        before = self._files()
        with self.assertRaisesRegex(ValueError, "Pending best"):
            self._check()
        self.assertEqual(before, self._files())

    def test_best_hash_mismatch_fails(self):
        self._best()
        with (self.run / "best.pt").open("ab") as stream:
            stream.write(b"modified")
        with self.assertRaisesRegex(ValueError, "hash disagrees"):
            self._check()

    def test_checkpoint_free_validation_is_rejected(self):
        self.config["write_checkpoint"] = False
        self._write()
        with self.assertRaisesRegex(ValueError, "Checkpoint-free benchmark"):
            self._check()

    def test_backend_guard_runs_without_initializing_group(self):
        with patch("synart_mech.runtime.resolve_distributed_backend", return_value="gloo") as guard, \
                patch("torch.distributed.init_process_group", side_effect=AssertionError("DDP forbidden")):
            environment = _runtime_environment(torch, {"device": "cpu", "precision": "fp32"}, 2, False)
        guard.assert_called_once_with("cpu", None)
        self.assertEqual(environment["resolved_ddp_backend"], "gloo")
        with patch("synart_mech.runtime.resolve_distributed_backend", side_effect=RuntimeError("backend unavailable")):
            with self.assertRaisesRegex(RuntimeError, "backend unavailable"):
                _runtime_environment(torch, {"device": "cuda", "precision": "fp32"}, 2, False)

    def test_cuda_probe_rejects_unavailable_or_insufficient_devices(self):
        config = {"device": "cuda", "precision": "fp32"}
        with patch("torch.cuda.is_available", return_value=False), patch("torch.cuda.device_count", return_value=0):
            with self.assertRaisesRegex(ValueError, "CUDA unavailable"):
                _runtime_environment(torch, config, 1, True)
            # CPU configs may report an unavailable GPU without failing.
            environment = _runtime_environment(torch, {"device": "cpu", "precision": "fp32"}, 1, True)
            self.assertFalse(environment["cuda_available"])
        with patch("synart_mech.runtime.resolve_distributed_backend", return_value="nccl"), \
                patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.device_count", return_value=1):
            with self.assertRaisesRegex(ValueError, "device count is insufficient"):
                _runtime_environment(torch, config, 2, True)
            with self.assertRaisesRegex(ValueError, "device count is insufficient"):
                _runtime_environment(torch, dict(config, device="cuda:1"), 1, True)

    def test_cuda_probe_bf16_and_success_report_without_tensors(self):
        properties = SimpleNamespace(name="synthetic GPU", major=7, minor=0, total_memory=1024)
        with patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.device_count", return_value=1), \
                patch("torch.cuda.get_device_properties", return_value=properties), \
                patch("torch.cuda.is_bf16_supported", side_effect=AssertionError("No emulation probe")), \
                patch("torch.version.cuda", "12.0"):
            with self.assertRaisesRegex(ValueError, "lacks native bf16"):
                _runtime_environment(torch, {"device": "cuda", "precision": "bf16"}, 1, True)
            environment = _runtime_environment(torch, {"device": "cuda", "precision": "fp32"}, 1, True)
            self.assertEqual(environment["cuda_device_count"], 1)
            self.assertEqual(environment["selected_cuda_devices"][0]["compute_capability"], [7, 0])
            properties.major = 8
            environment = _runtime_environment(torch, {"device": "cuda", "precision": "bf16"}, 1, True)
            self.assertTrue(environment["selected_cuda_devices"][0]["native_bf16_architecture"])
    def test_torchrun_is_rejected(self):
        with patch.dict("os.environ", {"WORLD_SIZE": "2"}):
            with self.assertRaisesRegex(ValueError, "plain Python"):
                self._check()


if __name__ == "__main__":
    unittest.main()
