"""Full-candidate evaluation regressions; CPU multi-GPU orchestration is opt-in.

These tests create only tiny synthetic fixtures when the user runs them. They
never download data, generate quantum descriptors, or train a production model.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from test_batch_learning import SMALL_MODEL, make_manifest
from test_ddp import stop_child_tree
from synart_mech.learning import (batch_objective, evaluate, evaluate_distributed,
                                 manifest_hash, save_checkpoint)
from synart_mech.model import MechanismModel, ModelConfig


def save_evaluation_fixture(directory):
    manifest = make_manifest(directory, count=3)
    torch.manual_seed(91)
    model = MechanismModel(ModelConfig(**SMALL_MODEL))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    checkpoint = directory / "snapshot.pt"
    save_checkpoint(checkpoint, model, optimizer, config={"batch_size": 1, "accumulation_steps": 1},
                    progress={"epoch": 3, "optimizer_step": 17},
                    fingerprint=manifest_hash(manifest), world_size=2)
    return manifest, checkpoint, model


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        temporary_root = ROOT / ".tmp"
        temporary_root.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="evaluation-tests-", dir=temporary_root)
        self.root = Path(self.temporary.name)
        torch.set_num_threads(1)
        self.manifest, self.checkpoint, self.model = save_evaluation_fixture(self.root)

    def tearDown(self):
        self.temporary.cleanup()

    def test_full_and_limited_counts_signature_and_checkpoint_progress(self):
        full = evaluate(self.checkpoint, self.manifest, limit=None, batch_size=2, max_atoms=16)
        limited = evaluate(self.checkpoint, self.manifest, limit=2, batch_size=1, max_atoms=16)
        self.assertEqual(full["records"], 3)
        self.assertEqual(full["evaluated_records"], 3)
        self.assertEqual(full["dataset_records"], 3)
        self.assertTrue(full["full_dataset"])
        self.assertEqual(full["epoch"], 3)
        self.assertEqual(full["optimizer_step"], 17)
        self.assertEqual(full["manifest_sha256"], manifest_hash(self.manifest))
        self.assertEqual(limited["evaluated_records"], 2)
        self.assertFalse(limited["full_dataset"])
        self.assertEqual(full["evaluation_signature"], limited["evaluation_signature"])
        self.assertEqual(full["evaluation_signature"]["precision"], "fp32")

    def test_live_model_reused_full_candidates_and_rng_modes_restored(self):
        self.model.train()
        self.model.encoders["esp"].eval()
        modes = [module.training for module in self.model.modules()]
        weights = {name: value.clone() for name, value in self.model.state_dict().items()}
        random.seed(23)
        np.random.seed(24)
        torch.manual_seed(25)
        python_before, numpy_before, torch_before = random.getstate(), np.random.get_state(), torch.get_rng_state()
        original = batch_objective

        def noisy_objective(*args, **kwargs):
            # Even accidental global RNG use must not perturb future training.
            random.random()
            np.random.rand()
            torch.rand(1)
            return original(*args, **kwargs)

        with patch("synart_mech.learning.load_model") as loader, \
             patch("synart_mech.learning.batch_objective", side_effect=noisy_objective) as objective:
            report = evaluate_distributed(None, self.manifest, model=self.model,
                                          limit=None, batch_size=2, max_atoms=16)
        loader.assert_not_called()
        self.assertEqual(objective.call_count, 2)
        self.assertTrue(all(call.kwargs["candidate_mode"] == "full" for call in objective.call_args_list))
        self.assertEqual(report["metric_totals"]["weight"], 3)
        self.assertEqual([module.training for module in self.model.modules()], modes)
        self.assertEqual(random.getstate(), python_before)
        numpy_after = np.random.get_state()
        self.assertEqual(numpy_after[0], numpy_before[0])
        np.testing.assert_array_equal(numpy_after[1], numpy_before[1])
        self.assertEqual(numpy_after[2:], numpy_before[2:])
        torch.testing.assert_close(torch.get_rng_state(), torch_before, rtol=0, atol=0)
        for name, value in self.model.state_dict().items():
            torch.testing.assert_close(value, weights[name], rtol=0, atol=0)

    def test_batch_size_does_not_change_metric_definition(self):
        reports = [evaluate_distributed(None, self.manifest, model=self.model, batch_size=size,
                                        max_atoms=16, limit=None) for size in (1, 2)]
        for key in ("mean_loss", "teacher_forced_token_accuracy", "center_recall_at_k"):
            self.assertAlmostEqual(reports[0][key], reports[1][key], places=5, msg=key)
        self.assertEqual(reports[0]["evaluation_signature"], reports[1]["evaluation_signature"])

    def test_invalid_limit_and_empty_manifest_fail_explicitly(self):
        for limit in (0, -1, True, 1.5):
            with self.assertRaisesRegex(ValueError, "limit"):
                evaluate_distributed(None, self.manifest, model=self.model, limit=limit, max_atoms=16)
        empty = self.root / "empty.jsonl"
        empty.write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "at least one|empty"):
            evaluate_distributed(None, empty, model=self.model, max_atoms=16)

    def test_error_restores_mode_and_rng(self):
        self.model.train()
        before = torch.get_rng_state()
        with patch("synart_mech.learning.batch_objective", side_effect=ValueError("fixture failure")):
            with self.assertRaisesRegex(ValueError, "fixture failure"):
                evaluate_distributed(None, self.manifest, model=self.model, max_atoms=16)
        self.assertTrue(self.model.training)
        torch.testing.assert_close(torch.get_rng_state(), before, rtol=0, atol=0)


@unittest.skipUnless(os.environ.get("SYNART_RUN_DDP_TESTS") == "1",
                     "Set SYNART_RUN_DDP_TESTS=1 to run bounded multi-process CPU/Gloo evaluation")
@unittest.skipUnless(torch.distributed.is_available() and
                     getattr(torch.distributed, "is_gloo_available", lambda: False)(),
                     "This PyTorch build does not support Gloo")
class DistributedEvaluationTests(unittest.TestCase):
    def test_uneven_zero_work_and_collective_failure(self):
        temporary_root = ROOT / ".tmp"
        temporary_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="distributed-evaluation-", dir=temporary_root) as folder:
            directory = Path(folder)
            save_evaluation_fixture(directory)
            environment = os.environ.copy()
            for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK",
                        "ROLE_RANK", "ROLE_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
                environment.pop(key, None)
            environment.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
            command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                       "--nnodes=1", "--nproc-per-node=2", "--max-restarts=0",
                       str(ROOT / "tests" / "evaluation_worker.py"), "--workspace", str(directory)]
            options = dict(cwd=ROOT, env=environment, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            if os.name == "nt":
                options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                options["start_new_session"] = True
            process = subprocess.Popen(command, **options)
            try:
                output, _ = process.communicate(timeout=180)
            except subprocess.TimeoutExpired:
                stop_child_tree(process)
                output, _ = process.communicate(timeout=5)
                self.fail(f"Multi-process evaluation exceeded 180 seconds.\n{output}")
            self.assertEqual(process.returncode, 0, output)
            reports = [json.loads((directory / f"evaluation_rank_{rank}.json").read_text(encoding="utf-8"))
                       for rank in range(2)]
            self.assertEqual(reports[0], reports[1])
            self.assertEqual(reports[0]["full"]["evaluated_records"], 3)
            self.assertEqual(reports[0]["full"]["metric_totals"]["weight"], 3)
            self.assertEqual(reports[0]["limited"]["evaluated_records"], 1)
            self.assertFalse(reports[0]["limited"]["full_dataset"])
            self.assertIn("rank 1", reports[0]["data_error"])
            self.assertIn("rank 1", reports[0]["setup_error"])


if __name__ == "__main__":
    unittest.main()
