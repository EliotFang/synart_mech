"""Small CLI contract tests; no GPUs, process launch, datasets or training required."""
from contextlib import ExitStack
from datetime import timedelta
import os
import unittest
from unittest import mock

from synart_mech import cli


class EvaluationCliTests(unittest.TestCase):
    argv = ["evaluate", "--checkpoint", "snapshot.pt", "--manifest", "validation.jsonl"]

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(mock.patch.dict(os.environ, {
            "WORLD_SIZE": "1", "RANK": "0", "LOCAL_RANK": "0"}, clear=True))
        self.evaluate = self.stack.enter_context(mock.patch(
            "synart_mech.learning.evaluate_distributed", return_value={
                "records": 3, "manifest_records": 3, "full_dataset": True,
                "mean_loss": 1.25, "center_recall_at_k": .8,
                "teacher_forced_token_accuracy": .5, "candidate_mode": "full"}))
        self.emit = self.stack.enter_context(mock.patch("synart_mech.cli.emit"))
        self.init = self.stack.enter_context(mock.patch("torch.distributed.init_process_group"))
        self.destroy = self.stack.enter_context(mock.patch("torch.distributed.destroy_process_group"))
        self.broadcast = self.stack.enter_context(mock.patch("torch.distributed.broadcast_object_list"))
        self.stack.enter_context(mock.patch("torch.distributed.is_available", return_value=True))
        self.stack.enter_context(mock.patch("torch.distributed.is_gloo_available", return_value=True))
        self.stack.enter_context(mock.patch("torch.distributed.is_nccl_available", return_value=True))
        self.stack.enter_context(mock.patch("synart_mech.runtime.platform.system", return_value="Linux"))
        self.initialized = self.stack.enter_context(mock.patch(
            "torch.distributed.is_initialized", return_value=False))

    def distributed(self, rank=0, world=2):
        os.environ.update(WORLD_SIZE=str(world), RANK=str(rank), LOCAL_RANK=str(rank))

    def test_legacy_single_process_defaults_preserved(self):
        cli.main(self.argv)
        self.evaluate.assert_called_once_with(
            "snapshot.pt", "validation.jsonl", device="cpu", world=1, rank=0,
            limit=100, batch_size=2, max_atoms=256, center_top_k=32)
        self.assertEqual(self.emit.call_args.args[0]["split"], "validation")
        self.init.assert_not_called()
        self.destroy.assert_not_called()
        self.broadcast.assert_not_called()

    def test_full_test_evaluation_has_no_best_selection(self):
        cli.main(self.argv + ["--all", "--split", "test", "--center-top-k", "8"])
        self.assertIsNone(self.evaluate.call_args.kwargs["limit"])
        self.assertEqual(self.evaluate.call_args.kwargs["center_top_k"], 8)
        self.assertEqual(self.emit.call_args.args[0]["split"], "test")
        self.assertNotIn("best_selection", self.emit.call_args.args[0])

    def test_zero_negative_limits_and_conflicting_limits_rejected(self):
        for extra in (["--limit", "0"], ["--limit", "-1"], ["--all", "--limit", "10"]):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                cli.main(self.argv + extra)
        self.evaluate.assert_not_called()

    def test_nonpositive_batch_atoms_k_timeout_rejected(self):
        for name in ("--batch-size", "--max-atoms", "--center-top-k", "--timeout-seconds"):
            with self.subTest(name=name), self.assertRaises(SystemExit):
                cli.main(self.argv + [name, "0"])
        self.evaluate.assert_not_called()

    def test_best_selection_requires_explicit_full_validation(self):
        for extra in (["--select-best-dir", "run"],
                      ["--all", "--split", "test", "--select-best-dir", "run"]):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                cli.main(self.argv + extra)
        self.evaluate.assert_not_called()

    def test_full_validation_selects_best_and_emits_metadata(self):
        with mock.patch("synart_mech.selection.update_best", return_value={"updated": True}) as best:
            cli.main(self.argv + ["--all", "--select-best-dir", "run", "--output", "val.json"])
        args, kwargs = best.call_args
        self.assertEqual(args[:2], ("snapshot.pt", "run"))
        self.assertEqual(args[2]["split"], "validation")
        self.assertEqual(kwargs["split"], "validation")
        self.assertEqual(self.emit.call_args.args[0]["best_selection"], {"updated": True})
        self.assertEqual(self.emit.call_args.args[1], "val.json")

    def test_multi_process_rank_one_evaluates_without_output_or_selection(self):
        self.distributed(rank=1)
        with mock.patch("synart_mech.selection.update_best") as best:
            cli.main(self.argv + ["--distributed", "--all", "--select-best-dir", "run"])
        self.assertEqual(self.evaluate.call_args.kwargs["rank"], 1)
        self.assertEqual(self.evaluate.call_args.kwargs["world"], 2)
        self.assertEqual(self.init.call_args.kwargs["backend"], "gloo")
        self.assertEqual(self.init.call_args.kwargs["timeout"], timedelta(seconds=7200))
        self.emit.assert_not_called()
        best.assert_not_called()
        self.broadcast.assert_called_once()
        self.destroy.assert_called_once()

    def test_torchrun_requires_explicit_distributed_flag(self):
        self.distributed()
        with self.assertRaises(SystemExit):
            cli.main(self.argv)
        self.evaluate.assert_not_called()
        self.init.assert_not_called()

    def test_distributed_world_one_uses_no_process_group(self):
        cli.main(self.argv + ["--distributed", "--all"])
        self.assertEqual(self.evaluate.call_args.kwargs["world"], 1)
        self.init.assert_not_called()
        self.destroy.assert_not_called()

    def test_rank_zero_output_failure_is_shared_before_cleanup(self):
        self.distributed()
        self.emit.side_effect = OSError("output disk full")
        with self.assertRaisesRegex(RuntimeError, "Rank 0 evaluation output failed.*disk full"):
            cli.main(self.argv + ["--distributed", "--all"])
        self.assertIn("disk full", self.broadcast.call_args.args[0][0])
        self.destroy.assert_called_once()

    def test_rank_one_receives_rank_zero_best_failure(self):
        self.distributed(rank=1)
        def fail(payload, src):
            payload[0] = "ValueError: full validation required"
        self.broadcast.side_effect = fail
        with self.assertRaisesRegex(RuntimeError, "full validation required"):
            cli.main(self.argv + ["--distributed", "--all"])
        self.destroy.assert_called_once()

    def test_owned_group_cleaned_if_evaluation_raises(self):
        self.distributed()
        self.evaluate.side_effect = ValueError("manifest mismatch")
        with self.assertRaisesRegex(ValueError, "manifest mismatch"):
            cli.main(self.argv + ["--distributed", "--all"])
        self.destroy.assert_called_once()

    def test_existing_matching_group_not_destroyed(self):
        self.distributed()
        self.initialized.return_value = True
        with mock.patch("torch.distributed.get_world_size", return_value=2), \
                mock.patch("torch.distributed.get_rank", return_value=0):
            cli.main(self.argv + ["--distributed"])
        self.init.assert_not_called()
        self.destroy.assert_not_called()

    def test_cuda_bound_before_nccl_group_uses_local_rank(self):
        self.distributed(rank=1)
        events = []
        with mock.patch("torch.cuda.is_available", return_value=True), \
                mock.patch("torch.cuda.device_count", return_value=2), \
                mock.patch("torch.cuda.set_device", side_effect=lambda index: events.append(("cuda", index))):
            self.init.side_effect = lambda **kwargs: events.append(("init", kwargs["backend"]))
            cli.main(self.argv + ["--distributed", "--device", "cuda", "--timeout-seconds", "123"])
        self.assertEqual(events, [("cuda", 1), ("init", "nccl")])
        self.assertEqual(self.evaluate.call_args.kwargs["device"], "cuda:1")
        self.assertEqual(self.init.call_args.kwargs["timeout"], timedelta(seconds=123))


if __name__ == "__main__":
    unittest.main()
