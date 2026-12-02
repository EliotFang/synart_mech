"""Stop-signal races at multi-GPU collective boundaries; no training is run."""
import unittest
from unittest.mock import patch

import torch

from synart_mech.trainer import _sync_stop_request


class StopSynchronizationTests(unittest.TestCase):
    def test_single_process_never_calls_distributed_collective(self):
        stop = {"requested": False}
        with patch("synart_mech.trainer.dist.all_reduce") as reduce:
            self.assertFalse(_sync_stop_request(stop, torch.device("cpu"), 1))
            stop["requested"] = True
            self.assertTrue(_sync_stop_request(stop, torch.device("cpu"), 1))
        reduce.assert_not_called()

    def test_remote_rank_request_becomes_sticky_local_request(self):
        stop = {"requested": False}

        def another_rank_requested(flag, **kwargs):
            flag.fill_(1)

        with patch("synart_mech.trainer.dist.all_reduce", side_effect=another_rank_requested) as reduce:
            snapshot = _sync_stop_request(stop, torch.device("cpu"), 4)
        self.assertTrue(snapshot)
        self.assertTrue(stop["requested"])
        self.assertEqual(reduce.call_count, 1)

    def test_signal_during_collective_is_not_lost_to_stale_false_snapshot(self):
        stop = {"requested": False}

        def handler_arrives_after_flag_was_captured(flag, **kwargs):
            self.assertEqual(flag.item(), 0)
            stop["requested"] = True  # Simulate SIGTERM after collective input was captured.

        with patch("synart_mech.trainer.dist.all_reduce", side_effect=handler_arrives_after_flag_was_captured):
            snapshot = _sync_stop_request(stop, torch.device("cpu"), 4)
        self.assertFalse(snapshot, "All ranks must use the same completed collective result")
        self.assertTrue(stop["requested"], "A newer handler request must survive the stale result")
        with patch("synart_mech.trainer.dist.all_reduce"):
            next_snapshot = _sync_stop_request(stop, torch.device("cpu"), 4)
        self.assertTrue(next_snapshot, "The next collective boundary must observe the pending request")

    def test_signal_after_snapshot_cannot_change_current_control_branch(self):
        stop = {"requested": False}
        with patch("synart_mech.trainer.dist.all_reduce"):
            snapshot = _sync_stop_request(stop, torch.device("cpu"), 4)
            stop["requested"] = True
            current_action = "stop" if snapshot else "continue"
            next_snapshot = _sync_stop_request(stop, torch.device("cpu"), 4)
        self.assertEqual(current_action, "continue")
        self.assertTrue(next_snapshot)


if __name__ == "__main__":
    unittest.main()
