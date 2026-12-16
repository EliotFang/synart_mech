"""Protocol edge tests without model inference."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/evaluate_step_common.py"
SPEC = importlib.util.spec_from_file_location("common_step_edges", SCRIPT)
ev = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ev)


class EdgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def write(self, name, text):
        path = self.root / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_flowER_annotation_fields_are_not_part_of_target(self):
        gt = ev.read_gt(self.write("gt.txt", "C>>O|class|condition|step|seq\n"))
        self.assertEqual(gt[0]["target"], "O")
        self.assertEqual(gt[0]["sequence_id"], "seq")

    def test_blank_prediction_keeps_output_order_slot(self):
        rows = ev.read_synart(self.write("pred.jsonl", '{"gt_line_number":1,"topk":["O"]}\n\n# bad prediction\n'))
        self.assertEqual(len(rows), 3)
        self.assertEqual([row["prediction_line_number"] for row in rows], [1, 2, 3])
        self.assertTrue(rows[1]["error"])
        self.assertTrue(rows[2]["error"])

    def test_nonconserved_top_candidate_is_invalid_without_rank_promotion(self):
        gt = ev.read_gt(self.write("gt.txt", "C>>O|seq\n"))
        rows = ev.read_flower(self.write("p.jsonl", json.dumps({"gt_line_number": 1,
            "predictions": [["O", 10, False], ["O", 5, True]]}) + "\n"))
        report = ev.count_hits(gt, rows)
        self.assertEqual(report["top1"], 0)
        self.assertEqual(report["top5"], 1)

    def test_failed_status_alone_cannot_produce_hit(self):
        gt = ev.read_gt(self.write("gt.txt", "C>>O|seq\n"))
        for status in ("input_error", "parse_error"):
            rows = ev.read_synart(self.write("p.jsonl", json.dumps({"gt_line_number": 1,
                "status": status, "candidates": ["O"]}) + "\n"))
            self.assertEqual(ev.count_hits(gt, rows)["top5"], 0)

    def test_producer_input_hash_must_match_ground_truth(self):
        with self.assertRaisesRegex(ValueError, "input_sha256"):
            ev.check_input_hash([{"input_sha256": "wrong"}], "expected")
        self.assertEqual(ev.check_input_hash([{"input_sha256": "same"}, {}], "same"),
                         {"rows_with_verified_input_hash": 1, "rows_without_input_hash": 1})


if __name__ == "__main__":
    unittest.main()
