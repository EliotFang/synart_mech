"""No-model tests: no Torch, checkpoints, xTB or feature recalculation."""
from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/generate_synart_step_predictions.py"
SPEC = importlib.util.spec_from_file_location("synart_step_export_fixture", SCRIPT)
exporter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(exporter)


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def requests(self, rows):
        path = self.root / "requests.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def test_request_whitelist_discards_all_target_fields(self):
        rows = exporter.read_requests(self.requests([{
            "row_id": "1:a", "gt_line_number": 1, "source_smiles": "O",
            "source_npz": "states/source.npz", "target": "forbidden.npz",
            "target_smiles": "N", "target_esp": [999], "metadata": {"target": "N"}}]))
        self.assertEqual(set(rows[0]), {"row_id", "gt_line_number", "source_smiles", "source_npz"})

    def test_missing_and_duplicate_identity_are_fatal(self):
        for rows in ([{"source_smiles": "O"}], [{"row_id": "x"}, {"row_id": "x"}],
                     [{"gt_line_number": 1}, {"gt_line_number": 1}], [{"gt_line_number": True}]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                exporter.read_requests(self.requests(rows))

    def test_bad_json_cannot_be_silently_skipped(self):
        path = self.root / "broken.jsonl"
        path.write_text('{"row_id":"x"}\nnot json\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "original ID"):
            exporter.read_requests(path)

    def test_input_error_keeps_identity_and_next_request_runs(self):
        rows = [{"row_id": "1:a", "source_smiles": "bad"}, {"row_id": "2:b", "source_smiles": "O"}]
        def load(row):
            if row["row_id"] == "1:a":
                raise exporter.InputError("bad source")
            return {"source": {"marker": "source only"}, "condition": {}}
        calls = []
        def predict(model, record, **options):
            calls.append((record, options))
            return {"candidates": [{"state": {"be": [[999]], "structure": {"smiles": "O"}}, "weighted_score": 0.5}]}
        stream = io.StringIO()
        counts = exporter.export_predictions(rows, stream, object(), {}, load_source=load, predict_one=predict)
        output = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual(counts["rows"], 2)
        self.assertEqual(output[0]["row_id"], "1:a")
        self.assertEqual(output[0]["status"], "input_error")
        self.assertEqual(output[0]["candidates"], [])
        self.assertEqual(output[1]["candidates"], [{"smiles": "O", "weighted_score": 0.5}])
        self.assertEqual(set(calls[0][0]), {"source", "condition"})
        self.assertEqual(calls[0][1]["max_steps"], 1)

    def test_model_and_memory_errors_propagate(self):
        for error in (RuntimeError("CUDA OOM"), MemoryError("allocation"), ValueError("bug in model")):
            with self.subTest(error=type(error).__name__):
                def fail(*args, **kwargs):
                    raise error
                with self.assertRaises(type(error)):
                    exporter.export_predictions([{"row_id": "x"}], io.StringIO(), object(), {},
                                                load_source=lambda row: {}, predict_one=fail)

    def test_invalid_candidate_slots_are_preserved(self):
        candidates = [None, {"state": {"structure": {"available": False, "error": "invalid"}}},
                      {"state": {"structure": {"available": True, "smiles": "O"}}}]
        output = exporter.compact_candidates(candidates)
        self.assertEqual(len(output), 3)
        self.assertIsNone(output[0])
        self.assertIsNone(output[1]["smiles"])
        self.assertEqual(output[2]["smiles"], "O")

    def test_multi_step_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "max_steps=1"):
            exporter.export_predictions([], io.StringIO(), None, {}, load_source=None,
                                        predict_one=None, search_options={"max_steps": 2})

    def test_supervision_matches_single_predict_gating(self):
        self.assertEqual(exporter._supervision_options({}), {"enable_stop": False, "enable_feasibility": False})
        options = exporter._supervision_options({"supervision": {
            "stop_labels_seen": {"0": 10, "1": 5}, "feasibility_labels_seen": {"1": 5}}})
        self.assertTrue(options["enable_stop"])
        self.assertFalse(options["enable_feasibility"])

    def test_temperature_is_positive_kelvin_or_unknown(self):
        self.assertFalse(exporter._temperature({})["temperature_mask"])
        self.assertEqual(exporter._temperature({"temperature_kelvin": 300})["temperature_kelvin"], 300)
        for value in (0, -1, True, "300", float("nan")):
            with self.subTest(value=value), self.assertRaises(exporter.InputError):
                exporter._temperature({"temperature_kelvin": value})

    def fixture_state(self):
        from physics_backend.chemistry import smiles_to_be
        smiles = "[O:1]([H:2])[H:3]"
        state = smiles_to_be(smiles)
        n = len(state["atom_maps"])
        state["coordinates"] = np.zeros((n, 3), np.float32)
        for name, width in (("esp", 5), ("steric", 5), ("orbital", 8)):
            state[name] = np.zeros((n, 1, width), np.float32)
            state[name + "_mask"] = np.ones((n, 1), bool)
        return smiles, state

    def test_source_npz_identity_and_reordered_atom_axes(self):
        smiles, state = self.fixture_state()
        path = self.root / "source.npz"
        order = np.asarray([2, 0, 1])
        state = {key: value[np.ix_(order, order)] if key == "be" else value[order]
                 for key, value in state.items()}
        np.savez(path, **state)
        record = exporter.source_record({"source_smiles": smiles, "source_npz": path.name}, request_dir=self.root)
        self.assertEqual(set(record), {"source", "condition"})
        np.testing.assert_array_equal(record["source"]["atom_maps"], state["atom_maps"])

    def test_wrong_source_maps_or_be_do_not_reach_model(self):
        for field in ("atom_maps", "be"):
            with self.subTest(field=field):
                smiles, state = self.fixture_state()
                if field == "atom_maps":
                    state[field] = state[field] + 10
                else:
                    state[field][0, 0] += 2
                np.savez(self.root / "wrong.npz", **state)
                with self.assertRaises(exporter.InputError):
                    exporter.source_record({"source_smiles": smiles, "source_npz": "wrong.npz"}, request_dir=self.root)

    def test_no_implicit_feature_calculation_and_atom_limit(self):
        smiles, _ = self.fixture_state()
        with self.assertRaisesRegex(exporter.InputError, "Missing source_npz"):
            exporter.source_record({"source_smiles": smiles}, request_dir=self.root)
        with self.assertRaisesRegex(exporter.InputError, "max_atoms=2"):
            exporter.source_record({"source_smiles": smiles}, request_dir=self.root, max_atoms=2)

    def test_malformed_source_is_recoverable(self):
        with self.assertRaises(exporter.InputError):
            exporter.source_record({"source_smiles": "broken"}, request_dir=self.root)

    def test_export_round_trip_through_common_evaluator(self):
        spec = importlib.util.spec_from_file_location("export_common_integration", SCRIPT.with_name("evaluate_step_common.py"))
        evaluator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(evaluator)
        gt_file = self.root / "gt.txt"
        gt_file.write_text("O>>O|seq\nN>>N|seq\n", encoding="utf-8")
        gt = evaluator.read_gt(gt_file)
        rows = [{"row_id": item["row_id"], "gt_line_number": item["line_number"],
                 "sequence_id": item["sequence_id"], "source_smiles": item["source"]} for item in gt]
        def load(row):
            if row["gt_line_number"] == 2:
                raise exporter.InputError("missing NPZ")
            return {"source": {}, "condition": {}}
        output = self.root / "synart.jsonl"
        with output.open("w", encoding="utf-8") as stream:
            exporter.export_predictions(rows, stream, None, {}, load_source=load,
                predict_one=lambda *a, **kw: {"candidates": [None, {"state": {"structure": {"smiles": "O"}}}]})
        report = evaluator.count_hits(gt, evaluator.read_synart(output))
        self.assertEqual(report["top1"], 0)
        self.assertEqual(report["top5"], 0.5)
        self.assertEqual(report["failed_predictions"], 1)
        self.assertEqual(report["missing_predictions"], 0)


if __name__ == "__main__":
    unittest.main()
