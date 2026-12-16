"""Electronic-state export contracts without Torch, models, or quantum jobs."""
from __future__ import annotations

import copy
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/generate_synart_step_predictions.py"
SPEC = importlib.util.spec_from_file_location("synart_electronic_export_fixture", SCRIPT)
exporter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(exporter)


def prediction_fixture():
    """A model-free payload with distinct policy, repair, and validation fields."""
    validation = {"version": "test_rules", "valid": True, "issues": [],
                  "warnings": [{"code": "scope_note"}]}
    metadata = {
        "event_status": "changed",
        "electronic_validation": validation,
        "repair": {
            "parent_edits": [[0, 0, -2], [0, 3, 1]],
            "changes": [{"kind": "hydrogen_assignment", "atom_map": 4}],
            "solver_status": "repaired_unique",
            "score_mode": "original_policy_teacher_forced",
        },
    }
    diagnostics = {
        "mode": "repair", "decoder_calls": 9, "invalid_commits": 1,
        "repair_calls": 1, "repairs_rescored": 1, "repairs_unscorable": 0,
        "rejected": [{
            "edits": [[0, 0, -2], [0, 3, 1]],
            "reason": "electronic_or_rdkit_validation",
            "validation": {"valid": False, "issues": [{"code": "hydrogen_multiple_bonds"}]},
            "ledger": {"atomic_numbers": [8, 1, 17, 1], "atom_maps": [1, 2, 3, 4],
                       "atom_stereo": [0, 0, 0, 0], "nonbonding": [4, 0, 6, 0],
                       "bonds": [[0, 1, 1], [0, 3, 1], [2, 3, 1]]},
        }],
    }
    candidate = {
        "state": {
            "be": [[4, 1, 0, 1], [1, 0, 0, 0], [0, 0, 8, 0], [1, 0, 0, 0]],
            "structure": {"available": True, "smiles": "[H]O[H].[Cl-]",
                          "mapped_smiles": "[O:1]([H:2])[H:4].[Cl-:3]"},
            "electronic_validation": validation,
        },
        "edits": [[0, 0, -2], [0, 3, 1], [2, 2, 2], [2, 3, -1]],
        "event_metadata": metadata,
        "terminal": False,
        "policy_log_probability": -3.75,
        "ranking_score": 0.4,
        "weighted_score": -3.35,
        "feasibility": {"available": False, "calibrated": False},
    }
    return {
        "candidates": [candidate], "electronic_diagnostics": diagnostics,
        "attempts": 2, "search_settings": {"electronic_constraints": {"mode": "repair"}},
        "rejected": [{"reason": "cycle", "detail": "unchanged state"}],
    }


class ElectronicExportTests(unittest.TestCase):
    def test_default_diagnostics_path(self):
        self.assertEqual(
            exporter._diagnostics_path(Path("run.jsonl")),
            Path("run.diagnostics.jsonl.gz"),
        )

    def test_compact_main_and_full_diagnostics_are_split(self):
        prediction = prediction_fixture()
        prediction["candidates"][0]["state"]["electronic_validation"]["atom_states"] = [
            {"index": 0, "atomic_number": 8}
        ]
        before = copy.deepcopy(prediction)
        main = io.StringIO()
        diagnostics = io.StringIO()
        exporter.export_predictions(
            [{"row_id": "5:split", "source_smiles": "source"}],
            main, None, {},
            load_source=lambda row: {"source": {}},
            predict_one=lambda *args, **kwargs: prediction,
            diagnostics_stream=diagnostics,
        )
        compact = json.loads(main.getvalue())
        full = json.loads(diagnostics.getvalue())

        self.assertEqual(full["electronic_diagnostics"], prediction["electronic_diagnostics"])
        self.assertEqual(full["candidates"][0]["event_metadata"],
                         prediction["candidates"][0]["event_metadata"])
        self.assertIn("rejected", full["electronic_diagnostics"])
        self.assertIn("atom_states",
                      full["candidates"][0]["electronic_validation"])

        self.assertNotIn("electronic_diagnostics", compact)
        self.assertEqual(
            set(compact["candidates"][0]),
            {"terminal", "policy_log_probability", "ranking_score", "weighted_score",
             "feasibility", "smiles"},
        )
        self.assertNotIn("electronic_constraints",
                         compact["search_settings"])
        self.assertEqual(compact["candidates"][0]["smiles"], "[H]O[H].[Cl-]")
        self.assertEqual(prediction, before, "Compaction must not mutate diagnostics")

    def test_source_only_export_preserves_mapped_edits_diagnostics_and_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            request_path = Path(directory) / "requests.jsonl"
            request_path.write_text(json.dumps({
                "row_id": "1:electronic", "gt_line_number": 1, "sequence_id": "synthetic",
                "source_smiles": "[H][O-].[H]Cl", "source_npz": "source.npz",
                "temperature_kelvin": 298.15,
                "target": "DO_NOT_READ.npz", "target_smiles": "answer must not be used",
                "target_be": [[123]], "target_esp": [456], "target_steric": [789],
                "target_orbital": [999], "metadata": {"target": "hidden answer"},
            }) + "\n", encoding="utf-8")
            rows = exporter.read_requests(request_path)
        prediction = prediction_fixture()
        before = copy.deepcopy(prediction)
        record = {"source": {"source_features": "opaque source-only fixture"},
                  "condition": {"temperature_kelvin": 298.15, "temperature_mask": True}}
        model = object()
        seen = []

        def load_source(row):
            self.assertEqual(set(row), {"row_id", "gt_line_number", "sequence_id", "source_smiles",
                                        "source_npz", "temperature_kelvin"})
            return record

        def predict_one(actual_model, actual_record, **options):
            self.assertIs(actual_model, model)
            self.assertIs(actual_record, record)
            self.assertEqual(set(actual_record), {"source", "condition"})
            self.assertEqual(options["electronic_constraints"], {"mode": "repair", "max_repair_events": 2})
            self.assertEqual(options["max_steps"], 1)
            self.assertTrue(options["include_smiles"])
            seen.append(actual_record)
            return prediction

        stream = io.StringIO()
        counts = exporter.export_predictions(
            rows, stream, model, {}, load_source=load_source, predict_one=predict_one,
            search_options={"electronic_constraints": {"mode": "repair", "max_repair_events": 2}},
            requests_sha256="request-fingerprint")
        result = json.loads(stream.getvalue())
        self.assertEqual(len(seen), 1)
        self.assertEqual(counts, {"rows": 1, "ok": 1, "input_error": 0, "empty_candidates": 0})
        self.assertEqual(result["row_id"], "1:electronic")
        self.assertEqual(result["requests_sha256"], "request-fingerprint")
        self.assertEqual(result["electronic_diagnostics"], prediction["electronic_diagnostics"])
        self.assertEqual(result["rejected"], prediction["rejected"])
        self.assertEqual(result["search_settings"], prediction["search_settings"])
        actual, expected = result["candidates"][0], prediction["candidates"][0]
        for key in ("edits", "event_metadata", "terminal", "policy_log_probability", "ranking_score",
                    "weighted_score", "feasibility"):
            self.assertEqual(actual[key], expected[key], key)
        self.assertEqual(actual["electronic_validation"], expected["state"]["electronic_validation"])
        self.assertEqual(actual["mapped_smiles"], expected["state"]["structure"]["mapped_smiles"])
        self.assertEqual(actual["smiles"], expected["state"]["structure"]["smiles"])
        self.assertNotIn("state", actual)
        self.assertNotIn("be", actual)
        self.assertEqual(prediction, before, "Export must not mutate model output or repair provenance")
        self.assertNotIn("target", result)

    def test_unrenderable_candidate_keeps_rank_and_sparse_electronic_evidence(self):
        prediction = prediction_fixture()
        failed = copy.deepcopy(prediction["candidates"][0])
        failed["state"]["structure"] = {"available": False, "smiles": None,
                                         "mapped_smiles": "untrusted_failed_rendering",
                                         "error": "Invalid local valence"}
        failed["state"]["electronic_validation"] = {"valid": False, "issues": [{"code": "valence"}]}
        prediction["candidates"].insert(0, failed)
        stream = io.StringIO()
        exporter.export_predictions(
            [{"row_id": "2:render", "source_smiles": "source"}], stream, None, {},
            load_source=lambda row: {"source": {}}, predict_one=lambda *args, **kwargs: prediction)
        result = json.loads(stream.getvalue())
        self.assertEqual(len(result["candidates"]), 2)
        self.assertIsNone(result["candidates"][0]["smiles"])
        self.assertNotIn("mapped_smiles", result["candidates"][0])
        self.assertEqual(result["candidates"][0]["structure_error"], "Invalid local valence")
        self.assertFalse(result["candidates"][0]["electronic_validation"]["valid"])
        self.assertEqual(result["candidates"][0]["edits"], failed["edits"])
        self.assertEqual(result["candidates"][0]["event_metadata"], failed["event_metadata"])
        self.assertEqual(result["candidates"][1]["smiles"], "[H]O[H].[Cl-]")
        self.assertEqual(result["electronic_diagnostics"], prediction["electronic_diagnostics"])

    def test_empty_output_preserves_rejected_ledgers_without_inventing_stop(self):
        prediction = prediction_fixture()
        prediction["candidates"] = []
        stream = io.StringIO()
        counts = exporter.export_predictions(
            [{"row_id": "3:empty", "source_smiles": "source"}], stream, None, {},
            load_source=lambda row: {"source": {}}, predict_one=lambda *args, **kwargs: prediction)
        result = json.loads(stream.getvalue())
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["candidates"], [])
        self.assertEqual(counts["empty_candidates"], 1)
        self.assertEqual(result["electronic_diagnostics"]["rejected"][0]["ledger"],
                         prediction["electronic_diagnostics"]["rejected"][0]["ledger"])
        self.assertNotIn("terminal", result)

    def test_legacy_prediction_does_not_fabricate_electronic_provenance(self):
        stream = io.StringIO()
        exporter.export_predictions(
            [{"row_id": "4:legacy", "source_smiles": "O"}], stream, None, {},
            load_source=lambda row: {"source": {}},
            predict_one=lambda *args, **kwargs: {"candidates": [{"smiles": "O", "ranking_score": 0.1}]})
        result = json.loads(stream.getvalue())
        self.assertEqual(result["candidates"], [{"smiles": "O", "ranking_score": 0.1}])
        self.assertNotIn("electronic_diagnostics", result)
        self.assertNotIn("event_metadata", result["candidates"][0])
        self.assertNotIn("mapped_smiles", result["candidates"][0])


if __name__ == "__main__":
    unittest.main()
