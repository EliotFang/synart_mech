"""Standalone evaluator regression tests; no model, Torch, weights or xTB.

The script is loaded by filename so these tests do not import synart_mech or
either prediction model. Only RDKit is required beyond the standard library.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_step_common.py"


class CommonStepEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import rdkit  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("RDKit is required for chemical canonicalization")
        spec = importlib.util.spec_from_file_location("evaluate_step_common_under_test", SCRIPT)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load standalone evaluator: {SCRIPT}")
        cls.evaluator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.evaluator)

    def setUp(self):
        temp_root = Path(__file__).resolve().parents[1] / ".work" / "tests"
        temp_root.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(prefix="step_common_", dir=temp_root)
        self.root = Path(self.tmp.name)
        self.file_counter = 0

    def tearDown(self):
        self.tmp.cleanup()

    def text_file(self, text, suffix=".txt"):
        self.file_counter += 1
        path = self.root / f"fixture_{self.file_counter}{suffix}"
        path.write_text(text, encoding="utf-8")
        return path

    def jsonl_file(self, rows):
        return self.text_file("".join(json.dumps(row) + "\n" for row in rows), ".jsonl")

    def gt(self, text="C>>CO|seq-a\n", **kwargs):
        return self.evaluator.read_gt(self.text_file(text), **kwargs)

    def predictions(self, rows, reader="synart"):
        return getattr(self.evaluator, f"read_{reader}")(self.jsonl_file(rows))

    @staticmethod
    def identified(gt_row, candidates):
        return {"row_id": gt_row["row_id"], "topk": candidates}

    def run_cli(self, *arguments):
        return subprocess.run(
            [sys.executable, "-B", str(SCRIPT), *[str(arg) for arg in arguments]],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8"),
            timeout=30,
        )

    def test_explicit_and_bracket_hydrogens_are_equivalent(self):
        canonical = self.evaluator.canonical_smiles
        for left, right in [
            ("[H][O][H]", "[OH2]"),
            ("[H][C]([H])([H])[H]", "[CH4]"),
            ("[H:3][O:2][C:1]([H:4])([H:5])[H:6]", "[CH3:1][OH:2]"),
        ]:
            with self.subTest(left=left, right=right):
                self.assertIsNotNone(canonical(left))
                self.assertEqual(canonical(left), canonical(right))

    def test_atom_maps_and_component_order_do_not_change_match(self):
        canonical = self.evaluator.canonical_smiles
        self.assertEqual(
            canonical("[Na+:9].[Cl-:2].[CH3:4][OH:8]"),
            canonical("OC.[Cl-].[Na+]"),
        )

    def test_isotopes_survive_both_stereo_policies(self):
        for stereo in ("ignore", "preserve"):
            with self.subTest(stereo=stereo):
                canonical = lambda value: self.evaluator.canonical_smiles(value, stereo=stereo)
                self.assertNotEqual(canonical("[13CH4]"), canonical("C"))
                self.assertNotEqual(canonical("[2H]O"), canonical("O"))
                self.assertEqual(canonical("[13CH4:91]"), canonical("[13CH4]"))

    def test_stereo_ignore_and_preserve_tetrahedral_and_double_bond(self):
        pairs = [("F[C@H](Cl)Br", "F[C@@H](Cl)Br"), ("F/C=C/F", "F/C=C\\F")]
        for left, right in pairs:
            with self.subTest(left=left):
                self.assertEqual(self.evaluator.canonical_smiles(left, stereo="ignore"),
                                 self.evaluator.canonical_smiles(right, stereo="ignore"))
                self.assertNotEqual(self.evaluator.canonical_smiles(left, stereo="preserve"),
                                    self.evaluator.canonical_smiles(right, stereo="preserve"))

    def test_bad_canonical_input_is_not_a_valid_product(self):
        for value in (None, "", " ", "not_a_smiles", "C1CC", 17):
            with self.subTest(value=value):
                self.assertIsNone(self.evaluator.canonical_smiles(value))

    def test_invalid_first_candidate_does_not_promote_second_to_top1(self):
        gt = self.gt()
        predictions = self.predictions([self.identified(gt[0], ["not_a_smiles", "CO"])])
        metrics = self.evaluator.count_hits(gt, predictions)
        self.assertEqual(metrics["top1_hits"], 0)
        self.assertEqual(metrics["top5_hits"], 1)
        self.assertEqual(metrics["usable_rows"], 1)

    def test_unusable_candidate_object_keeps_its_rank_slot(self):
        gt = self.gt()
        predictions = self.predictions([self.identified(gt[0], [{"score": 0.9}, {"smiles": "CO"}])])
        metrics = self.evaluator.count_hits(gt, predictions)
        self.assertEqual(metrics["top1_hits"], 0)
        self.assertEqual(metrics["top5_hits"], 1)

    def test_top5_is_always_five_even_when_requested_k_is_one(self):
        gt = self.gt("CO>>CCCCC|seq-a\n")
        predictions = self.predictions([self.identified(gt[0], ["C", "CC", "CCC", "CCCC", "CCCCC"])])
        metrics = self.evaluator.count_hits(gt, predictions, k=1)
        self.assertEqual(metrics["top1_hits"], 0)
        self.assertEqual(metrics["top5_hits"], 1)
        self.assertEqual(metrics["topk_hits"], 0)
        self.assertEqual(metrics["k"], 1)

    def test_top5_does_not_expand_to_requested_k(self):
        gt = self.gt("CO>>CCCCCC|seq-a\n")
        predictions = self.predictions([self.identified(gt[0], ["C", "CC", "CCC", "CCCC", "CCCCC", "CCCCCC"])])
        metrics = self.evaluator.count_hits(gt, predictions, k=7)
        self.assertEqual(metrics["top5_hits"], 0)
        self.assertEqual(metrics["topk_hits"], 1)
        self.assertEqual(metrics["topk"], 1.0)

    def test_stereo_policy_is_applied_when_scoring(self):
        path = self.text_file("CC>>F[C@H](Cl)Br|seq-a\n")
        gt = self.evaluator.read_gt(path, stereo="preserve")
        predictions = self.predictions([self.identified(gt[0], ["F[C@@H](Cl)Br"])])
        self.assertEqual(self.evaluator.count_hits(gt, predictions, stereo="preserve")["top1_hits"], 0)
        self.assertEqual(self.evaluator.count_hits(gt, predictions, stereo="ignore")["top1_hits"], 1)

    def test_reordered_and_missing_predictions_align_by_row_id(self):
        gt = self.gt("C>>CO|same-seq\nC>>CN|same-seq\nC>>CF|same-seq\n")
        predictions = self.predictions([self.identified(gt[2], ["CF"]), self.identified(gt[0], ["CO"])])
        metrics = self.evaluator.count_hits(gt, predictions)
        self.assertEqual(metrics["gt_rows"], 3)
        self.assertEqual(metrics["usable_rows"], 3)
        self.assertEqual(metrics["top1_hits"], 2)
        self.assertAlmostEqual(metrics["top1"], 2 / 3)

    def test_gt_line_number_is_physical_line_number_not_prediction_position(self):
        gt = self.gt("# header\nC>>CO|a\n\nC>>CN|b\n")
        self.assertEqual([row["line_number"] for row in gt], [2, 4])
        predictions = self.predictions([
            {"gt_line_number": 4, "topk": ["CN"]},
            {"gt_line_number": 2, "topk": ["CO"]},
        ])
        self.assertEqual(self.evaluator.count_hits(gt, predictions)["top1_hits"], 2)

    def test_same_row_count_with_unknown_ids_is_rejected(self):
        gt = self.gt("C>>CO|a\nC>>CN|b\n")
        predictions = self.predictions([
            {"row_id": "wrong-first-id", "topk": ["CO"]},
            {"row_id": "wrong-second-id", "topk": ["CN"]},
        ])
        for allow_positional in (False, True):
            with self.subTest(allow_positional=allow_positional):
                with self.assertRaises(ValueError):
                    self.evaluator.count_hits(gt, predictions, allow_positional=allow_positional)

    def test_duplicate_prediction_ids_are_rejected(self):
        gt = self.gt("C>>CO|a\nC>>CN|b\n")
        predictions = self.predictions([self.identified(gt[0], ["CO"]), self.identified(gt[0], ["CN"])])
        for allow_positional in (False, True):
            with self.subTest(allow_positional=allow_positional):
                with self.assertRaises(ValueError):
                    self.evaluator.count_hits(gt, predictions, allow_positional=allow_positional)

    def test_duplicate_reactions_have_distinct_ids_and_cannot_use_sequence_as_id(self):
        path = self.text_file("C>>CO|same-sequence\nC>>CO|same-sequence\n")
        gt = self.evaluator.read_gt(path)
        self.assertEqual(len({row["row_id"] for row in gt}), 2)
        self.assertEqual([r["row_id"] for r in gt], [r["row_id"] for r in self.evaluator.read_gt(path)])
        predictions = self.predictions([
            {"source": "C", "target": "CO", "sequence_id": "same-sequence", "topk": ["CO"]},
            {"source": "C", "target": "CO", "sequence_id": "same-sequence", "topk": ["CO"]},
        ])
        with self.assertRaises(ValueError):
            self.evaluator.count_hits(gt, predictions)
        identified = self.predictions([self.identified(gt[1], ["N"]), self.identified(gt[0], ["CO"])])
        self.assertEqual(self.evaluator.count_hits(gt, identified)["top1_hits"], 1)

    def test_bad_gt_is_an_error_by_default(self):
        for text in ("not_a_smiles>>CO|a\n", "C>>not_a_smiles|a\n", "C>>CO\n", "C>CO|a\n"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    self.gt(text)

    def test_record_policy_retains_bad_gt_row_and_stable_identity(self):
        path = self.text_file("# header\nC>>CO|same\nC>>not_a_smiles|same\n\nC>>CN|same\n")
        gt = self.evaluator.read_gt(path, invalid_policy="record")
        self.assertEqual([row["line_number"] for row in gt], [2, 3, 5])
        self.assertEqual([row["valid"] for row in gt], [True, False, True])
        self.assertTrue(gt[1]["error"])
        self.assertEqual(len({row["row_id"] for row in gt}), 3)
        again = self.evaluator.read_gt(path, invalid_policy="record")
        self.assertEqual([r["row_id"] for r in gt], [r["row_id"] for r in again])

    def test_invalid_json_row_is_retained_without_positional_shift(self):
        gt = self.gt("C>>CO|a\nC>>CN|b\n")
        for reader in (self.evaluator.read_synart, self.evaluator.read_flower):
            with self.subTest(reader=reader.__name__):
                path = self.text_file('{"topk": broken JSON}\n{"topk": ["CN"]}\n', ".jsonl")
                predictions = reader(path)
                self.assertEqual(len(predictions), 2)
                self.assertEqual([r["line_number"] for r in predictions], [1, 2])
                self.assertTrue(predictions[0]["error"])
                metrics = self.evaluator.count_hits(gt, predictions, allow_positional=True)
                self.assertEqual(metrics["usable_rows"], 2)
                self.assertEqual(metrics["top1_hits"], 1)
                self.assertEqual(metrics["top1"], 0.5)

    def test_native_predictions_require_explicit_positional_opt_in_and_equal_length(self):
        gt = self.gt("C>>CO|a\nC>>CN|b\n")
        predictions = self.evaluator.read_flower(self.text_file("0|0|[('CO', 3, True)]\n0|0|[('CN', 2, True)]\n"))
        with self.assertRaises(ValueError):
            self.evaluator.count_hits(gt, predictions)
        self.assertEqual(self.evaluator.count_hits(gt, predictions, allow_positional=True)["top1_hits"], 2)
        with self.assertRaises(ValueError):
            self.evaluator.count_hits(gt, predictions[:1], allow_positional=True)

    def test_native_frequency_ties_preserve_original_candidate_order(self):
        gt = self.gt("C>>N|a\n")
        predictions = self.evaluator.read_flower(self.text_file("0|0|[('N', 7, True), ('C', 7, True), ('O', 2, True)]\n"))
        metrics = self.evaluator.count_hits(gt, predictions, allow_positional=True)
        self.assertEqual(metrics["top1_hits"], 1)
        self.assertEqual(predictions[0]["topk"][:2], ["N", "C"])

    def test_json_frequency_ties_preserve_original_candidate_order(self):
        gt = self.gt("C>>N|a\n")
        predictions = self.predictions([{"row_id": gt[0]["row_id"], "predictions": [["N", 7], ["C", 7], ["O", 2]]}], reader="flower")
        self.assertEqual(self.evaluator.count_hits(gt, predictions)["top1_hits"], 1)

    def test_prepare_exports_only_source_fields_and_retains_original_ids(self):
        gt_path = self.text_file("# header\nC>>CO|a\nC>>not_a_smiles|bad\nC>>CN|b\n")
        gt = self.evaluator.read_gt(gt_path, invalid_policy="record")
        directory = self.root / "prepared"
        result = self.run_cli("--gt", gt_path, "--prepare-dir", directory, "--invalid-gt", "record")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        sources = [json.loads(line) for line in (directory / "sources.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([row["row_id"] for row in sources], [gt[0]["row_id"], gt[2]["row_id"]])
        self.assertEqual([row["gt_line_number"] for row in sources], [2, 4])
        for row in sources:
            self.assertEqual(set(row), {"row_id", "gt_line_number", "source_smiles", "sequence_id"})
            self.assertEqual(row["source_smiles"], "C")
        invalid = [json.loads(line) for line in (directory / "invalid_ground_truth.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([row["row_id"] for row in invalid], [gt[1]["row_id"]])
        preflight = json.loads((directory / "preflight.json").read_text(encoding="utf-8"))
        self.assertFalse(preflight["features_computed"])
        self.assertFalse(preflight["model_loaded"])
        self.assertFalse(preflight["sources_contain_targets"])

    def test_output_order_index_aligns_reordered_native_rows_but_input_index_is_rejected(self):
        gt = self.gt("C>>CO|a\nC>>CN|b\n")
        predictions = self.evaluator.read_flower(self.text_file("0|0|[('CN', 3, True)]\n0|0|[('CO', 2, True)]\n"))
        input_index = self.jsonl_file([
            {"index_scope": "model_input_order", "input_line_number": 1, "row_id": gt[0]["row_id"]},
            {"index_scope": "model_input_order", "input_line_number": 2, "row_id": gt[1]["row_id"]},
        ])
        with self.assertRaises(ValueError):
            self.evaluator.apply_prediction_index(predictions, input_index)
        output_index = self.jsonl_file([
            {"index_scope": "prediction_output_order", "prediction_line_number": 1, "row_id": gt[1]["row_id"]},
            {"index_scope": "prediction_output_order", "prediction_line_number": 2, "row_id": gt[0]["row_id"]},
        ])
        aligned = self.evaluator.apply_prediction_index(predictions, output_index)
        self.assertEqual(self.evaluator.count_hits(gt, aligned)["top1_hits"], 2)
        wrong_physical_lines = self.jsonl_file([
            {"prediction_line_number": 2, "row_id": gt[1]["row_id"]},
            {"prediction_line_number": 1, "row_id": gt[0]["row_id"]},
        ])
        with self.assertRaises(ValueError):
            self.evaluator.apply_prediction_index(predictions, wrong_physical_lines)

    def test_cli_rejects_per_row_collision_with_prepared_source_file(self):
        gt_path = self.text_file("C>>CO|a\n")
        gt = self.evaluator.read_gt(gt_path)
        predictions = self.jsonl_file([self.identified(gt[0], ["CO"])])
        directory = self.root / "prepared"
        result = self.run_cli("--gt", gt_path, "--flower", predictions, "--synart", predictions,
                              "--prepare-dir", directory, "--per-row", directory / "sources.jsonl")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertFalse((directory / "sources.jsonl").exists())

    def test_cli_refuses_to_overwrite_original_gt_input(self):
        gt_path = self.text_file("C>>CO|a\n")
        original = gt_path.read_bytes()
        gt = self.evaluator.read_gt(gt_path)
        predictions = self.jsonl_file([self.identified(gt[0], ["CO"])])
        result = self.run_cli("--gt", gt_path, "--flower", predictions, "--synart", predictions,
                              "--output", gt_path)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertEqual(gt_path.read_bytes(), original)

    def test_cli_uses_one_shared_valid_gt_denominator_despite_missing_predictions(self):
        gt_path = self.text_file("C>>CO|a\nC>>CN|b\nC>>not_a_smiles|bad\n")
        gt = self.evaluator.read_gt(gt_path, invalid_policy="record")
        flower = self.jsonl_file([self.identified(gt[0], ["CO"])])
        synart = self.jsonl_file([self.identified(gt[1], ["CN"])])
        output = self.root / "comparison.json"
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
        result = subprocess.run(
            [sys.executable, "-B", str(SCRIPT), "--gt", str(gt_path),
             "--flower", str(flower), "--synart", str(synart), "--invalid-gt", "record",
             "--k", "2", "--output", str(output)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            env=environment, timeout=30,
        )
        self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
        report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(json.loads(result.stdout), report)
        for model_name in ("flower", "synart"):
            with self.subTest(model=model_name):
                self.assertEqual(report[model_name]["gt_rows"], 3)
                self.assertEqual(report[model_name]["usable_rows"], 2)
                self.assertEqual(report[model_name]["top1_hits"], 1)
                self.assertEqual(report[model_name]["top1"], 0.5)
                self.assertEqual(report[model_name]["top5"], 0.5)


if __name__ == "__main__":
    unittest.main()
