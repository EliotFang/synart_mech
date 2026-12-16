"""Offline adapter regression tests: fake core, no Torch/RDKit/model required."""
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "repair_step_predictions.py"
spec = importlib.util.spec_from_file_location("offline_adapter_test", SCRIPT)
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


def result(status="valid", selected=None):
    return dict(status=status, selected_smiles=selected, alternatives=[], diagnostics={}, protonation_suggestions=[])


def row(line=1):
    return dict(row_id=f"{line}:id", gt_line_number=line, sequence_id=f"case-{line}", source="source",
                candidates=[dict(smiles="candidate", weighted_score=2.5, terminal=False)], status="ok")


class OfflineAdapterTests(unittest.TestCase):
    def setUp(self):
        base = Path(os.environ.get("SYNART_TEST_TMP", SCRIPT.parents[1] / ".work" / "tests"))
        base.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(prefix="offline_adapter_", dir=base)
        self.root = Path(self.tmp.name)
        self.input, self.output, self.report = [self.root / x for x in ("in.jsonl", "out.jsonl", "report.json")]

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, rows):
        self.input.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def run_fake(self, rows, fake=None, **kwargs):
        self.write(rows)
        with patch.object(adapter, "repair_candidate", side_effect=fake or (lambda s, **k: result("valid", s))) as core:
            report = adapter.run_file(self.input, self.output, self.report, **kwargs)
        output = [json.loads(x) for x in self.output.read_text(encoding="utf-8").splitlines()]
        return report, output, core

    def notes(self, entries):
        path = self.root / "notes.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["gt_line_number", "sequence_id", "model", "manual_label", "note"])
            writer.writeheader(); writer.writerows(entries)
        return path

    def test_only_unique_adopted_no_promotion_or_rescoring(self):
        statuses = ["valid", "repaired_unique", "ambiguous", "budget_exceeded", "unsupported", "no_solution", "input_error"]
        entry = row()
        entry["candidates"] = [dict(smiles=s, weighted_score=i, rank=10-i) for i, s in enumerate(statuses)]
        def fake(s, **kw):
            r = result(s, "changed")
            r["alternatives"] = [{"smiles": "never-append"}]
            r["protonation_suggestions"] = [{"smiles": "never-adopt"}]
            return r
        report, out, _ = self.run_fake([entry], fake)
        self.assertEqual(len(out[0]["candidates"]), 7)
        for i, (before, after) in enumerate(zip(entry["candidates"], out[0]["candidates"]), 1):
            self.assertEqual(after["smiles"], "changed" if before["smiles"] == "repaired_unique" else before["smiles"])
            self.assertEqual(after["original_rank"], i)
            self.assertEqual(after["rank"], before["rank"])
            self.assertEqual(after["weighted_score"], before["weighted_score"])
            self.assertEqual(after["scores_apply_to"], "original_smiles")
        self.assertEqual(report["stats"]["adopted_candidates"], 1)

    def test_only_source_and_candidate_reach_core(self):
        entry = dict(row(), target="never-use", target_npz="never-open", manual_label="correct")
        report, out, core = self.run_fake([entry])
        self.assertEqual(core.call_args.args, ("candidate",))
        self.assertEqual(set(core.call_args.kwargs), {"source_smiles", "max_variants", "max_assignments", "max_search_nodes", "max_alternatives", "suggest_protonation", "bond_templates"})
        self.assertEqual(core.call_args.kwargs["source_smiles"], "source")
        self.assertFalse(out[0]["offline_repair"]["target_used"])
        self.assertNotIn("accuracy", report)

    def test_empty_records_and_missing_source_preserved(self):
        empty = dict(row(), candidates=[], status="input_error", error="geometry failed")
        missing = row(2); del missing["source"]
        report, out, core = self.run_fake([empty, missing])
        core.assert_not_called()
        self.assertEqual(out[0]["candidates"], [])
        self.assertEqual(out[0]["error"], "geometry failed")
        self.assertEqual(out[1]["candidates"][0]["smiles"], "candidate")
        self.assertEqual(out[1]["candidates"][0]["repair"]["diagnostics"]["reason"], "missing_source_smiles")
        self.assertEqual(report["stats"]["rows_without_candidates"], 1)

    def test_annotation_read_after_all_repairs_and_is_report_only(self):
        notes = self.notes([dict(gt_line_number=1, sequence_id="case-1", model="Synart", manual_label="correct", note="#2可修复"), dict(gt_line_number=2, sequence_id="case-2", model="Synart", manual_label="wrong", note="H"), dict(gt_line_number=1, model="FlowER", manual_label="correct", note="ignore")])
        calls = []
        reader = adapter._read_annotations
        def fake(s, **kw):
            calls.append("repair"); return result("valid", s)
        def read_after(*args, **kwargs):
            self.assertEqual(calls, ["repair", "repair"])
            calls.append("annotations"); return reader(*args, **kwargs)
        with patch.object(adapter, "_read_annotations", side_effect=read_after):
            report, out, _ = self.run_fake([row(), row(2)], fake, annotations_path=notes)
        self.assertEqual(report["annotations"]["labels"], {"correct": 1, "wrong": 1})
        self.assertFalse(report["annotations"]["used_for_repair"])
        self.assertEqual(report["annotations"]["ignored_other_models"], 1)
        self.assertNotIn("manual_label", out[0])
        other = self.root / "other.jsonl"
        with patch.object(adapter, "repair_candidate", side_effect=lambda s, **k: result("valid", s)):
            adapter.run_file(self.input, other, self.root / "other-report.json")
        self.assertEqual(self.output.read_bytes(), other.read_bytes())

    def test_annotation_identity_mismatch_rejected(self):
        notes = self.notes([dict(gt_line_number=1, sequence_id="wrong-case", model="Synart", manual_label="correct", note="x")])
        with self.assertRaisesRegex(ValueError, "sequence_id mismatch"):
            self.run_fake([row()], annotations_path=notes)
        self.assertFalse(self.output.exists())

    def test_existing_files_and_aliases_not_overwritten(self):
        self.write([row()])
        for path in (self.output, self.report):
            path.write_text("sentinel")
            with self.assertRaises(FileExistsError):
                adapter.run_file(self.input, self.output, self.report)
            self.assertEqual(path.read_text(), "sentinel"); path.unlink()
        with self.assertRaises(ValueError):
            adapter.run_file(self.input, self.input, self.report)
        with self.assertRaises(ValueError):
            adapter.run_file(self.input, self.output, self.output)

    def test_duplicate_or_missing_identity_and_bad_shape_rejected(self):
        for rows in ([row(), row()], [{"candidates": []}], [dict(row(), candidates=["bad"])], [dict(row(), offline_repair={})]):
            self.write(rows)
            with patch.object(adapter, "repair_candidate") as core:
                with self.assertRaises(ValueError):
                    adapter.run_file(self.input, self.output, self.report)
                core.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_settings_forwarded_and_budgets_validated(self):
        _, _, core = self.run_fake([row()], max_variants=2, max_assignments=3, max_search_nodes=4, max_alternatives=5, suggest_protonation=False, bond_templates=False)
        self.assertEqual(core.call_args.kwargs["max_search_nodes"], 4)
        self.assertFalse(core.call_args.kwargs["bond_templates"])
        self.assertFalse(core.call_args.kwargs["suggest_protonation"])
        self.output.unlink(); self.report.unlink()
        for name in ("max_variants", "max_assignments", "max_search_nodes", "max_alternatives"):
            with self.assertRaisesRegex(ValueError, "positive integer"):
                adapter.run_file(self.input, self.output, self.report, **{name: 0})

    def test_core_errors_and_invalid_unique_contract_are_not_silenced(self):
        with self.assertRaisesRegex(RuntimeError, "nonempty selected_smiles"):
            self.run_fake([row()], lambda *a, **k: result("repaired_unique"))
        def fail(*a, **k): raise RuntimeError("core failed")
        with self.assertRaisesRegex(RuntimeError, "core failed"):
            self.run_fake([row()], fail)
        self.assertFalse(self.output.exists())

    def test_nonfinite_results_rejected_before_write(self):
        def bad(*a, **k):
            r = result(); r["diagnostics"] = {"x": float("nan")}; return r
        with self.assertRaises(ValueError): self.run_fake([row()], bad)
        self.assertFalse(self.output.exists())

    def test_hashes_match_files(self):
        report, _, _ = self.run_fake([row()])
        self.assertEqual(report["input_sha256"], hashlib.sha256(self.input.read_bytes()).hexdigest())
        self.assertEqual(report["output_sha256"], hashlib.sha256(self.output.read_bytes()).hexdigest())

    def test_help_and_cli_options_without_core(self):
        process = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertIn("--annotations", process.stdout)
        with patch.object(adapter, "run_file", return_value={"version":"x", "stats":{}, "elapsed_seconds":0}) as run:
            with patch("builtins.print"):
                adapter.main(["--input", "a", "--output", "b", "--report", "c", "--annotations", "d", "--no-bond-templates"])
        self.assertEqual(run.call_args.kwargs["annotations_path"], Path("d"))
        self.assertFalse(run.call_args.kwargs["bond_templates"])


if __name__ == "__main__": unittest.main()
