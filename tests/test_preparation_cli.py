"""New CLI command wiring with no training, Torch import, or quantum jobs."""
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

from synart_mech import cli


class PreparationCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.addCleanup(mock.patch.stopall)
        self.emit = mock.patch.object(cli, "emit").start()
        mock.patch.dict(sys.modules, {"torch": None}).start()
        mock.patch("sys.stderr", new_callable=io.StringIO).start()

    def test_prepare_options_and_failure_exit_code(self):
        args = ["prepare", "--input", "reactions.txt", "--output-dir", "prepared", "--config", "physics.json",
                "--workers", "2", "--threads", "3", "--limit", "10", "--retry-failed", "--xtb", "xtb-custom"]
        with mock.patch("synart_mech.preprocessing.prepare_reactions", return_value={"failed_records": 1}) as prepare:
            with self.assertRaises(SystemExit) as error:
                cli.main(args)
            self.assertEqual(error.exception.code, 2)
            prepare.assert_called_once_with("reactions.txt", "prepared", "physics.json", workers=2, threads=3,
                                            limit=10, retry_failed=True, xtb_executable="xtb-custom")
        with mock.patch("synart_mech.preprocessing.prepare_reactions", return_value={"failed_records": 0}):
            self.assertIsNone(cli.main(args))

    def test_prepare_source_has_no_target(self):
        with mock.patch("synart_mech.preprocessing.prepare_source", return_value=Path("source.npz")) as prepare:
            cli.main(["prepare-source", "--smiles", "CCO", "--output-dir", "cache", "--threads", "2"])
            prepare.assert_called_once_with("CCO", "cache", None, threads=2, xtb_executable=None)
        self.emit.assert_called_once_with({"source_npz": "source.npz", "target_used": False})

    def test_quality_forwards_strictness_and_failure_exit_code(self):
        quality = types.ModuleType("synart_mech.quality")
        quality.audit_prepared = mock.Mock(return_value={"records_invalid": 1})
        with mock.patch.dict(sys.modules, {"synart_mech.quality": quality}):
            with self.assertRaises(SystemExit) as error:
                cli.main(["quality", "--manifest", "training.jsonl", "--limit", "5", "--max-atoms", "128",
                          "--max-event-edits", "16", "--allow-missing-modalities", "--require-metadata",
                          "--check-rdkit", "--clean-manifest", "clean.jsonl", "--output", "qc.json", "--max-issues", "20"])
            self.assertEqual(error.exception.code, 2)
        quality.audit_prepared.assert_called_once_with("training.jsonl", 5, max_atoms=128, max_event_edits=16,
            require_complete_modalities=False, require_metadata=True, check_rdkit=True,
            clean_manifest="clean.jsonl", report_path="qc.json", max_issues=20)

    def test_predict_new_options_forwarding(self):
        with mock.patch("synart_mech.pipeline.predict_input", return_value={"paths": []}) as predict:
            cli.main(["predict", "--checkpoint", "best.pt", "--source-smiles", "CCO", "--preprocess-config", "physics.json",
                      "--source-cache-dir", "source-cache", "--builtin-physics", "--temperature-k", "330",
                      "--beam-width", "4", "--steps", "3", "--max-expansions", "75", "--proposals-per-state", "12",
                      "--feature-refresh", "on_expand", "--feature-timeout", "90", "--cache-dir", "physics-cache",
                      "--ranking-weight", "0.5", "--length-penalty", "0.2", "--no-smiles", "--output", "result.json"])
        args, kwargs = predict.call_args
        self.assertEqual(args, ("best.pt",))
        expected = {"source": None, "source_smiles": "CCO", "preprocess_config": "physics.json",
                    "source_cache_dir": "source-cache", "builtin_physics": True, "temperature_kelvin": 330,
                    "beam_width": 4, "max_steps": 3, "max_expansions": 75, "proposals_per_state": 12,
                    "feature_refresh": "on_expand", "feature_timeout": 90, "cache_dir": "physics-cache",
                    "ranking_weight": 0.5, "length_penalty": 0.2, "include_smiles": False, "check_valence": True}
        for key, value in expected.items():
            self.assertEqual(kwargs[key], value, key)
        self.assertNotIn("target", kwargs)
        self.emit.assert_called_once_with({"paths": []}, "result.json")

    def test_predict_requires_exactly_one_source(self):
        base = ["predict", "--checkpoint", "best.pt", "--output", "result.json"]
        with mock.patch("synart_mech.pipeline.predict_input") as predict:
            for extra in ([], ["--source", "source.npz", "--source-smiles", "C"]):
                with self.subTest(extra=extra), self.assertRaises(SystemExit) as error:
                    cli.main(base + extra)
                self.assertEqual(error.exception.code, 2)
            predict.assert_not_called()

    def test_existing_source_and_external_json_backend_still_forward(self):
        command_file, settings_file = self.root / "argv.json", self.root / "settings.json"
        command, settings = ["python", "backend.py", "{input}", "{output}"], {"version": "test"}
        command_file.write_text(json.dumps(command), encoding="utf-8")
        settings_file.write_text(json.dumps(settings), encoding="utf-8")
        with mock.patch("synart_mech.pipeline.predict_input", return_value={}) as predict:
            cli.main(["predict", "--checkpoint", "best.pt", "--source", "existing.npz",
                      "--feature-command-json", str(command_file), "--physics-settings-json", str(settings_file),
                      "--bookkeeping-only", "--output", "result.json"])
        kwargs = predict.call_args.kwargs
        self.assertEqual(kwargs["source"], "existing.npz")
        self.assertEqual(kwargs["feature_command"], command)
        self.assertEqual(kwargs["physics_settings"], settings)
        self.assertFalse(kwargs["check_valence"])
        self.assertIsNone(kwargs["temperature_kelvin"])


if __name__ == "__main__":
    unittest.main()
