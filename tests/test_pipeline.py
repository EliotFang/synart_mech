"""Input/physics wiring contracts without Torch, model weights, or xTB jobs."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

from synart_mech import pipeline


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = object()
        self.state = {"be": "external ledger", "esp": "source-only", "steric": "source-only", "orbital": "source-only"}
        self.learning = types.ModuleType("synart_mech.learning")
        self.learning.load_model = mock.Mock(return_value=(self.model, {}))
        self.inference = types.ModuleType("synart_mech.inference")
        self.inference.predict = mock.Mock(return_value={"paths": []})
        self.addCleanup(mock.patch.stopall)
        mock.patch.dict(sys.modules, {"synart_mech.learning": self.learning,
                                     "synart_mech.inference": self.inference, "torch": None}).start()
        self.load_state = mock.patch("synart_mech.data.load_state", return_value=self.state).start()
        self.prepare = mock.patch("synart_mech.preprocessing.prepare_source", return_value=self.root / "source.npz").start()

    def test_existing_npz_prediction_never_prepares_or_reads_target(self):
        source = self.root / "existing.npz"
        result = pipeline.predict_input("checkpoint.pt", source=source, beam_width=3, max_steps=1)
        self.prepare.assert_not_called()
        self.load_state.assert_called_once_with(source)
        self.learning.load_model.assert_called_once_with("checkpoint.pt", "cpu")
        args, kwargs = self.inference.predict.call_args
        self.assertIs(args[0], self.model)
        self.assertEqual(set(args[1]), {"source", "condition"})
        self.assertIs(args[1]["source"], self.state)
        self.assertEqual(args[1]["condition"], {"temperature_kelvin": 0, "temperature_mask": False})
        self.assertEqual(kwargs["beam_width"], 3)
        self.assertFalse(kwargs["enable_stop"])
        self.assertFalse(kwargs["enable_feasibility"])
        self.assertNotIn("input_preparation", result)

    def test_source_smiles_prepares_before_model_loading(self):
        order = []
        self.prepare.side_effect = lambda *args, **kwargs: order.append("prepare") or self.root / "source.npz"
        self.load_state.side_effect = lambda *args, **kwargs: order.append("load_state") or self.state
        self.learning.load_model.side_effect = lambda *args: order.append("load_model") or (self.model, {})
        result = pipeline.predict_input("checkpoint.pt", source_smiles="CCO", preprocess_config="physics.json",
                                        source_cache_dir=self.root, temperature_kelvin=320, device="cuda")
        self.assertEqual(order, ["prepare", "load_state", "load_model"])
        self.prepare.assert_called_once_with("CCO", self.root, config_path="physics.json")
        self.learning.load_model.assert_called_once_with("checkpoint.pt", "cuda")
        record = self.inference.predict.call_args.args[1]
        self.assertEqual(record["condition"], {"temperature_kelvin": 320, "temperature_mask": True})
        self.assertNotIn("target", record)
        self.assertNotIn("target_be", record)
        self.assertFalse(result["input_preparation"]["target_used"])

    def test_labels_gate_stop_and_feasibility(self):
        self.learning.load_model.return_value = (self.model, {"supervision": {
            "stop_labels_seen": {"0": 2, "1": 3}, "feasibility_labels_seen": {"1": 4}}})
        pipeline.predict_input("checkpoint.pt", source="source.npz")
        kwargs = self.inference.predict.call_args.kwargs
        self.assertTrue(kwargs["enable_stop"])
        self.assertFalse(kwargs["enable_feasibility"])

    def test_conflicting_or_invalid_inputs_fail_before_physics_and_model(self):
        cases = ({}, {"source": "s", "source_smiles": "C"},
                 {"source": "s", "temperature_kelvin": 0},
                 {"source": "s", "temperature_kelvin": float("nan")},
                 {"source": "s", "temperature_kelvin": True},
                 {"source": "s", "builtin_physics": True, "feature_command": ["tool"], "physics_settings": {}},
                 {"source": "s", "feature_command": ["tool"]},
                 {"source": "s", "physics_settings": {}},
                 {"source": "s", "feature_command": "tool", "physics_settings": {}},
                 {"source": "s", "feature_command": ["tool"], "physics_settings": []},
                 {"source": "s", "preprocess_config": "unused.json"})
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                pipeline.predict_input("checkpoint.pt", **kwargs)
        self.prepare.assert_not_called()
        self.learning.load_model.assert_not_called()

    def test_builtin_and_external_backend_forwarding(self):
        command, settings = ["python", "worker"], {"version": "test"}
        with mock.patch.object(pipeline, "builtin_physics_spec", return_value=(command, settings)) as builtin:
            pipeline.predict_input("checkpoint.pt", source="s", builtin_physics=True,
                                   preprocess_config="physics.json", cache_dir="cache", feature_refresh="on_expand")
            builtin.assert_called_once_with("cache", "physics.json")
        kwargs = self.inference.predict.call_args.kwargs
        self.assertEqual(kwargs["feature_command"], command)
        self.assertEqual(kwargs["physics_settings"], settings)
        self.assertEqual(kwargs["feature_refresh"], "on_expand")
        pipeline.predict_input("checkpoint.pt", source="s", feature_command=command, physics_settings=settings)
        self.assertEqual(self.inference.predict.call_args.kwargs["physics_settings"], settings)


class BuiltinPhysicsSpecTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.backend = self.root / "backend"
        self.executable = self.root / "bin" / "xtb"
        self.resolved = {"backend_root": str(self.backend), "backend_source_sha256": {"features.py": "hash"},
                         "features": {"failure_policy": "error", "threads": 2, "xtb_executable": "xtb"}}
        self.features = types.SimpleNamespace(FeatureConfig=mock.Mock(side_effect=lambda **kwargs: types.SimpleNamespace(**kwargs)),
            _software_identity=mock.Mock(return_value=(self.executable, {"xtb": {"version": "stub"}})),
            build_state=mock.Mock(side_effect=AssertionError("Quantum calculation must not run")))
        self.addCleanup(mock.patch.stopall)
        self.read = mock.patch("synart_mech.preprocessing.read_preprocess_config", return_value=self.resolved).start()
        mock.patch("synart_mech.legacy_physics_backend.load_backend", return_value=(self.features, None, self.backend)).start()

    def test_argv_and_cache_identity_use_portable_runtime_paths(self):
        command, identity = pipeline.builtin_physics_spec(self.root / "cache", "physics.json")
        self.read.assert_called_once_with("physics.json", workers=1)
        self.assertEqual(command[0], sys.executable)
        self.assertEqual(Path(command[1]), Path(pipeline.__file__).with_name("physics_worker.py").resolve())
        self.assertTrue(Path(command[1]).is_file())
        self.assertEqual(command[command.index("--state") + 1], "{input}")
        self.assertEqual(command[command.index("--output") + 1], "{output}")
        settings = Path(command[command.index("--config") + 1])
        self.assertTrue(settings.is_file())
        self.assertEqual(json.loads(settings.read_text(encoding="utf-8")), identity)
        self.assertEqual(identity["features"]["xtb_executable"], str(self.executable))
        expected_hash = hashlib.sha256(Path(pipeline.__file__).with_name("legacy_physics_backend.py").read_bytes()).hexdigest()
        self.assertEqual(identity["bridge_sha256"], expected_hash)
        self.assertEqual(identity["backend_source_sha256"], self.resolved["backend_source_sha256"])
        self.features.build_state.assert_not_called()
        again, _ = pipeline.builtin_physics_spec(self.root / "cache", "physics.json")
        self.assertEqual(again, command)

    def test_mask_mode_unavailable_xtb_and_changed_config_are_rejected(self):
        self.resolved["features"]["failure_policy"] = "mask"
        with self.assertRaisesRegex(ValueError, "masked"):
            pipeline.builtin_physics_spec(self.root)
        self.resolved["features"]["failure_policy"] = "error"
        self.features._software_identity.return_value = (None, {})
        with self.assertRaisesRegex(ValueError, "available"):
            pipeline.builtin_physics_spec(self.root)
        self.features._software_identity.return_value = (self.executable, {})
        command, _ = pipeline.builtin_physics_spec(self.root)
        Path(command[command.index("--config") + 1]).write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            pipeline.builtin_physics_spec(self.root)


if __name__ == "__main__":
    unittest.main()
