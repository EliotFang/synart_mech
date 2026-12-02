"""Bridge contracts, using actual RDKit/backend parsing but no quantum jobs."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from synart_mech import legacy_physics_backend as bridge
from synart_mech.data import load_state


def water():
    return {"be": [[4, 1, 1], [1, 0, 0], [1, 0, 0]], "atomic_numbers": [8, 1, 1],
            "atom_maps": [20, 3, 8], "atom_stereo": [0, 0, 0],
            "condition": {"temperature_kelvin": 400, "temperature_mask": True}}


class PhysicsBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import rdkit
        except ImportError:
            raise unittest.SkipTest("Optional RDKit is not installed")
        cls.features, cls.chemistry, cls.root = bridge.load_backend()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.output = self.directory / "output.npz"

    def fake_build(self, smiles, cache, config):
        arrays = self.chemistry.smiles_to_be(smiles)
        n = len(arrays["be"])
        arrays["coordinates"] = np.repeat(arrays["atom_maps"][:, None], 3, axis=1).astype(np.float32)
        for name, length, width in (("steric", 64, 5), ("esp", 32, 5), ("orbital", 16, 8)):
            arrays[name] = np.broadcast_to(arrays["atom_maps"][:, None, None], (n, length, width)).astype(np.float32).copy()
            arrays[name + "_mask"] = np.ones((n, length), dtype=bool)
        path = self.directory / "backend-generated.npz"
        np.savez_compressed(path, **arrays)
        path.with_suffix(".json").write_text(json.dumps({"mock_quantum": True, "etemp": config.electronic_temperature_kelvin}), encoding="utf-8")
        return path

    def test_default_snapshot_and_import_alias(self):
        self.assertEqual(self.root.name, "physics_backend")
        self.assertTrue(self.features.__name__.startswith("_synart_cpu_physics_"))
        self.assertEqual(Path(self.features.__file__).resolve().parent, self.root)
        self.assertEqual(bridge.resolve_backend_root(self.root.parent), self.root)
        self.assertFalse(hasattr(self.features, "MultiModalFlowModel"))

    def test_old_namespace_root_is_supported_without_importing_init(self):
        for name in bridge.PHYSICS_FILES:
            path = self.directory / "synart_mech" / name
            path.parent.mkdir(exist_ok=True)
            path.touch()
        self.assertEqual(bridge.resolve_backend_root(self.directory), self.directory / "synart_mech")

    def test_atom_map_alignment_and_physics_arrays_are_preserved(self):
        with mock.patch.object(self.features, "build_state", side_effect=self.fake_build) as calculate:
            bridge.generate_features(water(), self.output, settings={"threads": 2})
        calculate.assert_called_once()
        result = load_state(self.output)
        np.testing.assert_array_equal(result["be"], water()["be"])
        np.testing.assert_array_equal(result["atom_maps"], [20, 3, 8])
        np.testing.assert_array_equal(result["coordinates"][:, 0], [20, 3, 8])
        np.testing.assert_array_equal(result["orbital"][:, 0, 0], [20, 3, 8])
        metadata = json.loads(self.output.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(set(metadata["backend_source_sha256"]), set(bridge.PHYSICS_FILES))
        self.assertFalse(metadata["reaction_temperature_used_for_wavefunction"])
        self.assertEqual(metadata["backend_metadata"]["etemp"], 300.)

    def test_known_stereo_fails_without_quantum_calculation(self):
        state = water()
        state["atom_stereo"][0] = 1
        with mock.patch.object(self.features, "build_state") as calculate:
            with self.assertRaisesRegex(bridge.PhysicsBridgeError, "stereochemistry"):
                bridge.generate_features(state, self.output)
        calculate.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_open_shell_fails_without_quantum_calculation(self):
        state = {"be": [[1]], "atomic_numbers": [1], "atom_maps": [1], "atom_stereo": [0]}
        with mock.patch.object(self.features, "build_state") as calculate:
            with self.assertRaisesRegex(ValueError, "Open-shell"):
                bridge.generate_features(state, self.output)
        calculate.assert_not_called()

    def test_round_trip_be_mismatch_is_not_relabelled(self):
        changed = {key: np.asarray(value) for key, value in water().items() if key != "condition"}
        changed["be"] = changed["be"].copy()
        changed["be"][0, 0] += 2
        with mock.patch.object(self.chemistry, "smiles_to_be", return_value=changed):
            with mock.patch.object(self.features, "build_state") as calculate:
                with self.assertRaisesRegex(bridge.PhysicsBridgeError, "changed be"):
                    bridge.generate_features(water(), self.output)
        calculate.assert_not_called()

    def test_generated_feature_mismatch_is_not_written(self):
        def bad_output(*args):
            path = self.fake_build(*args)
            with np.load(path, allow_pickle=False) as source:
                arrays = {key: source[key].copy() for key in source.files}
            arrays["be"][0, 0] += 2
            np.savez_compressed(path, **arrays)
            return path
        with mock.patch.object(self.features, "build_state", side_effect=bad_output):
            with self.assertRaisesRegex(bridge.PhysicsBridgeError, "changed be"):
                bridge.generate_features(water(), self.output)
        self.assertFalse(self.output.exists())

    def test_cli_paths_and_settings_are_portable(self):
        input_path = self.directory / "state.json"
        config_path = self.directory / "physics.json"
        input_path.write_text(json.dumps(water()), encoding="utf-8")
        config_path.write_text(json.dumps({"features": {"threads": 2}}), encoding="utf-8")
        with mock.patch.object(self.features, "build_state", side_effect=self.fake_build):
            status = bridge.main(["--state", str(input_path), "--output", str(self.output),
                                  "--config", str(config_path), "--backend-root", str(self.root)])
        self.assertEqual(status, 0)
        self.assertTrue(self.output.is_file())

    def test_unknown_feature_configuration_fails(self):
        with self.assertRaisesRegex(bridge.PhysicsBridgeError, "Unknown physics settings"):
            bridge.generate_features(water(), self.output, settings={"invented_setting": 1})


if __name__ == "__main__":
    unittest.main()
