"""CPU preprocessing contracts. All quantum work is stubbed; no xTB is run."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import tempfile
import textwrap
import unittest
from unittest import mock

import numpy as np

from synart_mech import preprocessing as prep
from synart_mech.data import ReactionDataset


WATER = "[O:10]([H:20])[H:30]"
REACTION = WATER + ">>" + WATER


class RecordParsingTests(unittest.TestCase):
    def test_preserves_supervision_conditions_temperature(self):
        original = {"reaction_smiles": REACTION, "sequence_id": "mechanism-1",
                    "temperature_kelvin": 350, "is_stop_label": True,
                    "feasibility_label": 1, "label_provenance": {"kind": "experimental_success"},
                    "conditions": [1.2, 0], "condition_mask": [True, False],
                    "metadata": {"paper": "example"}}
        result = prep.normalize_record(original)
        for key in original:
            self.assertEqual(result[key], original[key])

    def test_legacy_text_and_bare_reaction(self):
        self.assertEqual(prep.parse_record_line(REACTION + "|7", 3)["sequence_id"], "7")
        result = prep.parse_record_line(REACTION, 4)
        self.assertEqual(result["sequence_id"], "line-000000004")
        self.assertTrue(result["metadata"]["sequence_id_generated"])
        self.assertIsNone(result["temperature_kelvin"])

    def test_bad_temperature_labels_and_unknown_conditions(self):
        base = {"reaction_smiles": REACTION, "sequence_id": 1}
        for extra in ({"temperature_kelvin": 0}, {"temperature_kelvin": True},
                      {"is_stop_label": 1}, {"conditions": [1]},
                      {"feasibility_label": 0, "label_provenance": {"kind": "experimental_success"}}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                prep.normalize_record(base | extra)


class PreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import rdkit
        except ImportError:
            raise unittest.SkipTest("Optional RDKit is unavailable; no packages are installed by this test")
        cls.features, cls.chemistry, cls.backend = prep.load_backend()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input = self.root / "records.txt"
        self.output = self.root / "prepared"
        self.calls = []
        self.addCleanup(mock.patch.stopall)
        mock.patch.object(self.features, "_software_identity", return_value=(None, {"mock": "no-quantum"})).start()
        mock.patch.object(self.features, "build_state", side_effect=self.fake_build).start()

    def fake_build(self, smiles, cache, config):
        self.calls.append(smiles)
        arrays = self.chemistry.smiles_to_be(smiles)
        n = len(arrays["be"])
        arrays["coordinates"] = np.zeros((n, 3), dtype=np.float32)
        arrays["frames"] = np.zeros((n, 3, 3), dtype=np.float32)
        arrays["frame_quality"] = np.zeros(n, dtype=np.int8)
        arrays["geometry_mask"] = np.ones(n, dtype=bool)
        for name, width, length in (("steric", 5, config.steric_directions), ("esp", 5, config.surface_points),
                                    ("orbital", 8, config.occupied + config.virtual)):
            arrays[name] = np.zeros((n, length, width), dtype=np.float32)
            arrays[name + "_mask"] = np.zeros((n, length), dtype=bool)
        # Real tiny fixture geometry/frames exercise the backend's layout;
        # ESP values and MO coefficients below are explicitly test substitutes.
        # No executable, SCF or xTB function is called.
        mol = self.chemistry.parse_mapped_smiles(smiles)
        fragment_indices = []
        fragments = self.features.Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True,
                                                   fragsMolAtomMapping=fragment_indices)
        diagnostics = []
        for component, (fragment, indices) in enumerate(zip(fragments, fragment_indices)):
            indices = np.asarray(indices)
            xyz, _ = self.features._embed_fragment(fragment, config.seed)
            radii = np.asarray([self.features.Chem.GetPeriodicTable().GetRvdw(a.GetAtomicNum()) for a in fragment.GetAtoms()])
            geometric = self.features.compute_steric_features(xyz, radii, n_directions=config.steric_directions,
                                                               surface_points=config.surface_points)
            arrays["coordinates"][indices] = xyz
            arrays["frames"][indices] = geometric["frames"]
            arrays["frame_quality"][indices] = geometric["frame_quality"]
            arrays["steric"][indices, :, :3] = geometric["ray_directions_local"]
            arrays["steric"][indices, :, 3] = geometric["ray_entry_distance"] / 6.0
            arrays["steric"][indices, :, 4] = geometric["ray_hit"]
            arrays["steric_mask"][indices] = True
            for atom, index in enumerate(indices):
                selected = np.flatnonzero(geometric["surface_atom_index"] == atom)
                length = len(selected)
                arrays["esp"][index, :length, :3] = (geometric["surface_xyz"][selected] - xyz[atom]) @ geometric["frames"][atom] / 3.0
                arrays["esp"][index, :length, 3] = 0.125  # Fake quantum value, never a production result.
                arrays["esp"][index, :length, 4] = geometric["surface_area_weights"][selected] / 10.0
                arrays["esp_mask"][index, :length] = True
            arrays["orbital"][indices, :, 0] = 0.5  # Fake MO coefficient.
            arrays["orbital_mask"][indices] = True
            diagnostics.append({"component_id": component, "status": "complete", "atom_maps": arrays["atom_maps"][indices].tolist(),
                                "xtb": {"status": "complete", "charge": sum(a.GetFormalCharge() for a in fragment.GetAtoms()),
                                        "unpaired_electrons": 0, "test_fixture_not_quantum_evidence": True}})
        arrays["modality_mask"] = np.column_stack([arrays[name + "_mask"].any(axis=1) for name in ("steric", "esp", "orbital")])
        arrays["orbital_direction_mask"] = arrays["orbital_mask"] & (arrays["frame_quality"][:, None] == 2)
        path = Path(cache) / (hashlib.sha256(smiles.encode()).hexdigest() + ".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            np.savez_compressed(path, **arrays)
            path.with_suffix(".json").write_text(json.dumps({"status": "complete", "has_masked_failures": False,
                "test_fixture_not_quantum_evidence": True, "atom_maps": arrays["atom_maps"].tolist(),
                "failures": [], "fragments": diagnostics, "npz_sha256": prep._sha256(path)}), encoding="utf-8")
        return path

    def write_input(self, lines):
        self.input.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def test_manifest_works_with_existing_adapter_and_preserves_labels(self):
        row = {"reaction_smiles": REACTION, "sequence_id": "a", "temperature_kelvin": 350,
               "feasibility_label": 1, "label_provenance": "experimental_success", "is_stop_label": True,
               "conditions": [2.5], "condition_mask": [True]}
        self.write_input([json.dumps(row)])
        report = prep.prepare_reactions(self.input, self.output)
        self.assertTrue(report["complete"])
        record = ReactionDataset(report["manifest"])[0]
        self.assertTrue(record["feasibility_mask"])
        self.assertTrue(record["is_stop_label"])
        self.assertEqual(record["condition"]["temperature_kelvin"], 350)
        np.testing.assert_array_equal(record["atom_maps"], [10, 20, 30])
        # The source-only adapter still does not expose target physical features.
        self.assertNotIn("target", record)
        self.assertIn("target_be", record)

    def test_resume_larger_limit_duplicates_and_runtime_change(self):
        self.write_input([REACTION + "|same", REACTION + "|same", REACTION + "|last"])
        first = prep.prepare_reactions(self.input, self.output, limit=1)
        self.assertTrue(first["partial"])
        self.assertEqual(first["successful_records"], 1)
        calls = len(self.calls)
        final = prep.prepare_reactions(self.input, self.output, limit=10)
        self.assertTrue(final["complete"])
        self.assertEqual(final["successful_records"], 3)
        self.assertEqual(final["resumed_this_run"], 1)
        self.assertEqual(len(self.calls) - calls, 4)
        again = prep.prepare_reactions(self.input, self.output)
        self.assertEqual(again["attempted_this_run"], 0)
        self.assertEqual(len(ReactionDataset(again["manifest"])), 3)

    def test_bad_row_does_not_block_later_rows_and_failed_retry(self):
        self.write_input(["CC>>CO|unmapped", REACTION + "|valid", "{broken json"])
        result = prep.prepare_reactions(self.input, self.output)
        self.assertFalse(result["complete"])
        self.assertEqual(result["failed_records"], 2)
        self.assertEqual(result["successful_records"], 1)
        self.assertEqual(len(self.calls), 2)
        resumed = prep.prepare_reactions(self.input, self.output)
        self.assertEqual(resumed["resumed_this_run"], 3)
        retried = prep.prepare_reactions(self.input, self.output, retry_failed=True)
        self.assertEqual(retried["attempted_this_run"], 2)

    def test_input_change_and_unowned_output_are_rejected(self):
        self.write_input([REACTION + "|a"])
        prep.prepare_reactions(self.input, self.output)
        self.write_input([REACTION + "|b"])
        with self.assertRaisesRegex(ValueError, "changed"):
            prep.prepare_reactions(self.input, self.output)
        other = self.root / "unowned"
        other.mkdir()
        (other / "keep.txt").write_text("keep", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            prep.prepare_reactions(self.input, other)
        self.assertEqual((other / "keep.txt").read_text(), "keep")

    def test_reaction_mapping_must_include_hydrogen_identities(self):
        for reaction in ("[OH2:1]>>[OH2:1]", WATER + ">>[O:10]([H:20])[H:31]"):
            with self.subTest(reaction=reaction), self.assertRaises(ValueError):
                self.chemistry.validate_reaction(reaction)

    def test_source_mapping_preserves_existing_ids_and_does_not_read_product(self):
        result = prep.prepare_source("[CH3:27]O", self.output)
        state = prep.load_state(result)
        self.assertIn(27, state["atom_maps"])
        self.assertEqual(len(state["atom_maps"]), 6)
        self.assertEqual(len(self.calls), 1)
        request = json.loads(next((self.output / "source_inputs").glob("*.json")).read_text())
        self.assertFalse(request["product_was_read"])
        with self.assertRaises(ValueError):
            prep.prepare_source("C>>CO", self.output)
        with self.assertRaises(ValueError):
            prep.mapped_source_smiles("[CH3:1][OH:1]")

    def test_masked_quantum_failure_or_bad_fragment_is_rejected(self):
        config = self.features.FeatureConfig()
        path = self.fake_build(WATER, self.output, config)
        marker = path.with_suffix(".json")
        original = json.loads(marker.read_text())
        for changes in ({"has_masked_failures": True}, {"failures": ["SCF"]},
                        {"fragments": [{"status": "failed"}]}, {"npz_sha256": "wrong"}):
            with self.subTest(changes=changes):
                marker.write_text(json.dumps(original | changes), encoding="utf-8")
                with self.assertRaises(ValueError):
                    prep._verified_state(path, None, self.output)

    def test_no_visible_esp_on_one_atom_is_legitimate(self):
        path = self.fake_build(WATER, self.output, self.features.FeatureConfig())
        with np.load(path) as archive:
            arrays = {key: archive[key] for key in archive.files}
        arrays["esp_mask"][0] = False
        np.savez_compressed(path, **arrays)
        metadata = json.loads(path.with_suffix(".json").read_text())
        metadata["npz_sha256"] = prep._sha256(path)
        path.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
        self.assertEqual(prep._verified_state(path, None, self.output), path)

    def test_prepared_reaction_passes_strict_quality_without_target_feature_use(self):
        from synart_mech.quality import audit_prepared
        reaction = ("[O+:1]([H:2])([H:3])[H:4].[N:5]([H:6])([H:7])[H:8]>>"
                    "[O:1]([H:2])[H:3].[N+:5]([H:4])([H:6])([H:7])[H:8]")
        row = {"reaction_smiles": reaction, "sequence_id": "proton-transfer", "temperature_kelvin": 300,
               "conditions": [1.5, 0], "condition_mask": [True, False], "is_stop_label": False,
               "feasibility_label": 1, "label_provenance": "experimental_success"}
        self.write_input([json.dumps(row)])
        prepared = prep.prepare_reactions(self.input, self.output)
        self.assertTrue(prepared["complete"])
        audit = audit_prepared(prepared["manifest"], require_metadata=True, check_rdkit=True)
        self.assertEqual(audit["records_valid"], 1, audit["issues"])
        self.assertEqual(audit["records_invalid"], 0, audit["issues"])
        self.assertEqual(audit["records_with_warnings"], 0, audit["issues"])
        self.assertEqual(audit["physics_status_counts"], {"metadata_checked": 1})
        resumed = prep.prepare_reactions(self.input, self.output)
        self.assertEqual(resumed["attempted_this_run"], 0)
        dataset = ReactionDataset(prepared["manifest"])
        item = dataset[0]
        self.assertTrue(item["feasibility_mask"])
        self.assertFalse(item["is_stop_label"])
        np.testing.assert_array_equal(item["condition_mask"], [True, False])
        # Target physics is irrelevant to training/QC. A target NPZ with only
        # labels remains readable, while source physics integrity stays strict.
        entry = dataset._entry(0)
        target = self.output / entry["target"]
        with np.load(target) as archive:
            labels = {name: archive[name] for name in ("be", "atomic_numbers", "atom_maps", "atom_stereo")}
        np.savez_compressed(target, **labels)
        audit_after = audit_prepared(prepared["manifest"], require_metadata=True, check_rdkit=True)
        self.assertEqual(audit_after["records_invalid"], 0, audit_after["issues"])
        np.testing.assert_array_equal(ReactionDataset(prepared["manifest"])[0]["target_be"], item["target_be"])

    def test_source_only_npz_passes_quality_with_minimal_target_labels(self):
        from synart_mech.quality import audit_prepared
        source = prep.prepare_source("O", self.output)
        state = prep.load_state(source)
        labels = self.output / "target_labels.npz"
        np.savez_compressed(labels, **{key: state[key] for key in ("be", "atomic_numbers", "atom_maps", "atom_stereo")})
        manifest = self.output / "source_fixture.jsonl"
        manifest.write_text(json.dumps({"source": source.relative_to(self.output).as_posix(),
                                       "target": labels.name, "sequence_id": "fixture"}) + "\n", encoding="utf-8")
        audit = audit_prepared(manifest, require_metadata=True, check_rdkit=True)
        self.assertEqual(audit["records_invalid"], 0, audit["issues"])
        self.assertEqual(len(self.calls), 1)  # A target was never quantum-prepared.

    def test_config_paths_resources_and_strict_failure_policy(self):
        config = self.root / "config.json"
        config.write_text(json.dumps({"features": {"xtb_executable": "bin/xtb", "threads": 2},
                                      "resources": {"preprocess_workers": 2, "cpu_budget": 4}}), encoding="utf-8")
        with mock.patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "4"}):
            parsed = prep.read_preprocess_config(config)
            self.assertEqual(parsed["features"]["xtb_executable"], str(self.root / "bin" / "xtb"))
            with self.assertRaises(ValueError):
                prep.read_preprocess_config(config, workers=3)
        config.write_text(json.dumps({"features": {"failure_policy": "mask"}}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "masked"):
            prep.read_preprocess_config(config)

    def test_two_spawned_workers_without_quantum_calculation(self):
        """Exercise real Windows/Linux spawn, using a temporary fake backend."""
        backend = self.root / "fake_backend"
        backend.mkdir()
        (backend / "chemistry.py").write_text(Path(self.chemistry.__file__).read_text(encoding="utf-8"), encoding="utf-8")
        for name in ("molden.py", "sterics.py"):
            (backend / name).write_text("# Test placeholder; not a quantum backend.\n", encoding="utf-8")
        source = "from dataclasses import dataclass\nimport numpy as np\nfrom pathlib import Path\nimport hashlib\nimport json\nfrom .chemistry import smiles_to_be\n"
        source += inspect.getsource(self.features.FeatureConfig)
        source += textwrap.dedent('''
            def _software_identity(config):
                return None, {"test_backend": True}

            def build_state(smiles, cache, config):
                arrays = smiles_to_be(smiles)
                n = len(arrays["be"])
                arrays["coordinates"] = np.zeros((n, 3), np.float32)
                for name, width in (("steric", 5), ("esp", 5), ("orbital", 8)):
                    arrays[name] = np.zeros((n, 2, width), np.float32)
                    arrays[name + "_mask"] = np.ones((n, 2), bool)
                path = Path(cache) / (hashlib.sha256(smiles.encode()).hexdigest() + ".npz")
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, **arrays)
                metadata = {"status": "complete", "failures": [], "has_masked_failures": False,
                            "fragments": [{"status": "complete"}],
                            "npz_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                path.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
                return path
        ''')
        (backend / "features.py").write_text(source, encoding="utf-8")
        config = self.root / "parallel.json"
        config.write_text(json.dumps({"resources": {"preprocess_workers": 2, "cpu_budget": 2}}), encoding="utf-8")
        # Distinct map inventories avoid fake-backend cache races; the real
        # backend already supplies an OS-held per-state cache lock.
        second = REACTION.replace(":10", ":40").replace(":20", ":50").replace(":30", ":60")
        self.write_input([REACTION + "|a", second + "|b"])
        with mock.patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "2"}):
            report = prep.prepare_reactions(self.input, self.output, config, backend_root=backend)
        self.assertTrue(report["complete"])
        self.assertEqual(report["successful_records"], 2)

    def test_empty_input_is_not_successful_dataset(self):
        self.write_input(["# comment", ""])
        with self.assertRaisesRegex(ValueError, "No reaction"):
            prep.prepare_reactions(self.input, self.output)


if __name__ == "__main__":
    unittest.main()
