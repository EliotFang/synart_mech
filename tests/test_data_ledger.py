"""Behavioral contract tests for the independent NumPy data and state layer."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from synart_mech.data import ReactionDataset, audit_dataset, load_record, load_state, load_target_labels
from synart_mech.ledger import Edit, Event, apply_event, extract_edits, state_key, be_to_rdkit


def state(be=None):
    if be is None:
        be = np.array([[8, 0, 0], [0, 0, 1], [0, 1, 6]], dtype=np.float32)
    n = len(be)
    data = {"be": np.asarray(be, dtype=np.float32), "atomic_numbers": np.array([17, 6, 35]),
            "atom_maps": np.array([10, 20, 30]), "atom_stereo": np.zeros(n, dtype=np.int64),
            "component_id": np.array([0, 1, 1]), "coordinates": np.zeros((n, 3), dtype=np.float32),
            "frames": np.tile(np.eye(3, dtype=np.float32), (n, 1, 1)),
            "frame_quality": np.ones(n, dtype=np.int64), "geometry_mask": np.ones(n, dtype=bool)}
    for name, length, width in (("esp", 32, 5), ("steric", 64, 5), ("orbital", 16, 8)):
        data[name] = np.zeros((n, length, width), dtype=np.float32)
        data[name + "_mask"] = np.ones((n, length), dtype=bool)
    return data


def sn2_event():
    return Event((Edit(0, 1, 1), Edit(1, 2, -1), Edit(0, 0, -2), Edit(2, 2, 2)))


def permute(data, order):
    result = {key: value[order].copy() for key, value in data.items()}
    result["be"] = data["be"][np.ix_(order, order)].copy()
    return result


class LedgerTests(unittest.TestCase):
    def test_concerted_sn2_commits_complete_event(self):
        original = state()["be"]
        frozen = original.copy()
        result = apply_event(original, sn2_event())
        np.testing.assert_array_equal(original, frozen)
        self.assertEqual(original.sum(), result.sum())
        self.assertEqual(result[0, 1], 1)
        self.assertEqual(result[1, 2], 0)
        self.assertEqual(result[0, 0], 6)
        self.assertEqual(result[2, 2], 8)
        with self.assertRaisesRegex(ValueError, "conserve"):
            apply_event(original, Event((Edit(0, 1, 1),)))

    def test_extraction_reconstructs_and_splits_large_delta(self):
        source = np.diag([8., 0.])
        target = np.diag([0., 8.])
        event = extract_edits(source, target)
        self.assertEqual(len(event.edits), 8)
        np.testing.assert_array_equal(apply_event(source, event), target)
        with self.assertRaisesRegex(ValueError, "electron"):
            extract_edits(source, np.diag([8., 2.]))

    def test_empty_and_cancelled_event_are_not_stop(self):
        self.assertEqual(Event().status, "unchanged")
        self.assertEqual(Event((Edit(0, 1, 1), Edit(0, 1, -1))).status, "unchanged")
        self.assertFalse(hasattr(Event(), "is_stop"))

    def test_key_permutation_and_stereo(self):
        source = state()
        reordered = permute(source, [2, 0, 1])
        def key(value):
            return state_key(value["be"], value["atomic_numbers"], value["atom_maps"], value["atom_stereo"])
        self.assertEqual(key(source), key(reordered))
        reordered["atom_stereo"][0] = 2
        self.assertNotEqual(key(source), key(reordered))

    def test_invalid_transactions(self):
        with self.assertRaises(ValueError):
            Edit(1, 0, 1)
        with self.assertRaises(ValueError):
            Edit(0, 1, 0)
        with self.assertRaises(ValueError):
            Edit(0, 1, True)
        with self.assertRaisesRegex(ValueError, "negative"):
            apply_event(np.zeros((2, 2)), Event((Edit(0, 0, -2), Edit(1, 1, 2))))
        with self.assertRaisesRegex(ValueError, "outside"):
            apply_event(np.zeros((2, 2)), Event((Edit(0, 2, 1),)))
        with self.assertRaisesRegex(ValueError, "integer"):
            extract_edits(np.array([[0., 1.5], [1.5, 0.]]), np.array([[0., 1.5], [1.5, 0.]]))

    def test_scope_checked_before_optional_rdkit_import(self):
        with self.assertRaisesRegex(ValueError, "scope"):
            be_to_rdkit(np.zeros((1, 1)), np.array([26]))
        with self.assertRaisesRegex(ValueError, "Open-shell"):
            be_to_rdkit(np.ones((1, 1)), np.array([6]))

    def test_optional_rdkit_explicit_h(self):
        try:
            import rdkit
        except ImportError:
            self.skipTest("Optional RDKit is not installed")
        methane = np.zeros((5, 5))
        methane[0, 1:] = 1
        methane[1:, 0] = 1
        mol = be_to_rdkit(methane, np.array([6, 1, 1, 1, 1]))
        self.assertEqual(mol.GetNumAtoms(), 5)
        self.assertTrue(all(atom.GetNumImplicitHs() == 0 for atom in mol.GetAtoms()))


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.source = state()
        self.target = state(apply_event(self.source["be"], sn2_event()))
        self.manifest = self.directory / "training.jsonl"

    def tearDown(self):
        self.temp.cleanup()

    def write(self, extra=None, target=None):
        np.savez_compressed(self.directory / "source.npz", **self.source)
        np.savez_compressed(self.directory / "target.npz", **(self.target if target is None else target))
        entry = {"source": "source.npz", "target": "target.npz", "sequence_id": "reaction-A"}
        entry.update(extra or {})
        self.manifest.write_text(json.dumps(entry) + "\n", encoding="utf-8")
        return entry

    def test_target_atom_map_alignment_and_label_only(self):
        self.write(target=permute(self.target, [2, 0, 1]))
        result = load_record(self.manifest, 0)
        np.testing.assert_array_equal(result["target_be"], self.target["be"])
        np.testing.assert_array_equal(apply_event(result["source"]["be"], result["event"]), self.target["be"])
        self.assertNotIn("target", result)
        self.assertEqual(result["status"], "changed")
        self.assertIsNone(result["is_stop_label"])

    def test_minimal_target_needs_no_physical_arrays_and_aligns_maps(self):
        reordered = permute(self.target, [2, 0, 1])
        minimal = {key: reordered[key] for key in ("be", "atomic_numbers", "atom_maps")}
        self.write(target=minimal)
        result = load_record(self.manifest)
        np.testing.assert_array_equal(result["target_be"], self.target["be"])
        np.testing.assert_array_equal(result["target_stereo"], np.zeros(3, dtype=np.int64))
        self.assertFalse(result["target_stereo_mask"].any())
        self.assertEqual(audit_dataset(self.manifest)["records_valid"], 1)
        with self.assertRaisesRegex(ValueError, "Missing NPZ fields"):
            load_state(self.directory / "target.npz")

    def test_target_physical_members_are_not_decompressed(self):
        target = {key: self.target[key] for key in ("be", "atomic_numbers", "atom_maps", "atom_stereo")}
        # Accessing this object array with allow_pickle=False would raise. Its
        # presence proves target physical members are not accessed at all.
        target["orbital"] = np.array([{"deliberately_unused": True}], dtype=object)
        self.write(target=target)
        result = load_record(self.manifest)
        np.testing.assert_array_equal(result["target_be"], self.target["be"])
        labels = load_target_labels(self.directory / "target.npz")
        self.assertNotIn("orbital", labels)

    def test_missing_target_stereo_does_not_assert_a_stereo_change(self):
        self.source["atom_stereo"][1] = 2
        minimal = {key: self.source[key] for key in ("be", "atomic_numbers", "atom_maps")}
        self.write(target=minimal)
        result = load_record(self.manifest)
        self.assertEqual(result["status"], "unchanged")
        self.assertIsNone(result["is_stop_label"])
        self.assertFalse(result["target_stereo_mask"].any())

    def test_target_label_validation_remains_strict(self):
        minimal = {key: self.target[key] for key in ("be", "atomic_numbers", "atom_maps", "atom_stereo")}
        bad_values = [
            ("atomic_numbers", np.array([17., 6., np.nan])),
            ("atomic_numbers", np.array([17, 6, 0])),
            ("atom_maps", np.array([10, 10, 30])),
            ("atom_maps", np.array([10., 20., 30.])),
            ("atom_stereo", np.zeros((3, 1), dtype=np.int64)),
            ("be", np.full((3, 3), np.inf)),
        ]
        for key, value in bad_values:
            with self.subTest(field=key, shape=value.shape):
                self.write(target=dict(minimal, **{key: value}))
                with self.assertRaises(ValueError):
                    load_record(self.manifest)
        self.write(target={key: value for key, value in minimal.items() if key != "atom_maps"})
        with self.assertRaisesRegex(ValueError, "Missing target NPZ labels"):
            load_record(self.manifest)

    def test_unknown_condition_and_provenance(self):
        self.write()
        result = load_record(self.manifest)
        self.assertEqual(result["condition"], {"temperature_kelvin": 0., "temperature_mask": False})
        self.assertFalse(result["label_provenance"]["is_experimental_failure"])
        self.write({"temperature_kelvin": 298.15})
        self.assertEqual(load_record(self.manifest)["condition"], {"temperature_kelvin": 298.15, "temperature_mask": True})
        for invalid in [False, "25 C", -1, float("nan")]:
            self.write({"temperature_kelvin": invalid})
            with self.assertRaises(ValueError):
                load_record(self.manifest)

    def test_identical_be_stereo_changed_not_stop(self):
        self.target = state()
        self.target["atom_stereo"][1] = 2
        self.write()
        result = load_record(self.manifest)
        self.assertEqual(result["event"].status, "unchanged")
        self.assertEqual(result["status"], "stereo_changed")
        self.assertIsNone(result["is_stop_label"])

    def test_inventory_mismatch(self):
        self.target["atom_maps"][0] = 40
        self.write()
        with self.assertRaisesRegex(ValueError, "inventories"):
            load_record(self.manifest)
        self.target = state()
        self.target["atomic_numbers"][0] = 9
        self.write()
        with self.assertRaisesRegex(ValueError, "elements"):
            load_record(self.manifest)

    def test_bad_arrays_and_no_pickle(self):
        self.write()
        self.source["esp"][0, 0, 0] = np.nan
        np.savez(self.directory / "bad.npz", **self.source)
        with self.assertRaisesRegex(ValueError, "NaN"):
            load_state(self.directory / "bad.npz")
        np.savez(self.directory / "object.npz", object=np.array([{}], dtype=object))
        with self.assertRaises(ValueError):
            load_state(self.directory / "object.npz")

    def test_bad_records_are_reported_not_skipped_silently(self):
        valid = self.write()
        invalid = dict(valid, source="missing.npz")
        with self.manifest.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(invalid) + "\n{not-json}\n")
        report = audit_dataset(self.manifest)
        self.assertEqual(report["records_checked"], 3)
        self.assertEqual(report["records_valid"], 1)
        self.assertEqual(report["records_invalid"], 2)
        self.assertEqual([row["record_index"] for row in report["errors"]], [1, 2])
        self.assertEqual(report["temperature_coverage"], 0.)
        self.assertEqual(audit_dataset(self.manifest, limit=1)["records_checked"], 1)

    def test_synthetic_negatives_not_experimental_failures(self):
        self.write({"label_provenance": {"kind": "synthetic_negative"}})
        provenance = load_record(self.manifest)["label_provenance"]
        self.assertTrue(provenance["is_synthetic_negative"])
        self.assertFalse(provenance["is_experimental_failure"])
        self.write({"label_provenance": {"kind": "synthetic_negative", "is_experimental_failure": True}})
        with self.assertRaisesRegex(ValueError, "synthetic"):
            load_record(self.manifest)

    def test_audit_reports_size_event_length_and_separate_decoder_coverage(self):
        # Electron-balanced bookkeeping can be outside decoder limits. The
        # generic ledger must still load it, with the audit flagging coverage.
        self.source = state(np.array([[10., 0., 0.], [0., 0., 4.], [0., 4., 6.]]))
        self.target = state(np.array([[8., 0., 0.], [0., 0., 3.], [0., 3., 10.]]))
        row = self.write()
        with self.manifest.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(row, target="source.npz")) + "\n")
        report = audit_dataset(self.manifest)
        self.assertEqual(report["records_valid"], 2)
        self.assertEqual(report["records_invalid"], 0)
        self.assertEqual(report["max_atoms"], 3)
        self.assertEqual(report["max_event_edits"], 4)
        self.assertEqual(report["event_length_histogram"], {"4": 1, "0": 1})
        coverage = report["v1_decoder_coverage"]
        self.assertEqual(coverage["source_diagonal_entries_above_8"], 2)
        self.assertEqual(coverage["target_diagonal_entries_above_8"], 2)
        self.assertEqual(coverage["source_unique_bonds_above_3"], 2)
        self.assertEqual(coverage["target_unique_bonds_above_3"], 1)
        self.assertEqual(coverage["source_out_of_bounds_records"], 2)
        self.assertEqual(coverage["target_out_of_bounds_records"], 2)
        self.assertEqual(coverage["either_side_out_of_bounds_records"], 2)

    def test_optional_feasibility_labels_require_explicit_experimental_evidence(self):
        self.write()
        old = load_record(self.manifest)
        self.assertIsNone(old["feasibility_label"])
        self.assertFalse(old["feasibility_mask"])
        for kind, label in [("experimental_success", 1), ("experimental_failure", 0)]:
            self.write({"feasibility_label": label, "label_provenance": {"kind": kind}})
            item = load_record(self.manifest)
            self.assertEqual(item["feasibility_label"], label)
            self.assertTrue(item["feasibility_mask"])
            report = audit_dataset(self.manifest)
            self.assertEqual(report["supervised_feasibility_labels"][str(label)], 1)
            self.assertEqual(report["feasibility_labels_present"], 1)
        # Provenance alone, including an experimental kind, cannot invent a label.
        self.write({"label_provenance": {"kind": "experimental_failure"}})
        self.assertFalse(load_record(self.manifest)["feasibility_mask"])
        for provenance in [{"kind": "synthetic_negative"}, {"kind": "unspecified_step_annotation"},
                           {"kind": "experimental_failure", "is_synthetic_negative": True}]:
            self.write({"feasibility_label": 0, "label_provenance": provenance})
            item = load_record(self.manifest)
            self.assertEqual(item["feasibility_label"], 0)
            self.assertFalse(item["feasibility_mask"])

    def test_invalid_or_conflicting_feasibility_labels_are_rejected(self):
        for label in [True, "0", 2, -1, float("nan")]:
            self.write({"feasibility_label": label})
            with self.assertRaisesRegex(ValueError, "feasibility_label"):
                load_record(self.manifest)
        for kind, label in [("experimental_success", 0), ("experimental_failure", 1)]:
            self.write({"feasibility_label": label, "label_provenance": {"kind": kind}})
            with self.assertRaisesRegex(ValueError, "contradicts"):
                load_record(self.manifest)

    def test_paths_stay_relative_and_inside_export(self):
        for path in ["../outside.npz", "C:/data/state.npz", "/tmp/state.npz", "C:state.npz"]:
            self.write({"source": path})
            with self.assertRaises(ValueError):
                load_record(self.manifest)

    def test_index_handles_comments_and_bom(self):
        row = self.write()
        self.manifest.write_bytes(("\ufeff# comment\n\n" + json.dumps(row) + "\n").encode("utf-8"))
        dataset = ReactionDataset(self.manifest)
        self.assertEqual(len(dataset), 1)
        self.assertEqual(dataset[0]["sequence_id"], "reaction-A")

    def test_missing_old_quality_fields_remain_unknown(self):
        for key in ["frames", "frame_quality", "geometry_mask"]:
            self.source.pop(key)
        self.write()
        result = load_record(self.manifest)
        self.assertFalse(result["source"]["geometry_mask"].any())
        self.assertFalse(result["source"]["orbital_direction_mask"].any())


if __name__ == "__main__":
    unittest.main()
