"""Small quality-audit tests; no xTB, model weights, Torch or training."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from synart_mech.quality import audit_prepared


class QualityTests(unittest.TestCase):
    def setUp(self):
        temporary_root = Path(__file__).resolve().parents[1] / ".work" / "tests"
        temporary_root.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(prefix="quality_", dir=temporary_root)
        self.root = Path(self.tmp.name)
        self.state = {
            "atomic_numbers": np.array([8, 1, 1]), "atom_maps": np.array([1, 2, 3]),
            "atom_stereo": np.zeros(3, dtype=np.int64), "component_id": np.zeros(3, dtype=np.int64),
            "be": np.array([[4, 1, 1], [1, 0, 0], [1, 0, 0]], dtype=np.float32),
            "coordinates": np.array([[0, 0, 0], [.9, 0, 0], [0, .9, 0]], dtype=np.float32),
            "frames": np.tile(np.eye(3, dtype=np.float32), (3, 1, 1)),
            "frame_quality": np.full(3, 2, dtype=np.int64), "geometry_mask": np.ones(3, dtype=bool),
            "modality_mask": np.ones((3, 3), dtype=bool), "orbital_direction_mask": np.ones((3, 2), dtype=bool),
        }
        for name, width in (("steric", 5), ("esp", 5), ("orbital", 8)):
            self.state[name] = np.ones((3, 2, width), dtype=np.float32)
            self.state[name + "_mask"] = np.ones((3, 2), dtype=bool)
        self.source = self.root / "source.npz"
        self.target = self.root / "target.npz"
        self.manifest = self.root / "training.jsonl"
        self.entry = {"source": "source.npz", "target": "target.npz", "sequence_id": "test-only", "_row_id": 17}
        self.save()

    def tearDown(self):
        self.tmp.cleanup()

    def save(self, metadata=True):
        np.savez_compressed(self.source, **self.state)
        labels = {name: self.state[name] for name in ("be", "atomic_numbers", "atom_maps")}
        np.savez_compressed(self.target, **labels)
        self.manifest.write_text(json.dumps(self.entry) + "\n", encoding="utf-8")
        if metadata:
            self.meta = {
                "status": "complete", "has_masked_failures": False, "failures": [],
                "npz_sha256": hashlib.sha256(self.source.read_bytes()).hexdigest(), "atom_maps": [1, 2, 3],
                "fragments": [{"status": "complete", "component_id": 0, "atom_maps": [1, 2, 3],
                               "xtb": {"status": "complete", "charge": 0, "unpaired_electrons": 0}}],
            }
            self.save_metadata()

    def save_metadata(self):
        self.source.with_suffix(".json").write_text(json.dumps(self.meta), encoding="utf-8")

    def audit(self, **kwargs):
        return audit_prepared(self.manifest, **kwargs)

    def test_valid_record_and_verified_sidecar(self):
        report = self.audit(require_metadata=True)
        self.assertEqual((report["records_total"], report["records_valid"], report["records_invalid"]), (1, 1, 0))
        self.assertEqual(report["physics_status_counts"], {"metadata_checked": 1})
        self.assertEqual(report["labels_created"], 0)

    def test_missing_legacy_metadata_warns_or_rejects_explicitly(self):
        self.source.with_suffix(".json").unlink()
        report = self.audit()
        self.assertEqual(report["records_valid"], 1)
        self.assertEqual(report["physics_status_counts"], {"unverified": 1})
        self.assertEqual(self.audit(require_metadata=True)["records_invalid"], 1)

    def test_masked_failure_is_not_complete_or_negative(self):
        self.meta["has_masked_failures"] = True
        self.save_metadata()
        report = self.audit(require_complete_modalities=False)
        self.assertEqual(report["records_invalid"], 1)
        self.assertIn("physics_failed", report["error_counts"])
        self.assertFalse(report["experimental_failure_inferred_from_computation"])
        self.assertNotIn("feasibility_label", json.loads(self.manifest.read_text()))

    def test_fragment_failure_and_nonzero_spin_rejected(self):
        self.meta["fragments"][0]["xtb"].update(status="failed", unpaired_electrons=1)
        self.save_metadata()
        report = self.audit()
        self.assertIn("physics_failed", report["error_counts"])
        self.assertIn("open_shell", report["error_counts"])

    def test_buried_atom_can_lack_esp(self):
        self.state["esp_mask"][0] = False
        self.state["modality_mask"][0, 1] = False
        self.save()
        self.assertEqual(self.audit()["records_valid"], 1)

    def test_missing_quantum_modalities_rejected_without_sidecar(self):
        self.state["esp_mask"][:] = False
        self.state["orbital_mask"][:] = False
        self.state["orbital_direction_mask"][:] = False
        self.state["modality_mask"][:, 1:] = False
        self.save()
        self.source.with_suffix(".json").unlink()
        self.assertIn("incomplete_modalities", self.audit()["error_counts"])
        report = self.audit(require_complete_modalities=False)
        self.assertEqual(report["records_valid"], 1)
        self.assertIn("incomplete_modalities", report["warning_counts"])

    def test_modality_geometry_and_direction_masks_checked(self):
        self.state["geometry_mask"][0] = False
        self.state["modality_mask"][1, 0] = False
        self.save()
        errors = self.audit()["error_counts"]
        self.assertIn("modality_mask_mismatch", errors)
        self.assertIn("geometry_mask_mismatch", errors)
        self.assertIn("orbital_direction_mask", errors)

    def test_undefined_directions_are_allowed(self):
        self.state["frame_quality"][0] = 1
        self.state["orbital_direction_mask"][0] = False
        self.save()
        self.assertEqual(self.audit()["records_valid"], 1)

    def test_target_physics_is_never_accessed(self):
        labels = {name: self.state[name] for name in ("be", "atomic_numbers", "atom_maps")}
        # Object-array access would raise allow_pickle=False; unused target
        # physical members must remain unread, rather than become inputs.
        np.savez_compressed(self.target, **labels, esp=np.array([object()], dtype=object),
                            orbital=np.full((3, 2, 8), np.nan), steric=np.array(["unused"]))
        self.assertEqual(self.audit()["records_valid"], 1)

    def test_finite_dtype_shape_and_atom_map_errors_are_reported(self):
        mutations = [lambda: self.state["esp"].fill(np.nan),
                     lambda: self.state.update(atomic_numbers=np.array([8., 1., 1.])),
                     lambda: self.state.update(coordinates=np.zeros((2, 3))),
                     lambda: self.state.update(atom_maps=np.array([1, 1, 3]))]
        original = {key: value.copy() for key, value in self.state.items()}
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                self.state = {key: value.copy() for key, value in original.items()}
                mutate()
                self.save()
                self.assertIn("schema_or_alignment", self.audit()["error_counts"])

    def test_target_electron_conservation_is_checked(self):
        labels = {name: self.state[name].copy() for name in ("be", "atomic_numbers", "atom_maps")}
        labels["be"][0, 0] += 2
        np.savez_compressed(self.target, **labels)
        self.assertIn("schema_or_alignment", self.audit()["error_counts"])

    def test_model_scope_and_limits_are_explicit(self):
        self.assertIn("max_atoms", self.audit(max_atoms=2)["error_counts"])
        self.state["atomic_numbers"][0] = 26
        self.state["be"][0, 0] = 3
        self.save()
        errors = self.audit()["error_counts"]
        self.assertIn("unsupported_elements", errors)
        self.assertIn("open_shell", errors)

    def test_metadata_hash_and_charge_mismatch(self):
        self.meta["npz_sha256"] = "0" * 64
        self.meta["fragments"][0]["xtb"]["charge"] = 1
        self.save_metadata()
        errors = self.audit()["error_counts"]
        self.assertIn("hash_mismatch", errors)
        self.assertIn("charge_mismatch", errors)

    def test_bridge_hash_uses_export_not_backend_npz(self):
        old = self.meta
        self.meta = {"output_npz_sha256": old["npz_sha256"], "backend_metadata": dict(old, npz_sha256="0" * 64)}
        self.save_metadata()
        self.assertEqual(self.audit()["records_valid"], 1)

    def test_invalid_row_does_not_hide_later_valid_observation(self):
        self.manifest.write_text("{broken}\n" + json.dumps(self.entry) + "\n", encoding="utf-8")
        report = self.audit()
        self.assertEqual((report["records_checked"], report["records_invalid"], report["records_valid"]), (2, 1, 1))
        self.assertEqual(report["issues"][0]["record_index"], 0)

    def test_absolute_and_escaping_paths_rejected(self):
        for path in ("../source.npz", "C:/data/source.npz", "/tmp/source.npz"):
            self.entry["source"] = path
            self.manifest.write_text(json.dumps(self.entry) + "\n", encoding="utf-8")
            self.assertIn("schema_or_alignment", self.audit()["error_counts"])

    def test_clean_manifest_keeps_duplicates_and_never_unchecked_rows(self):
        self.manifest.write_text((json.dumps(self.entry) + "\n") * 3, encoding="utf-8")
        original = self.manifest.read_bytes()
        clean = self.root / "clean.jsonl"
        report_path = self.root / "audit.json"
        report = self.audit(limit=2, clean_manifest=clean, report_path=report_path)
        self.assertEqual((report["records_unchecked"], report["clean_records"]), (1, 2))
        self.assertFalse(report["complete_audit"])
        self.assertEqual(len(clean.read_text().splitlines()), 2)
        self.assertEqual(self.manifest.read_bytes(), original)
        self.assertEqual(json.loads(report_path.read_text())["records_valid"], 2)
        with self.assertRaises(FileExistsError):
            self.audit(clean_manifest=clean)

    def test_clean_manifest_rebases_relative_paths(self):
        nested = self.root / "sub"
        nested.mkdir()
        self.source.replace(nested / "source.npz")
        self.source.with_suffix(".json").replace(nested / "source.json")
        self.target.replace(nested / "target.npz")
        self.manifest.replace(nested / "training.jsonl")
        report = audit_prepared(nested / "training.jsonl", clean_manifest=self.root / "clean.jsonl")
        self.assertEqual(report["clean_records"], 1)
        row = json.loads((self.root / "clean.jsonl").read_text())
        self.assertEqual(row["source"], "sub/source.npz")
        self.assertEqual(audit_prepared(self.root / "clean.jsonl")["records_valid"], 1)

    def test_issue_limit_reports_truncation_and_all_counts(self):
        self.manifest.write_text("{broken}\n" * 3, encoding="utf-8")
        report = self.audit(max_issues=1)
        self.assertEqual(report["records_invalid"], 3)
        self.assertEqual(report["issues_total"], 3)
        self.assertTrue(report["issues_truncated"])
        self.assertEqual(len(report["issues"]), 1)


if __name__ == "__main__":
    unittest.main()
