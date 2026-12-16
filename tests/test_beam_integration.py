"""No training or quantum work: ledger, output and lazy-search contracts."""
import copy
import unittest
from unittest import mock

import numpy as np

from synart_mech.ledger import apply_event, Edit, Event as LedgerEvent, state_key
from synart_mech.search import Event, SearchConfig, beam_search
from synart_mech.structures import structure_summary


def water_state():
    return {"be": np.array([[4, 1, 1], [1, 0, 0], [1, 0, 0]], dtype=np.float32),
            "atomic_numbers": np.array([8, 1, 1]), "atom_maps": np.array([20, 3, 8]),
            "atom_stereo": np.array([0, 0, 0])}


class StructureOutputTests(unittest.TestCase):
    def test_failed_conversion_reports_error_without_invented_smiles(self):
        with mock.patch("synart_mech.structures.be_to_rdkit", side_effect=ValueError("out of scope")):
            result = structure_summary(water_state())
        # In a minimal installation RDKit itself may be unavailable.
        self.assertFalse(result["available"])
        self.assertIsNone(result["mapped_smiles"])
        self.assertIsNotNone(result["error"])

    def test_mapped_smiles_roundtrip_preserves_atom_inventory(self):
        try:
            from rdkit import Chem
        except ImportError:
            self.skipTest("Optional RDKit is not installed")
        state = water_state()
        result = structure_summary(state)
        self.assertTrue(result["available"], result)
        parser = Chem.SmilesParserParams()
        parser.removeHs = False
        molecule = Chem.MolFromSmiles(result["mapped_smiles"], parser)
        self.assertEqual(sorted(atom.GetAtomMapNum() for atom in molecule.GetAtoms()), [3, 8, 20])
        self.assertEqual(sorted(atom.GetAtomicNum() for atom in molecule.GetAtoms()), [1, 1, 8])
        self.assertEqual(sum(atom.GetFormalCharge() for atom in molecule.GetAtoms()), 0)

    def test_stereo_integer_is_not_fabricated_as_smiles_chirality(self):
        state = water_state()
        state["atom_stereo"][0] = 1
        result = structure_summary(state)
        self.assertTrue(result["has_stereo_labels"])
        self.assertEqual(result["stereochemistry"], "not_reconstructed_from_be")
        if result["available"]:
            self.assertNotIn("@", result["mapped_smiles"])


class LedgerBeamTests(unittest.TestCase):
    def test_only_complete_conserving_events_enter_routes(self):
        source = {"be": np.array([[6, 1, 0, 0], [1, 0, 0, 0],
                                 [0, 0, 6, 1], [0, 0, 1, 0]], dtype=np.float32),
                  "atomic_numbers": np.array([8, 1, 17, 1]),
                  "atom_maps": np.array([1, 2, 3, 4]), "atom_stereo": np.zeros(4, int)}
        coupled = ((0, 0, -2), (0, 3, 1), (2, 2, 2), (2, 3, -1))

        class Policy:
            def propose(self, state, features, beam_width):
                return [Event(((0, 3, 1),), -.1), Event(coupled, -.2)]

        class Executor:
            def apply(self, state, event):
                result = copy.deepcopy(state)
                result["be"] = apply_event(state["be"], LedgerEvent(tuple(Edit(*x) for x in event.edits)),
                                            atomic_numbers=state["atomic_numbers"])
                return result

        class Features:
            def get(self, state):
                return {"identity": key(state)}

        class Scorer:
            def score(self, state, features, event):
                return 0.

        def key(state):
            return state_key(state["be"], state["atomic_numbers"], state["atom_maps"], state["atom_stereo"])

        result = beam_search(source, Policy(), Scorer(), Features(), Executor(), key,
                             SearchConfig(max_steps=1, feature_refresh="on_expand"))
        self.assertEqual(len(result.incomplete_routes), 1)
        self.assertEqual(result.rejected[0].reason, "invalid_event")
        state = result.incomplete_routes[0].state
        self.assertEqual(float(state["be"].sum()), float(source["be"].sum()))
        np.testing.assert_array_equal(state["atom_maps"], source["atom_maps"])
        np.testing.assert_array_equal(state["atomic_numbers"], source["atomic_numbers"])
        self.assertFalse(result.completed_routes)


if __name__ == "__main__":
    unittest.main()
