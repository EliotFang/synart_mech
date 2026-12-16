"""Small symbolic chemistry tests: no neural model or feature calculation."""
from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
import subprocess
import sys
import unittest
import numpy as np

from synart_mech.electronic_state import (ElectronicConfig, bond_matrix,
    formal_charges, resonance_summary, validate_state)
from synart_mech.electronic_repair import repair_state, repair_candidate

HAS_RDKIT = importlib.util.find_spec("rdkit") is not None
REPAIR = ElectronicConfig(mode="repair", max_alternatives=8, max_repairs_per_event=8)


def state(z, bonds, charges, maps=None):
    from synart_mech.ledger import V1_VALENCE_ELECTRONS
    z = np.array(z, dtype=np.int64)
    be = np.array(bonds, dtype=np.int64)
    for i, q in enumerate(charges):
        be[i, i] = V1_VALENCE_ELECTRONS[int(z[i])] - int(be[i].sum()) - q
    return {"be": be, "atomic_numbers": z,
            "atom_maps": np.array(maps or list(range(1, len(z)+1)), dtype=np.int64)}


class ElectronicStateTests(unittest.TestCase):
    def test_configuration_roundtrip_and_limits(self):
        self.assertEqual(ElectronicConfig.from_mapping(None).mode, "off")
        self.assertEqual(ElectronicConfig.from_mapping(REPAIR.to_dict()), REPAIR)
        for config in ({"mode": "unknown"}, {"max_variants": 0}, {"max_search_nodes": True}, {"unknown": 1}):
            with self.assertRaises(ValueError):
                ElectronicConfig.from_mapping(config)

    def test_import_and_off_mode_have_no_optional_dependencies(self):
        code = ("import sys; from synart_mech.electronic_repair import repair_state; "
                "assert repair_state({})['status']=='disabled'; "
                "assert 'rdkit' not in sys.modules; assert 'torch' not in sys.modules")
        completed = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_bromine_single_and_double_are_distinct_from_halonium(self):
        normal = state([35,35], [[0,1],[1,0]], [0,0])
        bad = state([35,35], [[0,3],[3,0]], [0,0])
        halonium = state([35,1,1], [[0,1,1],[1,0,0],[1,0,0]], [1,0,0])
        self.assertTrue(validate_state(normal)["valid"])
        self.assertFalse(validate_state(bad)["valid"])
        self.assertTrue(validate_state(halonium)["valid"])
        repaired = repair_state(bad, source_state=normal, config=REPAIR)
        self.assertEqual(repaired["status"], "repaired_unique")
        np.testing.assert_array_equal(repaired["candidates"][0]["state"]["be"], normal["be"])
        self.assertEqual(repair_state(bad, config={"mode":"repair", "allow_bond_templates":False})["status"], "no_solution")

    def test_ozone_requires_charge_separation_and_keeps_mapping_alternatives(self):
        invalid = state([8,8,8], [[0,2,0],[2,0,2],[0,2,0]], [0,0,0])
        before = deepcopy(invalid)
        repaired = repair_state(invalid, config=REPAIR)
        self.assertEqual(repaired["status"], "ambiguous")
        self.assertEqual(len(repaired["candidates"]), 2)
        keys = set()
        for item in repaired["candidates"]:
            fixed = item["state"]
            self.assertTrue(validate_state(fixed)["valid"])
            self.assertEqual(int(fixed["be"].sum()), int(invalid["be"].sum()))
            self.assertEqual(sorted(formal_charges(fixed["be"], fixed["atomic_numbers"]).tolist()), [-1,0,1])
            summary = resonance_summary(fixed)
            self.assertFalse(summary["state_changed"])
            keys.add(summary["equivalence_key"])
        self.assertEqual(len(keys), 1)
        np.testing.assert_array_equal(invalid["be"], before["be"])

    def test_dioxygen_odd_electrons_and_metals_are_not_auto_repaired(self):
        o2 = state([8,8], [[0,2],[2,0]], [0,0])
        odd = state([6,1,1,1], [[0,1,1,1],[1,0,0,0],[1,0,0,0],[1,0,0,0]], [0,0,0,0])
        for item in (o2, odd):
            self.assertEqual(repair_state(item, config=REPAIR)["status"], "unsupported")
        tm = {"be": np.array([[6]]), "atomic_numbers": np.array([26]), "atom_maps": np.array([1])}
        self.assertEqual(repair_state(tm, config=REPAIR)["status"], "unsupported")

    def test_peroxide_template_conserves_electrons_and_heavy_adjacency(self):
        # H-O#O-H is an erroneous closed-shell symbolic state with total Q=0.
        bad = state([1,8,8,1], [[0,1,0,0],[1,0,3,0],[0,3,0,1],[0,0,1,0]], [0,0,0,0])
        bad["geometry_id"] = "old"
        bad["atom_stereo"] = np.ones(4, dtype=np.int64)
        result = repair_state(bad, config=REPAIR)
        self.assertEqual(result["status"], "repaired_unique", result)
        fixed = result["candidates"][0]["state"]
        self.assertEqual(int(fixed["be"][1,2]), 1)
        self.assertEqual(int(fixed["be"].sum()), int(bad["be"].sum()))
        np.testing.assert_array_equal(bond_matrix(fixed["be"])>0, bond_matrix(bad["be"])>0)
        np.testing.assert_array_equal(fixed["atom_maps"], bad["atom_maps"])
        self.assertNotIn("geometry_id", fixed)
        self.assertFalse(np.any(fixed["atom_stereo"]))
        self.assertEqual(bad["geometry_id"], "old")

    def test_source_inventory_and_total_charge_checks(self):
        s = state([35,35], [[0,3],[3,0]], [0,0])
        source = state([35,35], [[0,1],[1,0]], [0,0])
        source["isotopes"] = np.array([79,0])
        self.assertEqual(repair_state(s, source_state=source, config=REPAIR)["status"], "input_error")
        source.pop("isotopes")
        source["be"][0,0] += 2
        self.assertEqual(repair_state(s, source_state=source, config=REPAIR)["status"], "input_error")

    def test_node_budget_and_output_cap_never_imply_unique(self):
        s = state([8,8,8], [[0,2,0],[2,0,2],[0,2,0]], [0,0,0])
        limited = repair_state(s, config={"mode":"repair", "max_search_nodes":1})
        self.assertEqual(limited["status"], "budget_exceeded")
        self.assertLessEqual(limited["diagnostics"]["search_nodes"], 1)
        output_limited = repair_state(s, config={"mode":"repair", "max_alternatives":1})
        self.assertEqual(output_limited["status"], "ambiguous")
        self.assertEqual(len(output_limited["candidates"]), 1)
        variant_limited = repair_state(s, config={"mode":"repair", "max_variants":1})
        self.assertEqual(variant_limited["status"], "budget_exceeded")


@unittest.skipUnless(HAS_RDKIT, "SMILES adapter needs optional RDKit")
class ElectronicSmilesTests(unittest.TestCase):
    BRIDGE = "[C:1]([H:2])([H:3])([H:4])[H-:5][Cl:6].[H+:7]"
    SOURCE = "[C:1]([H:2])([H:3])([H:4])[H:5].[Cl:6][H:7]"
    OHO = "[C:1]([H:5])([H:6])([H:7])[O:2][H-:3][O:4][H:8].[H+:9]"

    def parse(self, smiles):
        from rdkit import Chem
        p = Chem.SmilesParserParams()
        p.removeHs = False
        mol = Chem.MolFromSmiles(smiles, p)
        self.assertIsNotNone(mol)
        return mol

    def test_charge_only_unique_and_idempotent(self):
        result = repair_candidate("C[N+2](C)C[Br-2]", source_smiles="CN(C)CBr")
        self.assertEqual(result["status"], "repaired_unique", result)
        self.assertTrue(all(a.GetFormalCharge()==0 for a in self.parse(result["selected_smiles"]).GetAtoms()))
        self.assertEqual(repair_candidate(result["selected_smiles"])["status"], "valid")
        json.dumps(result, allow_nan=False)

    def test_sparse_output_reconstructs_full_electron_ledger(self):
        from synart_mech.electronic_repair import _mol_state, _parse_smiles
        smiles = "C[N+2](C)C[Br-2]"
        result = repair_candidate(smiles, source_smiles="CN(C)CBr")
        sparse = result["selected_electronic_state"]
        self.assertNotIn("be", sparse)
        matrix = np.diag(sparse["nonbonding_electrons"])
        for i, j, order in sparse["bonds"]:
            matrix[i,j] = matrix[j,i] = order
        original, _ = _mol_state(_parse_smiles(smiles))
        self.assertEqual(int(matrix.sum()), int(original["be"].sum()))
        state_value = {"be": matrix, "atomic_numbers": np.array(sparse["atomic_numbers"]),
                       "atom_maps": np.array(sparse["internal_atom_maps"])}
        self.assertTrue(validate_state(state_value)["valid"])

    def test_h_bridge_free_proton_and_inventory_preserved(self):
        result = repair_candidate(self.BRIDGE, source_smiles=self.SOURCE)
        self.assertEqual(result["status"], "ambiguous", result)
        self.assertIsNone(result["selected_smiles"])
        expected = sorted((a.GetAtomMapNum(),a.GetAtomicNum(),a.GetIsotope()) for a in self.parse(self.BRIDGE).GetAtoms())
        for alt in result["alternatives"]:
            mol = self.parse(alt["smiles"])
            self.assertEqual(sorted((a.GetAtomMapNum(),a.GetAtomicNum(),a.GetIsotope()) for a in mol.GetAtoms()), expected)
            free = next(a for a in mol.GetAtoms() if a.GetAtomMapNum()==7)
            self.assertEqual((free.GetDegree(),free.GetFormalCharge()), (0,1))
            self.assertTrue(all(a.GetDegree()<=1 for a in mol.GetAtoms() if a.GetAtomicNum()==1))
        json.dumps(result, allow_nan=False)

    def test_oxygen_h_ambiguity_not_arbitrarily_selected(self):
        result = repair_candidate(self.OHO, max_alternatives=1)
        self.assertEqual(result["status"], "ambiguous")
        self.assertIsNone(result["selected_smiles"])

    def test_valid_ions_hypervalent_aromatic_isotope_and_n_oxide_unchanged(self):
        for smiles in ("[H+]", "[H-]", "[NH4+]", "[Cl-]", "P(Cl)(Cl)Cl", "OP(=O)(O)O",
                       "CS(=O)(=O)C", "C[S+](C)[O-]", "c1ccc2ccccc2c1", "[2H]OC",
                       "C[N+](C)(C)[O-]", "C[N+](=O)[O-]", "[O-][O+]=O"):
            with self.subTest(smiles=smiles):
                result = repair_candidate(smiles, suggest_protonation=False)
                self.assertEqual(result["status"], "valid", result)
                self.assertEqual(result["selected_smiles"], smiles)

    def test_templates_export_standard_ozone_and_br2(self):
        br = repair_candidate("Br#Br")
        self.assertEqual(br["status"], "repaired_unique", br)
        self.assertEqual(self.parse(br["selected_smiles"]).GetBondWithIdx(0).GetBondTypeAsDouble(), 1)
        ozone = repair_candidate("O=O=O")
        self.assertEqual(ozone["status"], "ambiguous", ozone)
        for alt in ozone["alternatives"]:
            self.assertEqual(sorted(a.GetFormalCharge() for a in self.parse(alt["smiles"]).GetAtoms()), [-1,0,1])
        self.assertEqual(repair_candidate("Br#Br", bond_templates=False)["status"], "no_solution")

    def test_unsupported_spin_and_source_failure_are_not_selected(self):
        for smiles in ("[CH3]", "[Fe+2]", "O=O"):
            self.assertEqual(repair_candidate(smiles)["status"], "unsupported")
        for smiles, source in (("C","O"), ("[2H]O","O"), ("[H+]","[H-]"),
                               ("[O:1]([H:2])[H:3]","[O:2]([H:1])[H:3]"), ("BrBr","Br#Br")):
            with self.subTest(smiles=smiles,source=source):
                result = repair_candidate(smiles, source_smiles=source)
                self.assertEqual(result["status"], "input_error", result)
                self.assertIsNone(result["selected_smiles"])
        self.assertEqual(repair_candidate("invalid smiles")["status"], "input_error")

    def test_protonation_is_separate_and_never_adopted(self):
        smiles = "[O-:1][H:2].[H+:3]"
        result = repair_candidate(smiles)
        self.assertEqual(result["status"], "valid")
        self.assertEqual(result["selected_smiles"], smiles)
        self.assertTrue(result["protonation_suggestions"])
        self.assertTrue(all(not s["accepted"] for s in result["protonation_suggestions"]))
        json.dumps(result, allow_nan=False)

    def test_partial_heavy_maps_still_check_element_identity(self):
        result = repair_candidate("[CH3:1][OH:2]", source_smiles="[CH3:2][OH:1]")
        self.assertEqual(result["status"], "input_error", result)
        self.assertIsNone(result["selected_smiles"])

    def test_h_variant_search_node_budget_is_candidate_global(self):
        for budget in (1, 11):
            result = repair_candidate(self.OHO, max_search_nodes=budget)
            self.assertEqual(result["status"], "budget_exceeded", result)
            self.assertLessEqual(result["diagnostics"]["search_nodes"], budget)
            self.assertIsNone(result["selected_smiles"])


if __name__ == "__main__":
    unittest.main()
