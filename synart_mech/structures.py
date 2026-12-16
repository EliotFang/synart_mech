"""Optional, explicit-atom structure exports for search results.

SMILES are a readable connectivity view, never extra neural input. Full mapped
BE/atom arrays remain the authoritative output. A CIP integer does not identify
a tetrahedral neighbor permutation, so no R/S or E/Z assignment is fabricated.
"""
from __future__ import annotations

import numpy as np

from .ledger import be_to_rdkit


def structure_summary(state):
    """Return mapped/plain connectivity SMILES or an explicit conversion error.

    Optional RDKit absence and chemistry outside the supported reconstruction
    scope do not hide otherwise valid ledger output. Explicit H atoms remain in
    the SMILES, preserving the atom inventory and map identity.
    """
    result = {
        "available": False,
        "smiles": None,
        "mapped_smiles": None,
        "scope": "closed-shell connectivity; explicit atoms and hydrogens",
        "stereochemistry": "not_reconstructed_from_be",
        "has_stereo_labels": bool(np.any(np.asarray(state.get("atom_stereo", [])) != 0)),
        "error": None,
    }
    try:
        from rdkit import Chem
        molecule = be_to_rdkit(state["be"], state["atomic_numbers"], state["atom_maps"])
        result["mapped_smiles"] = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
        plain = Chem.Mol(molecule)
        for atom in plain.GetAtoms():
            atom.SetAtomMapNum(0)
        result["smiles"] = Chem.MolToSmiles(plain, canonical=True, isomericSmiles=True)
        result["available"] = True
    except (ImportError, ValueError, RuntimeError) as exc:
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}
    return result
