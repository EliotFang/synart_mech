"""Mapped, explicit-hydrogen bond/electron matrices.

The BE convention follows FlowER (FongMunHong/FlowER, MIT): off-diagonal
entries are bond orders and the diagonal counts nonbonding electrons. Unlike
the original implementation, atom-map identifiers need not be contiguous.
BE does not specify a wavefunction, spin state, or new stereochemistry.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from rdkit import Chem


class ChemistryError(ValueError):
    """An input or decoded endpoint violates the supported chemistry contract."""


def parse_mapped_smiles(smiles: str) -> Chem.Mol:
    """Parse and return a molecule ordered by increasing positive atom map.

    Every hydrogen must be its own mapped atom, e.g. ``[O:1][H:2]``. Bracket
    hydrogen counts such as ``[OH:1]`` are rejected rather than silently giving
    different hydrogen identities to the two sides of a reaction.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        raise ChemistryError("Expected a nonempty mapped SMILES string")
    params = Chem.SmilesParserParams()
    params.removeHs = False
    params.sanitize = True
    mol = Chem.MolFromSmiles(smiles, params)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ChemistryError("RDKit could not parse/sanitize the mapped SMILES")
    maps = [atom.GetAtomMapNum() for atom in mol.GetAtoms()]
    if any(value <= 0 for value in maps) or len(set(maps)) != len(maps):
        raise ChemistryError("Every atom needs a unique positive atom-map number")
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            raise ChemistryError("Wildcard atoms cannot define electron counts")
        if atom.GetNumImplicitHs() or atom.GetNumExplicitHs():
            raise ChemistryError(
                f"Atom map {atom.GetAtomMapNum()} has a hydrogen count rather than "
                "separate mapped H atoms; supply an explicit-H mapped reaction"
            )
    mol = Chem.RenumberAtoms(mol, sorted(range(len(maps)), key=maps.__getitem__))
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return mol


def _kekulized(mol: Chem.Mol) -> Chem.Mol:
    result = Chem.Mol(mol)
    try:
        Chem.Kekulize(result, clearAromaticFlags=True)
    except Exception as exc:
        raise ChemistryError("Aromatic molecule could not be kekulized") from exc
    return result


def smiles_to_be(smiles: str) -> dict[str, np.ndarray]:
    """Return aligned BE/element/map/stereochemistry/component arrays."""
    mol = parse_mapped_smiles(smiles)
    kekule = _kekulized(mol)
    count = mol.GetNumAtoms()
    be = np.zeros((count, count), dtype=np.float32)
    for bond in kekule.GetBonds():
        order = bond.GetBondTypeAsDouble()
        if order not in (1.0, 2.0, 3.0):
            raise ChemistryError("Only single/double/triple covalent bonds are supported")
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        be[i, j] = be[j, i] = order
    periodic = Chem.GetPeriodicTable()
    for atom in kekule.GetAtoms():
        i = atom.GetIdx()
        nonbonding = periodic.GetNOuterElecs(atom.GetAtomicNum()) - atom.GetFormalCharge() - be[i].sum()
        if nonbonding < 0 or abs(nonbonding - round(float(nonbonding))) > 1e-6:
            raise ChemistryError(f"Unsupported electron bookkeeping at atom map {atom.GetAtomMapNum()}")
        be[i, i] = nonbonding
    stereo = np.zeros(count, dtype=np.int64)
    for atom in mol.GetAtoms():
        if atom.HasProp("_CIPCode"):
            stereo[atom.GetIdx()] = {"R": 1, "S": 2}.get(atom.GetProp("_CIPCode"), 3)
        elif atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
            stereo[atom.GetIdx()] = 3
    component = np.zeros(count, dtype=np.int64)
    # RDKit fragment order is stable after map sorting; IDs have no cross-state meaning.
    for component_id, atom_indices in enumerate(Chem.GetMolFrags(mol)):
        component[list(atom_indices)] = component_id
    return {
        "be": be,
        "atomic_numbers": np.asarray([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int64),
        "atom_maps": np.asarray([a.GetAtomMapNum() for a in mol.GetAtoms()], dtype=np.int64),
        "atom_stereo": stereo,
        "component_id": component,
    }


def validate_reaction(source_or_reaction: str, target: str | None = None) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Validate identities and total electron/charge conservation on both sides."""
    if target is None:
        parts = source_or_reaction.split(">>")
        if len(parts) != 2 or not all(parts):
            raise ChemistryError("Reaction must contain exactly one '>>' separator")
        source, target = parts
    else:
        source = source_or_reaction
    src, tgt = smiles_to_be(source), smiles_to_be(target)
    for key in ("atom_maps", "atomic_numbers"):
        if not np.array_equal(src[key], tgt[key]):
            raise ChemistryError(f"Reaction does not conserve mapped atom identities: {key}")
    src_mol, tgt_mol = parse_mapped_smiles(source), parse_mapped_smiles(target)
    if [a.GetIsotope() for a in src_mol.GetAtoms()] != [a.GetIsotope() for a in tgt_mol.GetAtoms()]:
        raise ChemistryError("Reaction changes a mapped atom's isotope")
    if not np.isclose(src["be"].sum(dtype=np.float64), tgt["be"].sum(dtype=np.float64), atol=1e-6, rtol=0):
        raise ChemistryError("Reaction changes total valence electron count; include all participating species")
    return src, tgt


def be_to_smiles(source_smiles: str, matrix: Any, atom_maps: Any = None, *, round_tolerance: float = 0.49) -> str:
    """Decode a nearby integer BE endpoint, or raise instead of repairing it.

    Existing source stereocenters are retained only when their incident bonds
    are unchanged; this function never invents product stereochemistry. The
    caller must provide any newly predicted stereochemistry separately.
    """
    mol = _kekulized(parse_mapped_smiles(source_smiles))
    source = smiles_to_be(source_smiles)
    maps = source["atom_maps"]
    candidate = np.asarray(matrix, dtype=np.float64)
    n = mol.GetNumAtoms()
    if candidate.shape != (n, n) or not np.isfinite(candidate).all():
        raise ChemistryError(f"BE endpoint must be a finite {n} by {n} matrix")
    if atom_maps is not None:
        supplied = np.asarray(atom_maps)
        if supplied.shape != (n,) or len(set(supplied.tolist())) != n or set(supplied.tolist()) != set(maps.tolist()):
            raise ChemistryError("Endpoint map IDs differ from the source")
        order = [int(np.flatnonzero(supplied == value)[0]) for value in maps]
        candidate = candidate[np.ix_(order, order)]
    if not np.allclose(candidate, candidate.T, atol=1e-5, rtol=0):
        raise ChemistryError("BE endpoint is not symmetric")
    if not (0 <= round_tolerance <= 0.5):
        raise ValueError("round_tolerance must be between 0 and 0.5")
    rounded = np.rint(candidate)
    if np.max(np.abs(candidate - rounded), initial=0) > round_tolerance:
        raise ChemistryError("Endpoint is too far from integer electron/bond counts")
    if np.any(rounded < 0):
        raise ChemistryError("Negative BE entries are invalid")
    offdiag = rounded.copy()
    np.fill_diagonal(offdiag, 0)
    if np.any(offdiag > 3):
        raise ChemistryError("Decoded bond order is outside zero/single/double/triple")
    if rounded.sum() != float(source["be"].sum(dtype=np.float64)):
        raise ChemistryError("Rounding changed the conserved total electron count")
    rw = Chem.RWMol(mol)
    changed_atoms: set[int] = set()
    bond_types = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
    for i in range(n):
        for j in range(i + 1, n):
            old, new = int(source["be"][i, j]), int(rounded[i, j])
            if old == new:
                continue
            changed_atoms.update((i, j))
            if old:
                rw.RemoveBond(i, j)
            if new:
                rw.AddBond(i, j, bond_types[new])
    periodic = Chem.GetPeriodicTable()
    for atom in rw.GetAtoms():
        i = atom.GetIdx()
        atom.SetFormalCharge(int(periodic.GetNOuterElecs(atom.GetAtomicNum()) - rounded[i].sum()))
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(0)
        # Let sanitize establish valence-compatible radicals; BE is not spin resolved.
        atom.SetNumRadicalElectrons(0)
        if i in changed_atoms:
            atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for bond in rw.GetBonds():
        if bond.GetBeginAtomIdx() in changed_atoms or bond.GetEndAtomIdx() in changed_atoms:
            bond.SetStereo(Chem.BondStereo.STEREONONE)
            bond.SetBondDir(Chem.BondDir.NONE)
    decoded = rw.GetMol()
    try:
        Chem.SanitizeMol(decoded)
        Chem.AssignStereochemistry(decoded, cleanIt=True, force=True)
        smiles = Chem.MolToSmiles(decoded, canonical=True, isomericSmiles=True, allHsExplicit=True)
        check = smiles_to_be(smiles)
    except Exception as exc:
        raise ChemistryError("Decoded endpoint failed RDKit sanitization") from exc
    # Aromatic resonance may choose the alternative Kekule representation.
    if not np.array_equal(check["atom_maps"], maps) or not np.array_equal(check["atomic_numbers"], source["atomic_numbers"]):
        raise ChemistryError("Decoded endpoint changed mapped atom identity")
    if check["be"].sum(dtype=np.float64) != rounded.sum():
        raise ChemistryError("Sanitization changed the total electron count")
    return smiles
