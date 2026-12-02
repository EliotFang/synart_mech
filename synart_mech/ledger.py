"""Independent NumPy bond/electron ledger; not a learned molecular encoder.

Diagonal entries count nonbonding electrons; off-diagonal entries are bond
orders. Consequently ``be.sum()`` counts electrons in this representation.
An Event is an atomic transaction: its individual edits are not intermediates.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Iterable

import numpy as np


# Optional RDKit reconstruction is deliberately scoped. It does not impose a
# universal octet rule. Simple alkali/alkaline-earth ions can be bookkeeping
# spectators, but transition metals and open-shell chemistry are not V1 claims.
V1_VALENCE_ELECTRONS = {1: 1, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7,
                       11: 1, 12: 2, 14: 4, 15: 5, 16: 6, 17: 7,
                       19: 1, 20: 2, 35: 7, 53: 7}


@dataclass(frozen=True)
class Edit:
    i: int
    j: int
    delta: int

    def __post_init__(self):
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
               for v in (self.i, self.j, self.delta)):
            raise ValueError("Edit indices and delta must be integers")
        if self.i < 0 or self.j < self.i:
            raise ValueError("Edit requires 0 <= i <= j")
        if self.delta not in (-2, -1, 1, 2):
            raise ValueError("Edit delta must be -2, -1, 1, or 2")


@dataclass(frozen=True)
class Event:
    edits: tuple[Edit, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "edits", tuple(self.edits))
        if not all(isinstance(edit, Edit) for edit in self.edits):
            raise TypeError("Event contains Edit objects")

    @property
    def status(self) -> str:
        # Cancelling edits are also unchanged. Neither status means STOP.
        totals: dict[tuple[int, int], int] = {}
        for edit in self.edits:
            key = (edit.i, edit.j)
            totals[key] = totals.get(key, 0) + edit.delta
        return "changed" if any(totals.values()) else "unchanged"


def validate_be(be) -> np.ndarray:
    matrix = np.asarray(be)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("BE must be a nonempty square matrix")
    if matrix.dtype.kind not in "iuf" or not np.isfinite(matrix).all():
        raise ValueError("BE must contain finite numeric values")
    if not np.allclose(matrix, matrix.T, atol=1e-6, rtol=0):
        raise ValueError("BE must be symmetric")
    if np.any(matrix < -1e-6):
        raise ValueError("BE entries cannot be negative")
    if not np.allclose(matrix, np.rint(matrix), atol=1e-6, rtol=0):
        raise ValueError("V1 BE requires integer entries; kekulize aromatic bonds explicitly")
    return matrix


def apply_event(be, event: Event | Iterable[Edit], *, atomic_numbers=None,
                check_valence: bool = False) -> np.ndarray:
    """Return a new state only if the COMPLETE event conserves electrons.

    This checks bookkeeping, not energetics or experimental feasibility. With
    ``check_valence`` RDKit additionally checks the declared closed-shell scope.
    """
    original = validate_be(be)
    edits = event.edits if isinstance(event, Event) else tuple(event)
    result = original.astype(np.float64, copy=True)
    for edit in edits:
        if not isinstance(edit, Edit):
            raise TypeError("Expected Edit objects")
        if edit.j >= len(result):
            raise ValueError("Edit index outside atom inventory")
        result[edit.i, edit.j] += edit.delta
        if edit.i != edit.j:
            result[edit.j, edit.i] += edit.delta
    # No checks on temporary prefixes: concerted events may require several
    # compensating electron/bond updates before any chemical state exists.
    validate_be(result)
    if not np.isclose(result.sum(), original.sum(), atol=1e-6, rtol=0):
        raise ValueError("Complete event does not conserve total BE electrons")
    if atomic_numbers is not None and np.asarray(atomic_numbers).shape != (len(result),):
        raise ValueError("Atomic-number inventory must match BE")
    if check_valence:
        if atomic_numbers is None:
            raise ValueError("Valence checking needs atomic_numbers")
        be_to_rdkit(result, atomic_numbers)
    return result.astype(np.float32)


def extract_edits(source_be, target_be) -> Event:
    """Create upper-triangle edits, decomposing large integer deltas into <=2."""
    source = validate_be(source_be)
    target = validate_be(target_be)
    if source.shape != target.shape:
        raise ValueError("Source and target atom inventory sizes differ")
    if not np.isclose(source.sum(), target.sum(), atol=1e-6, rtol=0):
        raise ValueError("Source/target electron totals differ")
    changes = np.rint(target - source).astype(np.int64)
    edits = []
    for i, j in zip(*np.triu_indices(len(source))):
        delta = int(changes[i, j])
        while delta:
            piece = (1 if delta > 0 else -1) * min(abs(delta), 2)
            edits.append(Edit(int(i), int(j), piece))
            delta -= piece
    event = Event(tuple(edits))
    if not np.array_equal(apply_event(source, event), np.asarray(target, dtype=np.float32)):
        raise ValueError("Extracted event failed exact reconstruction")
    return event


def _integer_vector(values, n: int, name: str) -> np.ndarray:
    vector = np.asarray(values)
    if vector.shape != (n,) or vector.dtype.kind not in "iu":
        raise ValueError(f"{name} must be an integer vector of length N")
    return vector.astype(np.int64)


def state_key(be, atomic_numbers, atom_maps, atom_stereo=None) -> str:
    """Hash mapped chemical state independent of array permutation.

    Includes stereochemistry. This is not a canonical key across map renumbering,
    resonance forms, tautomers, conformers, or different electronic methods.
    Geometry/feature caches must additionally include their calculation identity.
    """
    matrix = validate_be(be)
    n = len(matrix)
    maps = _integer_vector(atom_maps, n, "atom_maps")
    elements = _integer_vector(atomic_numbers, n, "atomic_numbers")
    if np.any(maps <= 0) or len(np.unique(maps)) != n or np.any(elements <= 0):
        raise ValueError("Atom maps must be unique positive IDs; elements positive")
    stereo = np.zeros(n, dtype=np.int64) if atom_stereo is None else _integer_vector(atom_stereo, n, "atom_stereo")
    order = np.argsort(maps)
    payload = {"schema": "synart_mech_ledger_v1", "maps": maps[order].tolist(),
               "elements": elements[order].tolist(), "stereo": stereo[order].tolist(),
               "be": np.rint(matrix[np.ix_(order, order)]).astype(np.int64).tolist()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def be_to_rdkit(be, atomic_numbers, atom_maps=None):
    """Optional explicit-atom RDKit reconstruction and valence sanitization.

    Existing explicit H atoms remain atoms; no implicit H is invented. This does
    not reconstruct tetrahedral stereochemistry from integer labels. Odd
    nonbonding populations/open-shell states and unsupported elements are refused.
    A chemically sanitized molecule is not evidence of reaction feasibility.
    """
    matrix = validate_be(be)
    elements = _integer_vector(atomic_numbers, len(matrix), "atomic_numbers")
    unsupported = sorted(set(map(int, elements)) - V1_VALENCE_ELECTRONS.keys())
    if unsupported:
        raise ValueError(f"Outside V1 main-group/spectator-ion scope: Z={unsupported}")
    if np.any(np.rint(np.diag(matrix)).astype(np.int64) % 2):
        raise ValueError("Open-shell/nonpaired diagonal populations are outside V1 RDKit reconstruction")
    from rdkit import Chem  # Optional, deliberately not imported for NumPy use.
    maps = None if atom_maps is None else _integer_vector(atom_maps, len(matrix), "atom_maps")
    mol = Chem.RWMol()
    for index, element in enumerate(elements):
        atom = Chem.Atom(int(element))
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(0)
        charge = V1_VALENCE_ELECTRONS[int(element)] - int(round(float(matrix[index].sum())))
        atom.SetFormalCharge(charge)
        if maps is not None:
            atom.SetAtomMapNum(int(maps[index]))
        mol.AddAtom(atom)
    bonds = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
    for i in range(len(matrix)):
        for j in range(i + 1, len(matrix)):
            order = int(round(float(matrix[i, j])))
            if order:
                if order not in bonds:
                    raise ValueError("Only explicit single/double/triple bonds are supported in V1")
                mol.AddBond(i, j, bonds[order])
    result = mol.GetMol()
    Chem.SanitizeMol(result)
    if any(atom.GetNumRadicalElectrons() for atom in result.GetAtoms()):
        raise ValueError("RDKit inferred radicals outside V1 closed-shell scope")
    return result
