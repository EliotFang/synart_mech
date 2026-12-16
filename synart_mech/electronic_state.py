"""External symbolic electron-state checks; no torch or RDKit imports.

Validity means consistency with a declared main-group profile, not reaction
feasibility, a calculated ground state, or thermodynamic stability.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass, fields
from collections.abc import Mapping
import hashlib
import json
import numpy as np
from .ledger import V1_VALENCE_ELECTRONS, validate_be

VERSION = "synart_electronic_state_v1"
METALS = frozenset({3, 4, 11, 12, 19, 20})
STATES = {
    1: {0: (-1, 1), 1: (0,)}, 5: {2: (1,), 3: (0,), 4: (-1,)},
    6: {3: (-1, 1), 4: (0,)},
    7: {0: (-3,), 1: (-2,), 2: (-1,), 3: (0,), 4: (1,)},
    8: {0: (-2,), 1: (-1,), 2: (0,), 3: (1,)}, 9: {0: (-1,), 1: (0,)},
    14: {3: (-1, 1), 4: (0,), 5: (-1,), 6: (-2,)},
    15: {3: (0,), 4: (-1, 1), 5: (0,), 6: (-1,)},
    16: {0: (-2,), 1: (-1,), 2: (0,), 3: (-1, 1), 4: (0, 2), 5: (-1, 1), 6: (0,)},
    17: {0: (-1,), 1: (0,), 2: (1,), 3: (0,), 5: (0,), 7: (0,)},
    35: {0: (-1,), 1: (0,), 2: (1,), 3: (0,), 5: (0,)},
    53: {0: (-1,), 1: (0,), 2: (1,), 3: (0,), 4: (-1,), 5: (0,)},
    3: {0: (1,), 1: (0,)}, 11: {0: (1,), 1: (0,)}, 19: {0: (1,), 1: (0,)},
    4: {0: (2,), 1: (1,), 2: (0,)}, 12: {0: (2,), 1: (1,), 2: (0,)},
    20: {0: (2,), 1: (1,), 2: (0,)},
}

@dataclass(frozen=True)
class ElectronicConfig:
    mode: str = "off"
    max_variants: int = 128
    max_assignments: int = 128
    max_search_nodes: int = 20000
    max_alternatives: int = 4
    max_repairs_per_event: int = 2
    max_repair_events: int = 8
    allow_bond_templates: bool = True

    def __post_init__(self):
        if self.mode not in {"off", "audit", "enforce", "repair"}:
            raise ValueError("electronic.mode must be off, audit, enforce, or repair")
        for f in fields(self):
            if f.name.startswith("max_"):
                value = getattr(self, f.name)
                if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                    raise ValueError(f"electronic.{f.name} must be a positive integer")
        if not isinstance(self.allow_bond_templates, bool):
            raise ValueError("electronic.allow_bond_templates must be boolean")

    @classmethod
    def from_mapping(cls, mapping=None):
        if mapping is None:
            return cls()
        if isinstance(mapping, cls):
            return mapping
        if not isinstance(mapping, Mapping):
            raise TypeError("electronic configuration must be a mapping")
        unknown = set(mapping) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown electronic configuration keys: {sorted(unknown)}")
        return cls(**dict(mapping))

    def to_dict(self):
        return asdict(self)

def state_arrays(state):
    be = np.rint(validate_be(state["be"])).astype(np.int64)
    n, values = len(be), []
    for key in ("atomic_numbers", "atom_maps"):
        x = np.asarray(state[key])
        if x.shape != (n,) or x.dtype.kind not in "iu" or np.any(x <= 0):
            raise ValueError(f"{key} must be a positive integer vector of length N")
        values.append(x.astype(np.int64, copy=True))
    z, maps = values
    if len(np.unique(maps)) != n:
        raise ValueError("atom_maps must be unique")
    iso = np.asarray(state.get("isotopes", np.zeros(n, dtype=np.int64)))
    if iso.shape != (n,) or iso.dtype.kind not in "iu" or np.any(iso < 0):
        raise ValueError("isotopes must be a nonnegative integer vector of length N")
    return be, z, maps, iso.astype(np.int64, copy=True)

def bond_matrix(be):
    b = np.array(be, dtype=np.int64, copy=True)
    np.fill_diagonal(b, 0)
    return b

def components(bonds):
    unseen, result = set(range(len(bonds))), []
    while unseen:
        seed = min(unseen)
        unseen.remove(seed)
        group, pending = [seed], [seed]
        while pending:
            i = pending.pop()
            for j in map(int, np.flatnonzero(bonds[i])):
                if j in unseen:
                    unseen.remove(j)
                    group.append(j)
                    pending.append(j)
        result.append(sorted(group))
    return result

def formal_charges(be, z):
    return np.asarray([V1_VALENCE_ELECTRONS[int(e)] for e in z], dtype=np.int64) - be.sum(axis=1)

def allowed_charges(element, orders, neighbours):
    z, orders, neighbours = int(element), tuple(map(int, orders)), tuple(map(int, neighbours))
    if z not in STATES or any(v not in (1, 2, 3) for v in orders):
        return ()
    if z == 1 and (len(orders) > 1 or sum(orders) > 1 or any(v in METALS for v in neighbours)):
        return ()
    if z in (9, 17, 35, 53):
        # Halonium has two SINGLE bonds, not one double bond. Oxohalogens
        # are separate higher-valence exceptions, never a universal rule.
        if any(order > 1 and other != 8 for order, other in zip(orders, neighbours)):
            return ()
        if z == 9 and any(order > 1 for order in orders):
            return ()
        if sum(orders) == 2 and sorted(orders) != [1, 1]:
            return ()
    b, v = sum(orders), V1_VALENCE_ELECTRONS[z]
    return tuple(q for q in STATES[z].get(b, ()) if v-b-q >= 0 and (v-b-q) % 2 == 0)

def peroxide_edges(bonds, z):
    found = []
    for i in range(len(z)):
        if z[i] != 8:
            continue
        ni = list(map(int, np.flatnonzero(bonds[i])))
        for j in ni:
            if j <= i or z[j] != 8:
                continue
            nj = list(map(int, np.flatnonzero(bonds[j])))
            ai, aj = [x for x in ni if x != j], [x for x in nj if x != i]
            if (len(ai) == len(aj) == 1 and z[ai[0]] in (1, 6) and z[aj[0]] in (1, 6)
                    and bonds[i, ai[0]] == bonds[j, aj[0]] == 1):
                found.append((i, j))
    return found

def validate_state(state):
    out = {"version": VERSION, "valid": False, "issues": [], "warnings": [],
           "scope": "ordinary_main_group_symbolic_states_not_thermodynamic_feasibility",
           "atom_states": [], "components": []}
    try:
        be, z, maps, iso = state_arrays(state)
    except (KeyError, TypeError, ValueError) as exc:
        out["issues"].append({"code": "invalid_inventory_or_be", "message": str(exc)})
        return out
    unknown = sorted(set(map(int, z)) - V1_VALENCE_ELECTRONS.keys())
    if unknown:
        out["issues"].append({"code": "unsupported_elements", "scope": True, "elements": unknown})
        return out
    bonds, qs = bond_matrix(be), formal_charges(be, z)
    out.update(total_charge=int(qs.sum()), total_valence_electrons=int(be.sum()))
    for i, element in enumerate(z):
        adj = np.flatnonzero(bonds[i])
        orders, neighbours = bonds[i, adj].tolist(), z[adj].tolist()
        nonbonding = int(be[i, i])
        allowed = allowed_charges(element, orders, neighbours)
        out["atom_states"].append({"index": i, "atom_map": int(maps[i]), "atomic_number": int(element),
            "isotope": int(iso[i]), "formal_charge": int(qs[i]), "nonbonding_electrons": nonbonding,
            "bond_order_sum": int(sum(orders)), "bond_orders": orders,
            "neighbor_indices": adj.tolist(), "allowed_charges": list(allowed)})
        if nonbonding % 2:
            out["issues"].append({"code": "unsupported_unpaired_electrons", "scope": True,
                                  "atom_index": i, "atom_map": int(maps[i])})
        if int(qs[i]) not in allowed:
            out["issues"].append({"code": "local_electronic_state_not_allowed", "atom_index": i,
                                  "atom_map": int(maps[i])})
        if element == 1 and (any(v in METALS for v in neighbours)
                             or (len(neighbours) > 1 and neighbours.count(5) >= 2)):
            out["issues"].append({"code": "unsupported_multicenter_hydride", "scope": True, "atom_index": i})
        if element in (14, 15, 16, 17, 35, 53) and sum(orders) > 4:
            out["warnings"].append({"code": "hypervalent_state_not_energy_validated", "atom_index": i})
    for i, j in peroxide_edges(bonds, z):
        if bonds[i, j] != 1:
            out["issues"].append({"code": "ordinary_peroxide_requires_single_bond", "atoms": [i, j]})
    for group in components(bonds):
        info = {"atom_indices": group, "atom_maps": maps[group].tolist(),
                "charge": int(qs[group].sum()), "atomic_numbers": z[group].tolist()}
        out["components"].append(info)
        if len(group) == 2 and all(z[i] == 8 for i in group) and info["charge"] == 0:
            out["issues"].append({"code": "unsupported_dioxygen_spin_state", "scope": True, "atoms": group})
        if len(group) == 2 and all(z[i] == 35 for i in group) and info["charge"] == 0:
            i, j = group
            if bonds[i, j] != 1 or np.any(qs[group] != 0):
                out["issues"].append({"code": "neutral_dibromine_template_mismatch", "atoms": group})
        if len(group) == 3 and all(z[i] == 8 for i in group) and info["charge"] == 0:
            degrees = {i: int(np.count_nonzero(bonds[i])) for i in group}
            if sorted(degrees.values()) == [1, 1, 2]:
                c = next(i for i in group if degrees[i] == 2)
                ends = [i for i in group if i != c]
                if not (sorted(int(bonds[c, i]) for i in ends) == [1, 2] and qs[c] == 1
                        and all(qs[i] == (0 if bonds[c, i] == 2 else -1) for i in ends)):
                    out["issues"].append({"code": "neutral_ozone_template_mismatch", "atoms": group})
            else:
                out["issues"].append({"code": "unsupported_trioxygen_connectivity", "scope": True, "atoms": group})
    expected = state.get("total_charge")
    if expected is not None and (isinstance(expected, bool) or not isinstance(expected, (int, np.integer))
                                 or int(expected) != out["total_charge"]):
        out["issues"].append({"code": "declared_total_charge_mismatch"})
    out["valid"] = not out["issues"]
    return out

def resonance_summary(state):
    """Annotate whitelisted O-X-O equivalence without changing any state."""
    out = {"supported": False, "families": [], "state_changed": False,
           "scope": "representation_equivalence_only", "equivalence_key": None}
    if not validate_state(state)["valid"]:
        out["reason"] = "state_outside_validated_profile"
        return out
    be, z, maps, iso = state_arrays(state)
    norm, bonds, qs = be.copy(), bond_matrix(be), formal_charges(be, z)
    for c, element in enumerate(z):
        if element not in (6, 7, 8):
            continue
        ends = [int(i) for i in np.flatnonzero(bonds[c]) if z[i] == 8 and np.count_nonzero(bonds[i]) == 1]
        if len(ends) != 2 or sorted(int(bonds[c, i]) for i in ends) != [1, 2]:
            continue
        if any(qs[i] != (0 if bonds[c, i] == 2 else -1) for i in ends):
            continue
        family = None
        if element == 6 and qs[c] == 0 and bonds[c].sum() == 4:
            family = "carboxylate"
        elif element == 7 and qs[c] == 1 and bonds[c].sum() == 4:
            family = "nitro"
        elif element == 8 and qs[c] == 1 and np.count_nonzero(bonds[c]) == 2:
            family = "ozone"
        if family is None:
            continue
        for pos, i in enumerate(sorted(ends, key=lambda k: int(maps[k]))):
            order = 2 if pos == 0 else 1
            norm[c, i] = norm[i, c] = order
            norm[i, i] = 4 if order == 2 else 6
        out["families"].append({"name": family, "atom_maps": maps[[c] + ends].tolist()})
    if out["families"]:
        order = np.argsort(maps)
        payload = {"maps": maps[order].tolist(), "elements": z[order].tolist(), "isotopes": iso[order].tolist(),
                   "be": norm[np.ix_(order, order)].tolist(),
                   "stereo": np.asarray(state.get("atom_stereo", np.zeros(len(z), dtype=int)))[order].tolist()}
        out["supported"] = True
        out["equivalence_key"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    else:
        out["reason"] = "no_whitelisted_resonance_family"
    return out
