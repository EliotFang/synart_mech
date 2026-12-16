"""Bounded, source-only electronic-state suggestions, never model predictions.

Heavy-atom adjacency and atom identity are fixed. Only existing overbonded-H
edges and three explicitly scoped bond-order templates may change. RDKit is
an optional dependency imported only by the SMILES adapter.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from itertools import product
import numpy as np

from .ledger import V1_VALENCE_ELECTRONS
from .electronic_state import (ElectronicConfig, allowed_charges, bond_matrix,
    components, formal_charges, peroxide_edges, resonance_summary,
    state_arrays, validate_state)


def _changes(before, after, maps):
    return [{"i": int(i), "j": int(j), "map_i": int(maps[i]), "map_j": int(maps[j]),
             "before": int(before[i, j]), "after": int(after[i, j])}
            for i, j in zip(*np.triu_indices(len(before))) if before[i, j] != after[i, j]]


def _variants(be, z, qs, allow_templates):
    """Yield complete adjacency/order choices; iteration is bounded by caller."""
    base = bond_matrix(be)
    choices = []
    for i, element in enumerate(z):
        neighbours = list(map(int, np.flatnonzero(base[i])))
        if element == 1 and (len(neighbours) > 1 or any(base[i, j] != 1 for j in neighbours)):
            choices.append([[(i, j, int(j == keep)) for j in neighbours] for keep in neighbours])
    if allow_templates:
        for group in components(base):
            if int(qs[group].sum()) != 0:
                continue
            if len(group) == 2 and all(z[i] == 35 for i in group):
                i, j = group
                if base[i, j] != 1:
                    choices.append([[(i, j, 1)]])
            if len(group) == 3 and all(z[i] == 8 for i in group):
                degrees = {i: np.count_nonzero(base[i]) for i in group}
                if sorted(degrees.values()) == [1, 1, 2]:
                    c = next(i for i in group if degrees[i] == 2)
                    ends = [i for i in group if i != c]
                    if sorted(int(base[c, i]) for i in ends) != [1, 2]:
                        choices.append([[(c, ends[0], 1), (c, ends[1], 2)],
                                        [(c, ends[0], 2), (c, ends[1], 1)]])
        for i, j in peroxide_edges(base, z):
            if base[i, j] != 1:
                choices.append([[(i, j, 1)]])
    for selected in product(*choices):
        bonds, touched, conflicts = base.copy(), set(), {}
        for changes in selected:
            for i, j, order in changes:
                edge = tuple(sorted((i, j)))
                if edge in conflicts and conflicts[edge] != order:
                    break
                conflicts[edge] = order
            else:
                continue
            break
        else:
            for (i, j), order in conflicts.items():
                bonds[i, j] = bonds[j, i] = order
                touched.update((i, j))
            yield bonds, touched
            continue
        # Count contradictory H-H ownership combinations against the same
        # variant budget; do not scan an unbounded Cartesian product silently.
        yield None, set()


def repair_state(state, *, source_state=None, config=None):
    """Suggest states without mutation; ambiguity/budget exhaustion is explicit.

No source reaction labels or target state are accepted. Source inventory/Q,
when supplied, is a conservation check, not a desired product structure.
"""
    cfg = ElectronicConfig.from_mapping(config)
    result = {"status": "disabled", "candidates": [], "diagnostics": {}}
    if cfg.mode != "repair":
        return result
    report = validate_state(state)
    diag = result["diagnostics"]
    diag.update(validation=report, search_nodes=0, variants_considered=0,
                solutions_found=0, electron_conservation=True,
                heavy_adjacency_fixed=True, candidate_scores_are_not_model_probabilities=True)
    if any(issue["code"] == "unsupported_elements" for issue in report["issues"]):
        result["status"] = "unsupported"
        return result
    try:
        be, z, maps, iso = state_arrays(state)
        qs = formal_charges(be, z)
        if source_state is not None:
            src_be, src_z, src_maps, src_iso = state_arrays(source_state)
            inventory = {int(m): (int(e), int(t)) for m, e, t in zip(maps, z, iso)}
            source_inventory = {int(m): (int(e), int(t)) for m, e, t in zip(src_maps, src_z, src_iso)}
            if inventory != source_inventory:
                raise ValueError("source atom-map/element/isotope inventory mismatch")
            if int(src_be.sum()) != int(be.sum()):
                raise ValueError("source total charge/electron inventory mismatch")
    except (KeyError, TypeError, ValueError) as exc:
        result["status"] = "input_error"
        diag["error"] = str(exc)
        if "atom-map" in str(exc):
            diag["reason"] = "source_candidate_atom_map_mismatch"
        return result
    if report["valid"]:
        result["status"] = "valid"
        return result
    if any(issue.get("scope") for issue in report["issues"]):
        result["status"] = "unsupported"
        return result
    if any(issue["code"] in {"invalid_inventory_or_be", "declared_total_charge_mismatch"}
           for issue in report["issues"]):
        result["status"] = "input_error"
        return result
    base = bond_matrix(be)
    touched = set()
    for issue in report["issues"]:
        if "atom_index" in issue:
            touched.add(issue["atom_index"])
        touched.update(issue.get("atoms", []))
    touched.update(j for i in list(touched) for j in map(int, np.flatnonzero(base[i])))
    frozen_ions = {i for i in range(len(z)) if not np.any(base[i])
                   and int(qs[i]) in allowed_charges(z[i], [], [])}
    target_charge = int(qs.sum())
    solutions, exhausted = {}, False
    nodes = 0
    for variant_no, (bonds, changed_atoms) in enumerate(_variants(be, z, qs, cfg.allow_bond_templates)):
        if variant_no >= cfg.max_variants:
            exhausted = True
            break
        diag["variants_considered"] += 1
        if bonds is None:
            continue
        local = touched | changed_atoms
        options = []
        for i in range(len(z)):
            adj = np.flatnonzero(bonds[i])
            valid = allowed_charges(z[i], bonds[i, adj], z[adj])
            if i in frozen_ions or i not in local:
                valid = (int(qs[i]),) if int(qs[i]) in valid else ()
            options.append(valid)
        if any(not values for values in options):
            continue
        # Suffix reachable charge sums prune impossible assignments exactly.
        suffix = [set() for _ in range(len(z) + 1)]
        suffix[-1] = {0}
        for i in range(len(z)-1, -1, -1):
            suffix[i] = {q+s for q in options[i] for s in suffix[i+1]}
        assignments, chosen = 0, [0] * len(z)

        def visit(i, subtotal):
            nonlocal assignments, nodes, exhausted
            if target_charge-subtotal not in suffix[i]:
                return
            if nodes >= cfg.max_search_nodes:
                exhausted = True
                return
            nodes += 1
            if i == len(z):
                if assignments >= cfg.max_assignments:
                    exhausted = True
                    return
                assignments += 1
                new_be = bonds.copy()
                for k, q in enumerate(chosen):
                    new_be[k, k] = V1_VALENCE_ELECTRONS[int(z[k])] - int(bonds[k].sum()) - q
                if int(new_be.sum()) != int(be.sum()):
                    return
                updated = deepcopy(state)
                updated["be"] = new_be.astype(np.float32)
                validation = validate_state(updated)
                if not validation["valid"]:
                    return
                key = new_be.tobytes()
                if key not in solutions:
                    changes = _changes(be, new_be, maps)
                    updated["electronic_repair"] = {"kind": "repair", "requires_feature_refresh": True,
                        "not_a_model_prediction": True, "parent_be_retained_by_caller": True}
                    # Geometry cache identity and derived stereo labels belong to
                    # the old state, even when coordinates themselves are retained.
                    updated.pop("geometry_id", None)
                    if "atom_stereo" in updated:
                        updated["atom_stereo"] = np.zeros_like(np.asarray(updated["atom_stereo"]))
                    updated["stereo_resolution"] = "unknown_after_electronic_repair"
                    item = {"state": updated, "changes": changes, "kind": "repair",
                            "validation": validation, "resonance": resonance_summary(updated)}
                    item["cost"] = int(sum(abs(c["after"]-c["before"]) for c in changes))
                    solutions[key] = item
                return
            for q in options[i]:
                chosen[i] = q
                visit(i+1, subtotal+q)
                if exhausted:
                    return

        visit(0, 0)
        if exhausted:
            break
    diag.update(search_nodes=nodes, search_nodes_examined=nodes, search_truncated=exhausted,
                solutions_found=len(solutions), search_complete=not exhausted)
    ranked = sorted(solutions.values(), key=lambda item: (item["cost"], item["state"]["be"].tobytes()))
    limit = min(cfg.max_alternatives, cfg.max_repairs_per_event)
    result["candidates"] = ranked[:limit]
    diag["alternatives_truncated"] = len(ranked) > limit
    result["status"] = ("budget_exceeded" if exhausted else "repaired_unique" if len(ranked) == 1
                        else "ambiguous" if ranked else "no_solution")
    return result


def _parse_smiles(smiles, *, allow_invalid=True):
    from rdkit import Chem
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("SMILES must be a nonempty string")
    params = Chem.SmilesParserParams()
    params.removeHs = False
    mol = Chem.MolFromSmiles(smiles, params)
    if mol is None:
        if not allow_invalid:
            raise ValueError("source SMILES did not pass ordinary RDKit sanitization")
        # Unsanitized parsing is narrowly allowed for explicit invalid-valence
        # states such as O=O=O. It must not guess missing H or aromaticity.
        params.sanitize = False
        mol = Chem.MolFromSmiles(smiles, params)
        if mol is None:
            raise ValueError("SMILES parsing failed")
        mol.UpdatePropertyCache(strict=False)
        if any(a.GetIsAromatic() or a.GetNumExplicitHs() or a.GetNumImplicitHs()
               for a in mol.GetAtoms()):
            raise ValueError("invalid-valence input with non-node H/aromaticity is unsupported")
    else:
        if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
            raise NotImplementedError("explicit open-shell/radical input is unsupported")
        # Expand only H already declared/implied by the input, once before edits.
        mol = Chem.AddHs(mol)
        Chem.Kekulize(mol, clearAromaticFlags=True)
    for a in mol.GetAtoms():
        a.SetNoImplicit(True)
    return mol


def _mol_state(mol):
    n = mol.GetNumAtoms()
    z = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int64)
    unknown = set(map(int, z)) - V1_VALENCE_ELECTRONS.keys()
    if unknown:
        raise NotImplementedError(f"unsupported elements: {sorted(unknown)}")
    original_maps = [a.GetAtomMapNum() for a in mol.GetAtoms()]
    present = [m for m in original_maps if m > 0]
    if len(set(present)) != len(present):
        raise ValueError("duplicate nonzero atom-map numbers")
    full_maps = all(original_maps)
    maps = original_maps if full_maps else list(range(1, n+1))
    be = np.zeros((n, n), dtype=np.int64)
    for bond in mol.GetBonds():
        order = bond.GetBondTypeAsDouble()
        if order not in (1, 2, 3):
            raise NotImplementedError("only integer covalent single/double/triple bonds are supported")
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        be[i, j] = be[j, i] = int(order)
    for atom in mol.GetAtoms():
        i = atom.GetIdx()
        be[i, i] = V1_VALENCE_ELECTRONS[int(z[i])] - atom.GetFormalCharge() - int(be[i].sum())
    return {"be": be, "atomic_numbers": z, "atom_maps": np.array(maps, dtype=np.int64),
            "isotopes": np.array([a.GetIsotope() for a in mol.GetAtoms()], dtype=np.int64)}, original_maps


def _json_state(state, original_maps):
    be, z, maps, iso = state_arrays(state)
    # Store the same ledger without O(N^2) zero padding in every alternative.
    # This is diagnostic JSON only; training NPZ/JSONL schemas are unchanged.
    return {"schema": "synart_sparse_electronic_state_v1", "atomic_numbers": z.tolist(), "isotopes": iso.tolist(),
            "nonbonding_electrons": np.diag(be).tolist(),
            "bonds": [[int(i), int(j), int(be[i, j])]
                      for i, j in zip(*np.where(np.triu(be, 1) != 0))],
            "original_atom_maps": list(map(int, original_maps)),
            "candidate_atom_indices": list(range(len(z))),
            "internal_atom_maps": maps.tolist(),
            "internal_maps_are_source_identity": bool(all(original_maps)),
            "formal_charges": formal_charges(be, z).tolist()}


def _export_smiles(mol, state):
    """RDKit must not silently change the requested electronic bookkeeping."""
    from rdkit import Chem
    be, z, maps, iso = state_arrays(state)
    bonds, qs = bond_matrix(be), formal_charges(be, z)
    rw = Chem.RWMol(mol)
    changed_atoms = set()
    kinds = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
    for i in range(len(z)):
        a = rw.GetAtomWithIdx(i)
        a.SetFormalCharge(int(qs[i]))
        a.SetNumRadicalElectrons(0)
        a.SetNoImplicit(True)
        a.SetNumExplicitHs(0)
        for j in range(i+1, len(z)):
            old = rw.GetBondBetweenAtoms(i, j)
            order = int(bonds[i, j])
            if old is not None and int(old.GetBondTypeAsDouble()) != order:
                rw.RemoveBond(i, j)
                old = None
                changed_atoms.update((i, j))
            if old is None and order:
                rw.AddBond(i, j, kinds[order])
                changed_atoms.update((i, j))
    for i in changed_atoms:
        a = rw.GetAtomWithIdx(i)
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        for bond in a.GetBonds():
            bond.SetStereo(Chem.BondStereo.STEREONONE)
            bond.SetBondDir(Chem.BondDir.NONE)
    result = rw.GetMol()
    Chem.SanitizeMol(result)
    if any(a.GetNumRadicalElectrons() for a in result.GetAtoms()):
        raise ValueError("sanitization created an open-shell state")
    if [a.GetFormalCharge() for a in result.GetAtoms()] != qs.tolist():
        raise ValueError("sanitization changed requested formal charges")
    # Aromatic bonds may use a different Kekule representative on re-read.
    # All other bond orders and every heavy/H adjacency must round-trip exactly.
    aromatic = {(min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
                for b in result.GetBonds() if b.GetIsAromatic()}
    check = Chem.Mol(result)
    Chem.Kekulize(check, clearAromaticFlags=True)
    reread, _ = _mol_state(check)
    rbe = reread["be"]
    if not np.array_equal(bond_matrix(rbe) > 0, bonds > 0):
        raise ValueError("sanitization changed atom adjacency")
    for i, j in zip(*np.triu_indices(len(z), 1)):
        if (int(i), int(j)) not in aromatic and rbe[i, j] != be[i, j]:
            raise ValueError("sanitization changed a non-aromatic bond order")
    if not np.array_equal(np.diag(rbe), np.diag(be)):
        raise ValueError("sanitization changed nonbonding-electron counts")
    original_maps = [a.GetAtomMapNum() for a in result.GetAtoms()]
    for i, atom in enumerate(result.GetAtoms()):
        atom.SetAtomMapNum(i+1)
    tagged = Chem.MolToSmiles(result, isomericSmiles=True, allHsExplicit=True)
    params = Chem.SmilesParserParams()
    params.removeHs = False
    recovered = Chem.MolFromSmiles(tagged, params)
    if recovered is None:
        raise ValueError("exported SMILES did not parse")
    recovered = Chem.RenumberAtoms(recovered, sorted(range(len(z)), key=lambda k: recovered.GetAtomWithIdx(k).GetAtomMapNum()))
    if [a.GetAtomicNum() for a in recovered.GetAtoms()] != z.tolist() or [a.GetIsotope() for a in recovered.GetAtoms()] != iso.tolist():
        raise ValueError("SMILES round trip changed atom identity")
    if [a.GetFormalCharge() for a in recovered.GetAtoms()] != qs.tolist():
        raise ValueError("SMILES round trip changed charges")
    for i, atom in enumerate(result.GetAtoms()):
        atom.SetAtomMapNum(original_maps[i])
    return Chem.MolToSmiles(result, isomericSmiles=True, allHsExplicit=True)


def _protonation(mol, state, original_maps, limit=16):
    be, z, maps, iso = state_arrays(state)
    bonds, qs = bond_matrix(be), formal_charges(be, z)
    out = []
    for h in range(len(z)):
        if z[h] != 1 or qs[h] != 1 or np.any(bonds[h]):
            continue
        for a in range(len(z)):
            if a == h or be[a, a] < 2 or not (z[a] in (7, 8, 15, 16) or (qs[a] < 0 and z[a] in (6, 9, 17, 35, 53))):
                continue
            candidate = deepcopy(state)
            new_be = be.copy()
            new_be[h, a] = new_be[a, h] = 1
            new_be[a, a] -= 2
            candidate["be"] = new_be
            if not validate_state(candidate)["valid"]:
                continue
            try:
                smiles = _export_smiles(mol, candidate)
            except Exception:
                continue
            out.append({"smiles": smiles, "accepted": False, "kind": "protonation_suggestion",
                        "reason": "alternative_protonation_not_an_inferred_mechanism",
                        "changes": _changes(be, new_be, maps),
                        "electronic_state": _json_state(candidate, original_maps)})
            if len(out) >= limit:
                return out
    return out


def repair_candidate(smiles, source_smiles=None, max_variants=128, max_assignments=128,
                     max_search_nodes=20000, max_alternatives=4,
                     suggest_protonation=True, bond_templates=True):
    """JSON-safe offline adapter. Only a fully enumerated unique repair selects.

Valid input is returned verbatim. Protonation suggestions are separate chemical
alternatives and never silently replace the candidate or affect its rank.
"""
    result = {"status": "input_error", "selected_smiles": None, "alternatives": [],
              "diagnostics": {}, "protonation_suggestions": []}
    try:
        cfg = ElectronicConfig(mode="repair", max_variants=max_variants, max_assignments=max_assignments,
            max_search_nodes=max_search_nodes, max_alternatives=max_alternatives,
            max_repairs_per_event=max_alternatives, allow_bond_templates=bond_templates)
        mol = _parse_smiles(smiles)
        state, original_maps = _mol_state(mol)
        source_state = None
        partial_identity_checked = 0
        if source_smiles is not None:
            source_mol = _parse_smiles(source_smiles, allow_invalid=False)
            source_state, source_maps = _mol_state(source_mol)
            inventory = lambda s: Counter(zip(map(int, s["atomic_numbers"]), map(int, s["isotopes"])))
            if inventory(state) != inventory(source_state):
                raise ValueError("source element/isotope inventory mismatch")
            if int(state["be"].sum()) != int(source_state["be"].sum()):
                raise ValueError("source total charge/electron inventory mismatch")
            candidate_identity = {m: (int(z), int(iso)) for m, z, iso in
                zip(original_maps, state["atomic_numbers"], state["isotopes"]) if m}
            source_identity = {m: (int(z), int(iso)) for m, z, iso in
                zip(source_maps, source_state["atomic_numbers"], source_state["isotopes"]) if m}
            shared_maps = candidate_identity.keys() & source_identity.keys()
            if any(candidate_identity[m] != source_identity[m] for m in shared_maps):
                raise ValueError("source atom-map/element/isotope inventory mismatch")
            partial_identity_checked = len(shared_maps)
            if not (all(original_maps) and all(source_maps)):
                source_state = None
        repaired = repair_state(state, source_state=source_state, config=cfg)
        result.update(status=repaired["status"], diagnostics=repaired["diagnostics"])
        result["diagnostics"]["mapping_identity_checked"] = source_state is not None
        result["diagnostics"]["shared_mapped_atoms_checked"] = partial_identity_checked
        result["diagnostics"]["stereo_reassigned"] = False
        accepted_state = None
        if repaired["status"] == "valid":
            result["selected_smiles"] = smiles
            accepted_state = state
        for item in repaired["candidates"]:
            try:
                exported = _export_smiles(mol, item["state"])
            except Exception as exc:
                result["diagnostics"].setdefault("export_errors", []).append(str(exc))
                continue
            result["alternatives"].append({"smiles": exported, "changes": item["changes"],
                "kind": "repair", "cost": item["cost"], "resonance": item["resonance"],
                "electronic_state": _json_state(item["state"], original_maps)})
            if repaired["status"] == "repaired_unique":
                result["selected_smiles"] = exported
                accepted_state = item["state"]
        if repaired["status"] == "repaired_unique" and result["selected_smiles"] is None:
            result["status"] = "no_solution"
        if accepted_state is not None:
            result["selected_electronic_state"] = _json_state(accepted_state, original_maps)
            result["resonance"] = resonance_summary(accepted_state)
            if suggest_protonation:
                result["protonation_suggestions"] = _protonation(mol, accepted_state, original_maps)
    except NotImplementedError as exc:
        result["status"] = "unsupported"
        result["diagnostics"]["error"] = str(exc)
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        result["status"] = "input_error"
        result["diagnostics"]["error"] = str(exc)
        if "atom-map" in str(exc):
            result["diagnostics"]["reason"] = "source_candidate_atom_map_mismatch"
    return result
