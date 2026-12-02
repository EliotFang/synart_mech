"""Read real Molden wavefunctions and reduce minimal-basis orbitals to features.

The archive contains the original AO coefficients, shell layout and primitives.
No Gaussian evaluation, overlap normalization, NBO analysis or physical orbital
localization is implied. Compact p vectors are contributions on individual atoms.
"""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np

BOHR_ANGSTROM = 0.529177210903


def _float(value: str) -> float:
    return float(value.replace("D", "E").replace("d", "e"))


def _sections(text: str) -> dict[str, tuple[str, list[str]]]:
    sections: dict[str, tuple[str, list[str]]] = {}
    current = None
    for line in text.splitlines():
        match = re.match(r"^\s*\[([^]]+)\](.*)$", line)
        if match:
            current = match.group(1).strip().lower()
            if current in sections:
                raise ValueError(f"Repeated Molden section: {current}")
            sections[current] = (match.group(2).strip(), [])
        elif current is not None:
            sections[current][1].append(line)
    return sections


def parse_molden(path: str | Path) -> dict[str, np.ndarray]:
    """Parse s/p/d/f/g shells, real coefficients, AU/Angs coordinates.

    Molden defaults are Cartesian 6D/10F/15G; [5D], [7F], [9G] (including
    combined [5D7F]) select spherical shells. Their coefficient order is kept
    exactly as written. d/f/g directions are intentionally not interpreted.
    Combined sp shells and multiple radial shells are retained in the archive;
    the compact reducer requires at most one s and one p shell per atom.
    """
    sections = _sections(Path(path).read_text(encoding="utf-8-sig"))
    if not {"atoms", "gto", "mo"}.issubset(sections):
        raise ValueError("Molden requires [Atoms], [GTO], and [MO]")
    units, atom_lines = sections["atoms"]
    unit = units.lower().strip("() ")
    if unit not in {"au", "angs"}:
        raise ValueError(f"Unknown Molden atom coordinate unit: {units!r}")
    atom_ids, numbers, coordinates = [], [], []
    for line in atom_lines:
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 6:
            raise ValueError(f"Malformed Molden atom line: {line!r}")
        atom_id, number = int(fields[1]), int(fields[2])
        if not 1 <= number <= 118:
            raise ValueError("Atomic number outside 1..118")
        atom_ids.append(atom_id)
        numbers.append(number)
        coordinates.append([_float(value) for value in fields[3:]])
    if not atom_ids or len(atom_ids) != len(set(atom_ids)):
        raise ValueError("Molden atom identifiers must be unique and nonempty")
    lookup = {value: i for i, value in enumerate(atom_ids)}
    xyz = np.asarray(coordinates, dtype=np.float64)
    if unit == "au":
        xyz *= BOHR_ANGSTROM

    counts = {"s": 1, "p": 3, "d": 6, "f": 10, "g": 15}
    explicit: dict[str, int] = {}
    for header in sections:
        if re.fullmatch(r"(?:\d+[dfg])+", header):
            for count, kind in re.findall(r"(\d+)([dfg])", header):
                value = int(count)
                allowed = {"d": {5, 6}, "f": {7, 10}, "g": {9, 15}}[kind]
                if value not in allowed or (kind in explicit and explicit[kind] != value):
                    raise ValueError(f"Invalid/conflicting angular convention [{header}]")
                explicit[kind] = value
                counts[kind] = value
    # The Molden specification's historical [5D] convention also means 7F
    # unless an explicit [10F] override is present.
    if counts["d"] == 5 and "f" not in explicit:
        counts["f"] = 7

    ao_atom, ao_shell, ao_kind = [], [], []
    shell_atom, shell_kind, shell_scale = [], [], []
    primitive_offset, exponents, contractions = [0], [], []
    lines = sections["gto"][1]
    atom, index = None, 0
    while index < len(lines):
        line = lines[index].strip()
        index += 1
        if not line:
            continue
        fields = line.split()
        if re.fullmatch(r"\d+", fields[0]):
            if len(fields) != 2 or _float(fields[1]) != 0:
                raise ValueError("Expected Molden atom GTO header 'id 0'")
            if int(fields[0]) not in lookup:
                raise ValueError("GTO references unknown atom")
            atom = lookup[int(fields[0])]
            continue
        kind = fields[0].lower()
        if atom is None or kind not in {*counts, "sp"} or len(fields) not in (2, 3):
            raise ValueError(f"Unsupported/malformed GTO shell: {line!r}")
        n_primitive = int(fields[1])
        scale = _float(fields[2]) if len(fields) == 3 else 1.0
        if n_primitive < 1 or scale <= 0:
            raise ValueError("Invalid primitive count or shell scale")
        primitive_rows = []
        for _ in range(n_primitive):
            if index >= len(lines):
                raise ValueError("Truncated primitive list")
            row = [_float(value) for value in lines[index].split()]
            index += 1
            if len(row) != (3 if kind == "sp" else 2) or row[0] <= 0:
                raise ValueError("Invalid primitive exponent/contraction")
            primitive_rows.append(row)
        for column, radial in enumerate(("s", "p") if kind == "sp" else (kind,), 1):
            shell = len(shell_atom)
            shell_atom.append(atom)
            shell_kind.append(radial)
            shell_scale.append(scale)
            for row in primitive_rows:
                exponents.append(row[0])
                contractions.append(row[column])
            primitive_offset.append(len(exponents))
            labels = ["s"] if radial == "s" else (["px", "py", "pz"] if radial == "p" else
                     [f"{radial}{i}" for i in range(counts[radial])])
            ao_atom.extend([atom] * len(labels))
            ao_shell.extend([shell] * len(labels))
            ao_kind.extend(labels)
    nao = len(ao_atom)
    if not nao or set(ao_atom) != set(range(len(atom_ids))):
        raise ValueError("Molden basis is missing for one or more atoms")

    records, current = [], None

    def finish():
        nonlocal current
        if current is None:
            return
        if not {"ene", "spin", "occup"}.issubset(current) or not current["coeff"]:
            raise ValueError("Incomplete MO metadata or empty coefficient list")
        records.append(current)
        current = None

    for line in sections["mo"][1]:
        line = line.strip()
        if not line:
            continue
        if "=" in line:
            key, value = (part.strip() for part in line.split("=", 1))
            key = key.lower()
            if current is not None and current["coeff"]:
                finish()
            if current is None:
                current = {"coeff": {}}
            if key not in {"sym", "ene", "spin", "occup"} or key in current:
                raise ValueError(f"Unknown or repeated MO metadata: {key}")
            current[key] = value
        else:
            fields = line.split()
            if current is None or len(fields) != 2:
                raise ValueError("MO coefficient has no header or is malformed")
            ao = int(fields[0]) - 1
            if not 0 <= ao < nao or ao in current["coeff"]:
                raise ValueError("Invalid or duplicate AO coefficient index")
            current["coeff"][ao] = _float(fields[1])
    finish()
    if not records:
        raise ValueError("No orbitals in Molden file")
    coeff = np.zeros((nao, len(records)), dtype=np.float64)
    energies, occupations, spins = [], [], []
    for mo, record in enumerate(records):
        for ao, value in record["coeff"].items():
            coeff[ao, mo] = value
        spin = record["spin"].lower()
        if spin not in {"alpha", "beta"}:
            raise ValueError(f"Unsupported MO spin label: {spin}")
        spins.append(spin)
        energies.append(_float(record["ene"]))
        occupations.append(_float(record["occup"]))
    arrays = {
        "atomic_numbers": np.asarray(numbers, dtype=np.int64),
        "coordinates_angstrom": xyz,
        "molden_atom_id": np.asarray(atom_ids, dtype=np.int64),
        "ao_atom_index": np.asarray(ao_atom, dtype=np.int64),
        "ao_shell_index": np.asarray(ao_shell, dtype=np.int64),
        "ao_kind": np.asarray(ao_kind, dtype="U4"),
        "shell_atom_index": np.asarray(shell_atom, dtype=np.int64),
        "shell_kind": np.asarray(shell_kind, dtype="U1"),
        "shell_scale_raw": np.asarray(shell_scale),
        "shell_primitive_offsets": np.asarray(primitive_offset, dtype=np.int64),
        "primitive_exponent_raw": np.asarray(exponents),
        "primitive_contraction_raw": np.asarray(contractions),
        "mo_coefficients": coeff,
        "mo_energy_hartree": np.asarray(energies),
        "mo_occupation": np.asarray(occupations),
        "mo_spin": np.asarray(spins, dtype="U5"),
        "angular_component_counts_spdfg": np.asarray([counts[key] for key in "spdfg"]),
    }
    for name, value in arrays.items():
        if np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all():
            raise ValueError(f"Nonfinite Molden data: {name}")
    if np.any((arrays["mo_occupation"] < -1e-7) | (arrays["mo_occupation"] > 2 + 1e-7)):
        raise ValueError("Invalid MO occupation")
    return arrays


def compact_orbitals(arrays: dict[str, np.ndarray], frames: np.ndarray,
                     frame_quality: np.ndarray, occupied: int = 8, virtual: int = 8
                     ) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return atom x (occupied+virtual) x 8 features and validity masks.

    Native GFN2's restricted real orbitals are supported; alpha/beta unrestricted
    output fails because this fixed input schema has no spin channel. Occupations
    >= 1 select the occupied window; < 1 select the virtual window. Padding has
    an explicit mask. Degenerate MOs can mix even after fixing whole-MO signs.
    Local p coefficients are zero when no full geometry-defined frame exists;
    frame-quality and p-basis flags remain available to the dataset/model.
    """
    if occupied < 0 or virtual < 0 or occupied + virtual < 1:
        raise ValueError("Require at least one selected occupied/virtual orbital")
    if np.any(arrays["mo_spin"] != "alpha"):
        raise ValueError("Compact schema supports restricted alpha-only Molden, not alpha/beta channels")
    n_atoms = len(arrays["atomic_numbers"])
    frames = np.asarray(frames, dtype=float)
    quality = np.asarray(frame_quality)
    if frames.shape != (n_atoms, 3, 3) or quality.shape != (n_atoms,):
        raise ValueError("Invalid atom frames")
    if not np.allclose(np.einsum("aji,ajk->aik", frames, frames), np.eye(3), atol=1e-7):
        raise ValueError("Frames must be orthonormal")
    for atom in range(n_atoms):
        for kind in ("s", "p"):
            if np.count_nonzero((arrays["shell_atom_index"] == atom) & (arrays["shell_kind"] == kind)) > 1:
                raise ValueError("Compact schema cannot combine multiple radial s/p shells; raw Molden remains preserved")
    energy, occupation = arrays["mo_energy_hartree"], arrays["mo_occupation"]
    occ = np.flatnonzero(occupation >= 1.0)
    virt = np.flatnonzero(occupation < 1.0)
    occ = occ[np.argsort(energy[occ], kind="stable")][-occupied:] if occupied else np.empty(0, int)
    virt = virt[np.argsort(energy[virt], kind="stable")][:virtual] if virtual else np.empty(0, int)
    selected = np.concatenate((occ, virt))
    slots = np.concatenate((np.arange(occupied - len(occ), occupied),
                            np.arange(occupied, occupied + len(virt))))
    features = np.zeros((n_atoms, occupied + virtual, 8), dtype=np.float32)
    mask = np.zeros((n_atoms, occupied + virtual), dtype=bool)
    local = np.zeros((n_atoms, len(selected), 4), dtype=np.float64)
    other = np.zeros((n_atoms, len(selected)), dtype=np.float64)
    p_present = np.zeros(n_atoms, dtype=bool)
    coefficients = arrays["mo_coefficients"][:, selected]
    for atom in range(n_atoms):
        ao_ids = np.flatnonzero(arrays["ao_atom_index"] == atom)
        for ao in ao_ids:
            kind = arrays["ao_kind"][ao]
            if kind in ("s", "px", "py", "pz"):
                local[atom, :, ("s", "px", "py", "pz").index(kind)] = coefficients[ao]
                if kind != "s":
                    p_present[atom] = True
            else:
                other[atom] += coefficients[ao] ** 2
        # Row-vector convention: local vector = global row vector @ frame.
        local[atom, :, 1:] = local[atom, :, 1:] @ frames[atom]
        if quality[atom] < 2:
            # A global-axis fallback must not become a learned physical direction.
            local[atom, :, 1:] = 0.0
    phases = np.ones(len(selected), dtype=np.float64)
    for mo in range(len(selected)):
        flat = local[:, mo, :].ravel()
        pivot = int(np.argmax(np.abs(flat)))
        if abs(flat[pivot]) > 1e-12:
            phases[mo] = 1.0 if flat[pivot] >= 0 else -1.0
        local[:, mo] *= phases[mo]
    for j, slot in enumerate(slots):
        features[:, slot, :4] = local[:, j]
        features[:, slot, 4] = energy[selected[j]]
        features[:, slot, 5] = occupation[selected[j]] / 2.0
        features[:, slot, 6] = np.sqrt(other[:, j])
        features[:, slot, 7] = p_present
        mask[:, slot] = True
    metadata = {
        "selected_mo_indices_zero_based": selected.tolist(),
        "selected_slots_zero_based": slots.tolist(),
        "whole_mo_phase": phases.tolist(),
        "occupation_sum": float(occupation.sum()),
        "missing_direction_atoms": np.flatnonzero(quality < 2).tolist(),
        "phase_rule": "Largest absolute local s/p coefficient over all atoms positive; one sign per MO",
        "orbital_semantics": "Canonical MO atom-local coefficients; not NBO, localized orbitals, populations or n-to-sigma-star energies",
        "other_l_semantics": "Euclidean coefficient norm, not normalized population; angular information omitted",
        "normalization": "AO overlap normalization not recomputed; original Molden basis and coefficients retained",
        "limitation": "Finite frontier window can omit relevant orbitals; degenerate MOs can mix; local axes can change at geometric ties",
    }
    return features, mask, metadata
