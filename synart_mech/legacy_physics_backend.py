"""Portable external-state bridge to the user's existing CPU physics code.

This module imports no neural network. Only the explicitly selected physics
package is loaded, under an isolated name to avoid ``synart_mech`` collisions.
V1 supports closed-shell states with unknown atom stereochemistry. It rejects
known stereo and nonidentical Kekule round-trips rather than altering labels.
"""
from __future__ import annotations

import argparse
from dataclasses import fields
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import types
import uuid

import numpy as np

from .data import load_state
from .ledger import be_to_rdkit, state_key, validate_be


PHYSICS_FILES = ("features.py", "chemistry.py", "molden.py", "sterics.py")


class PhysicsBridgeError(ValueError):
    """Unsupported state or unverifiable backend result; never a fabricated feature."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_backend_root(backend_root=None) -> Path:
    root = (Path(backend_root).expanduser() if backend_root is not None
            else Path(__file__).resolve().parents[1] / "physics_backend")
    for candidate in (root, root / "synart_mech", root / "physics_backend"):
        if all((candidate / name).is_file() for name in PHYSICS_FILES):
            return candidate.resolve()
    raise PhysicsBridgeError("Backend root must contain the four physics files directly, "
                             "or inside synart_mech/ or physics_backend/")


def load_backend(backend_root=None):
    """Return (features_module, chemistry_module, path), without package __init__."""
    root = resolve_backend_root(backend_root)
    alias = "_synart_cpu_physics_" + hashlib.sha256(str(root).encode()).hexdigest()[:16]
    if alias not in sys.modules:
        package = types.ModuleType(alias)
        package.__path__ = [str(root)]
        package.__package__ = alias
        sys.modules[alias] = package
    features = importlib.import_module(alias + ".features")
    chemistry = importlib.import_module(alias + ".chemistry")
    return features, chemistry, root


def _normalize_state(raw: dict) -> dict[str, np.ndarray]:
    if not isinstance(raw, dict):
        raise PhysicsBridgeError("Input state must be a JSON object")
    try:
        state = {key: np.asarray(raw[key]) for key in ("be", "atomic_numbers", "atom_maps")}
    except KeyError as error:
        raise PhysicsBridgeError(f"Missing state field {error}") from error
    n = len(validate_be(state["be"]))
    state["atom_stereo"] = np.asarray(raw.get("atom_stereo", np.zeros(n, dtype=np.int64)))
    # Validates the mapped inventory and integer stereo vector; no relabelling.
    state_key(state["be"], state["atomic_numbers"], state["atom_maps"], state["atom_stereo"])
    if np.any(state["atom_stereo"] != 0):
        raise PhysicsBridgeError("Known/marked atom stereochemistry is not supported by this V1 "
                                 "bridge. Supply a backend that restores and verifies it; do not clear labels.")
    return state


def align_and_verify(state: dict, arrays: dict) -> dict[str, np.ndarray]:
    """Reorder every atom axis, then compare rather than overwrite chemistry."""
    n = len(state["atom_maps"])
    maps = np.asarray(arrays["atom_maps"])
    if maps.shape != (n,) or maps.dtype.kind not in "iu" or len(np.unique(maps)) != n:
        raise PhysicsBridgeError("Backend atom-map inventory is invalid")
    positions = {int(value): i for i, value in enumerate(maps)}
    if set(positions) != set(map(int, state["atom_maps"])):
        raise PhysicsBridgeError("Backend changed the atom-map inventory")
    order = np.asarray([positions[int(value)] for value in state["atom_maps"]])
    aligned = {}
    for name, value in arrays.items():
        value = np.asarray(value)
        if name == "be":
            if value.shape != (n, n):
                raise PhysicsBridgeError("Backend BE shape does not match inventory")
            aligned[name] = value[np.ix_(order, order)].copy()
        elif value.ndim and value.shape[0] == n:
            aligned[name] = value[order].copy()
        else:
            aligned[name] = value.copy()
    for name in ("be", "atomic_numbers", "atom_maps", "atom_stereo"):
        if name not in aligned or not np.array_equal(state[name], aligned[name]):
            detail = " (including equivalent but different Kekule assignments)" if name == "be" else ""
            raise PhysicsBridgeError(f"Backend round-trip/result changed {name}{detail}; refusing to overwrite it")
    return aligned


def mapped_smiles_for_state(state: dict, chemistry) -> str:
    """Reconstruct explicit mapped atoms and check the backend's own parser."""
    from rdkit import Chem
    mol = be_to_rdkit(state["be"], state["atomic_numbers"], state["atom_maps"])
    smiles = Chem.MolToSmiles(mol, canonical=False, isomericSmiles=True,
                              kekuleSmiles=True, allHsExplicit=True)
    # Do this before any expensive quantum calculation. Sanitization and
    # aromaticity perception can pick another Kekule matrix; V1 rejects it.
    align_and_verify(state, chemistry.smiles_to_be(smiles))
    return smiles


def _atomic_npz(path: Path, arrays: dict) -> None:
    temp = path.with_name(".bridge-" + uuid.uuid4().hex + ".tmp")
    try:
        with temp.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _atomic_json(path: Path, value: dict) -> None:
    temp = path.with_name(".bridge-" + uuid.uuid4().hex + ".tmp")
    try:
        temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def load_bridge_features(state, path, *, backend_hashes=None):
    """Read a committed built-in bridge result, refusing stale/corrupt caches.

    The backend's raw NPZ checksum cannot equal the aligned output checksum;
    validate the wrapper's output checksum and retain raw provenance separately.
    External backends do not use this contract unless explicitly selected.
    """
    path = Path(path)
    try:
        metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if not isinstance(metadata, dict) or metadata.get("bridge") != "synart_mech_existing_physics_v1":
            raise ValueError("Missing built-in bridge commit marker")
        if metadata.get("output_npz_sha256") != _sha256(path):
            raise ValueError("Bridge NPZ checksum does not match its commit marker")
        requested = state_key(state["be"], state["atomic_numbers"], state["atom_maps"], state["atom_stereo"])
        if metadata.get("requested_state_key") != requested:
            raise ValueError("Bridge commit marker belongs to a different state")
        if backend_hashes is not None and metadata.get("backend_source_sha256") != backend_hashes:
            raise ValueError("Bridge backend provenance does not match physics settings")
        raw = metadata.get("backend_metadata")
        if (not isinstance(raw, dict) or raw.get("status") != "complete"
                or raw.get("has_masked_failures") or raw.get("failures")):
            raise ValueError("Bridge contains incomplete or masked quantum features")
        fragments = raw.get("fragments")
        if (not isinstance(fragments, list) or not fragments
                or any(not isinstance(item, dict) or item.get("status") != "complete" for item in fragments)):
            raise ValueError("Bridge does not confirm complete quantum features for every fragment")
        arrays = load_state(path)
        # Exact requested order matters to the neural decoder and external BE.
        for name in ("be", "atomic_numbers", "atom_maps", "atom_stereo"):
            if not np.array_equal(state[name], arrays[name]):
                raise ValueError(f"Bridge output changed requested {name}")
        return arrays
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise PhysicsBridgeError(f"Unverified built-in feature cache: {error}") from error


def generate_features(raw_state, output, *, backend_root=None, settings=None,
                      cache_dir=None, xtb_executable=None) -> Path:
    """Compute through existing build_state, verify and export aligned NPZ.

    Returns output path; an adjacent .json records provenance. The caller's
    experimental temperature is not used as xTB electronic smearing temperature.
    """
    state = _normalize_state(raw_state)
    features, chemistry, root = load_backend(backend_root)
    smiles = mapped_smiles_for_state(state, chemistry)
    values = dict(settings or {})
    allowed = {item.name for item in fields(features.FeatureConfig)}
    unknown = set(values) - allowed
    if unknown:
        raise PhysicsBridgeError(f"Unknown physics settings: {sorted(unknown)}")
    values["xtb_executable"] = xtb_executable or values.get("xtb_executable") or os.environ.get("XTB_EXECUTABLE", "xtb")
    # Successful raw wavefunctions need not remain on disk. Older physics
    # releases lack this option; avoid sending an unsupported dataclass field.
    if "raw_policy" in allowed:
        values.setdefault("raw_policy", "failed")
    config = features.FeatureConfig(**values)
    if getattr(config, "failure_policy", "error") != "error":
        raise PhysicsBridgeError("Search physics requires failure_policy=error; masked failures cannot guide generated states")
    output = Path(output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    cache = Path(cache_dir).expanduser().resolve() if cache_dir is not None else output.parent / "backend_cache"
    generated = Path(features.build_state(smiles, cache, config))
    # Imported on use: preprocessing itself imports backend discovery above.
    # The same strict QC gates training preparation and newly generated states.
    from .preprocessing import _verified_state
    try:
        generated = _verified_state(generated, None, cache)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise PhysicsBridgeError(f"Backend feature quality check failed: {error}") from error
    arrays = align_and_verify(state, load_state(generated))
    backend_metadata = generated.with_suffix(".json")
    metadata = json.loads(backend_metadata.read_text(encoding="utf-8"))
    _atomic_npz(output, arrays)
    _atomic_json(output.with_suffix(".json"), {
        "bridge": "synart_mech_existing_physics_v1",
        "requested_state_key": state_key(state["be"], state["atomic_numbers"], state["atom_maps"], state["atom_stereo"]),
        "backend_source_sha256": {name: _sha256(root / name) for name in PHYSICS_FILES},
        "output_npz_sha256": _sha256(output), "mapped_smiles": smiles,
        "atom_order": "requested input atom_map order; both BE axes reordered",
        "quantum_implementation": "existing user physics backend, not a newly implemented quantum method",
        "reaction_temperature_used_for_wavefunction": False,
        "backend_metadata": metadata})
    return output


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend-root", type=Path, help="Default: sibling physics_backend snapshot")
    parser.add_argument("--state", type=Path, required=True, help="JSON from StateFeatureProvider")
    parser.add_argument("--output", type=Path, required=True, help="Aligned NPZ destination")
    parser.add_argument("--config", type=Path, help="FeatureConfig JSON object, or an object containing features")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--xtb", help="Executable path/name; otherwise config, XTB_EXECUTABLE or PATH")
    args = parser.parse_args(argv)
    try:
        raw_state = json.loads(args.state.read_text(encoding="utf-8-sig"))
        settings = json.loads(args.config.read_text(encoding="utf-8-sig")) if args.config else {}
        if not isinstance(settings, dict):
            raise PhysicsBridgeError("Physics config must be a JSON object")
        settings = settings.get("features", settings)
        if not isinstance(settings, dict):
            raise PhysicsBridgeError("features must be an object")
        output = generate_features(raw_state, args.output, backend_root=args.backend_root,
                                    settings=settings, cache_dir=args.cache_dir, xtb_executable=args.xtb)
    except Exception as error:
        print(f"Physics backend failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    print(json.dumps({"status": "complete", "output": str(output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
