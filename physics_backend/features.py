"""Portable, cached BE + steric + native xTB ESP + MO preprocessing.

Disconnected components receive independent coordinates and wavefunctions. No
intermolecular pose, geometry optimization, image or invented quantum value is
produced. Zero padding is valid only together with its explicit boolean mask.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time
import uuid

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

from .chemistry import parse_mapped_smiles, smiles_to_be
from .molden import BOHR_ANGSTROM, compact_orbitals, parse_molden
from .sterics import compute_steric_features

SCHEMA_VERSION = "synart_mech.features.v1"
_FLOAT = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?"


class FeatureError(RuntimeError):
    """A missing, failed or unverifiable feature calculation."""


@dataclass(frozen=True)
class FeatureConfig:
    xtb_executable: str = "xtb"
    threads: int = 1
    surface_points: int = 32
    steric_directions: int = 64
    occupied: int = 8
    virtual: int = 8
    seed: int = 2026
    timeout_seconds: float = 240.0
    failure_policy: str = "error"
    electronic_temperature_kelvin: float = 300.0
    accuracy: float = 1.0
    max_scf_iterations: int = 250
    lock_timeout_seconds: float = 900.0
    raw_policy: str = "failed"
    cache_layout: str = "prefix"

    def __post_init__(self):
        for name in ("threads", "surface_points", "steric_directions", "max_scf_iterations"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("occupied", "virtual", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.occupied + self.virtual < 1 or self.seed >= 2**31:
            raise ValueError("Require at least one orbital and an RDKit seed below 2**31")
        for name in ("timeout_seconds", "electronic_temperature_kelvin", "accuracy", "lock_timeout_seconds"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.failure_policy not in {"error", "mask"}:
            raise ValueError("failure_policy must be 'error' or 'mask'")
        if self.raw_policy not in {"all", "failed", "none"}:
            raise ValueError("raw_policy must be 'all', 'failed', or 'none'")
        if self.cache_layout not in {"flat", "prefix"}:
            raise ValueError("cache_layout must be 'flat' or 'prefix'")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_atomic(path: Path, payload: dict) -> None:
    # Do not repeat the target basename: large cache hashes already make paths
    # long, especially in portable Windows checkouts without long-path support.
    temp = path.with_name(f".{uuid.uuid4().hex[:16]}.tmp")
    try:
        with temp.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _npz_atomic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    temp = path.with_name(f".{uuid.uuid4().hex[:16]}.tmp")
    try:
        with temp.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def advisory_lock(path: Path, timeout: float = 900.0):
    """OS-held exclusive lock, automatically released if its process dies.

    The lock file is persistent: unlinking a lock file would create an inode race
    with another waiter. Shared HPC storage must support POSIX advisory locking.
    The JSON after the first byte is diagnostic only, never proof of ownership.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_dir():
        raise FeatureError(f"Legacy directory lock at {path}; verify its old owner is stopped before removing it")
    if os.name == "nt":
        import msvcrt
        def acquire(handle):
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        def release(handle):
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        def acquire(handle):
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        def release(handle):
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    start = time.monotonic()
    # Unbuffered r+b lets the first locked byte remain present on Windows.
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    with os.fdopen(descriptor, "r+b", buffering=0) as handle:
        if os.fstat(handle.fileno()).st_size == 0:
            handle.write(b"\0")
        while True:
            try:
                acquire(handle)
                break
            except OSError as exc:
                if time.monotonic() - start >= timeout:
                    raise FeatureError(f"Cache lock timeout: {path}; another process may own it") from exc
                time.sleep(min(0.1, max(0.001, timeout)))
        try:
            owner = {"hostname": socket.gethostname(), "pid": os.getpid(), "started_unix": time.time()}
            handle.seek(1)
            handle.write(json.dumps(owner, sort_keys=True).encode("utf-8"))
            handle.truncate()
            yield
        finally:
            release(handle)


_cache_lock = advisory_lock  # Compatibility with existing callers.


def _remove_raw_attempt(archive: Path, owner_dir: Path, key: str) -> None:
    """Remove only this short UUID attempt below the entry's raw/key-prefix.

    Full SHA256 identities remain in NPZ/JSON filenames and metadata. Raw
    directories use 16-character prefixes plus independent 16-character UUIDs
    to leave headroom for Windows checkout and shard-directory paths.
    """
    owner_dir = Path(owner_dir).resolve()
    raw_root = owner_dir / "raw"
    resolved_root = raw_root.resolve()
    archive = Path(archive)
    resolved = archive.resolve()
    if (not re.fullmatch(r"[a-f0-9]{64}", key)
            or not re.fullmatch(r"[a-f0-9]{16}", archive.name)
            or resolved_root != raw_root
            or resolved.parent != resolved_root / key[:16]
            or resolved != archive.absolute()
            or not resolved.is_relative_to(owner_dir)):
        raise FeatureError(f"Refusing to remove raw data outside the owned cache attempt: {archive}")
    if archive.exists():
        shutil.rmtree(archive)
    for empty_parent in (raw_root / key[:16], raw_root):
        try:
            empty_parent.rmdir()
        except OSError:
            pass  # Other attempts or entries still use this directory.


def _apply_raw_policy(metadata: dict, metadata_path: Path, config: FeatureConfig) -> None:
    """Called only under the state lock and after durable metadata is written."""
    keep = config.raw_policy == "all" or (config.raw_policy == "failed"
             and (metadata.get("status") == "failed" or bool(metadata.get("failures"))))
    metadata["raw_policy"] = config.raw_policy
    raw_relative = metadata.get("raw_archive")
    if not keep and raw_relative:
        _remove_raw_attempt(metadata_path.parent / raw_relative, metadata_path.parent, metadata["cache_key"])
        metadata["raw_archive"] = None
        metadata["raw_retained"] = False
        for fragment in metadata.get("fragments", []):
            fragment.pop("raw_directory", None)
    elif raw_relative:
        metadata["raw_retained"] = (metadata_path.parent / raw_relative).is_dir()
        if not metadata["raw_retained"]:
            metadata["raw_archive"] = None
            for fragment in metadata.get("fragments", []):
                fragment.pop("raw_directory", None)
    else:
        metadata["raw_retained"] = False
    _json_atomic(metadata_path, metadata)


def _resolve_xtb(executable: str) -> Path:
    path = Path(executable).expanduser()
    found = str(path.resolve()) if path.is_file() else shutil.which(str(executable))
    if not found or not Path(found).is_file():
        raise FeatureError(f"xTB executable not found: {executable}; set features.xtb_executable")
    return Path(found).resolve()


@lru_cache(maxsize=16)
def _xtb_identity(executable: str, size: int, mtime_ns: int) -> dict:
    del size, mtime_ns  # Signature invalidates the cache when the binary changes.
    path = Path(executable)
    env = os.environ.copy()
    env["PATH"] = str(path.parent) + os.pathsep + env.get("PATH", "")
    try:
        result = subprocess.run([str(path), "--version"], capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=20, env=env,
                                stdin=subprocess.DEVNULL, shell=False,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise FeatureError(f"Cannot query xTB version: {exc}") from exc
    match = re.search(r"(?:xtb\s+)?version\s+(\d+\.\d+(?:\.\d+)?)", result.stdout + result.stderr, re.I)
    if result.returncode != 0 or match is None:
        raise FeatureError("xTB --version failed or returned an unrecognized version")
    return {"version": match.group(1), "binary_sha256": _sha256(path)}


def _software_identity(config: FeatureConfig) -> tuple[Path | None, dict]:
    try:
        executable = _resolve_xtb(config.xtb_executable)
        stat = executable.stat()
        xtb = _xtb_identity(str(executable), stat.st_size, stat.st_mtime_ns)
    except FeatureError as exc:
        if config.failure_policy == "error":
            raise
        executable, xtb = None, {"unavailable": str(exc)}
    implementation = {name: _sha256(Path(__file__).with_name(name))
                      for name in ("features.py", "molden.py", "sterics.py", "chemistry.py")}
    return executable, {"xtb": xtb, "rdkit": rdBase.rdkitVersion, "numpy": np.__version__,
                        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
                        "implementation_sha256": implementation}


def _cache_complete(npz_path: Path, metadata_path: Path, key: str) -> bool:
    if not npz_path.is_file() or not metadata_path.is_file():
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        return (metadata.get("status") == "complete" and metadata.get("cache_key") == key
                and metadata.get("npz_sha256") == _sha256(npz_path))
    except (OSError, ValueError):
        return False


def parse_esp(path: Path, expected_bohr: np.ndarray) -> np.ndarray:
    """Validate native xTB's ordered Bohr xyz + Hartree/e potential rows."""
    rows = []
    for number, line in enumerate(path.read_text(encoding="ascii").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 4 or any(re.fullmatch(_FLOAT, item) is None for item in fields):
            raise FeatureError(f"Malformed ESP output row {number}")
        rows.append([float(item.replace("D", "E").replace("d", "e")) for item in fields])
    data = np.asarray(rows, dtype=float)
    if data.shape != (len(expected_bohr), 4) or not np.isfinite(data).all():
        raise FeatureError("ESP point count/shape mismatch or nonfinite values")
    if not np.allclose(data[:, :3], expected_bohr, rtol=1e-9, atol=2e-9):
        raise FeatureError("ESP point order or coordinates changed")
    return data[:, 3]


def _run_xtb(job: Path, xyz: np.ndarray, numbers: np.ndarray, points: np.ndarray,
             charge: int, uhf: int, executable: Path, config: FeatureConfig) -> dict:
    if np.any((numbers < 1) | (numbers > 86)):
        raise FeatureError("GFN2-xTB supports atomic numbers 1..86")
    electrons = int(numbers.sum()) - charge
    if electrons < 1 or uhf < 0 or uhf > electrons or (electrons - uhf) % 2:
        raise FeatureError(f"Inconsistent charge/unpaired electrons: charge={charge}, uhf={uhf}")
    periodic = Chem.GetPeriodicTable()
    lines = [str(len(numbers)), "angstrom; input atom order retained; no geometry optimization"]
    lines.extend(f"{periodic.GetElementSymbol(int(z))} {x:.14f} {y:.14f} {zz:.14f}"
                 for z, (x, y, zz) in zip(numbers, xyz))
    (job / "input.xyz").write_text("\n".join(lines) + "\n", encoding="ascii")
    grid_bohr = points / BOHR_ANGSTROM
    np.savetxt(job / "esp_coord", grid_bohr, fmt="%.14e")
    (job / "xcontrol.inp").write_text("$write\n esp=true\n gridfile=esp_coord\n$end\n", encoding="ascii")
    command = [str(executable), "input.xyz", "--gfn", "2", "--chrg", str(charge), "--uhf", str(uhf),
               "--etemp", str(config.electronic_temperature_kelvin), "--acc", str(config.accuracy),
               "--iterations", str(config.max_scf_iterations), "--parallel", str(config.threads),
               "--norestart", "--molden", "--input", "xcontrol.inp", "--esp"]
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS=str(config.threads), OMP_DYNAMIC="FALSE", OMP_STACKSIZE="256M",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", TMP=str(job), TEMP=str(job), TMPDIR=str(job))
    env["PATH"] = str(executable.parent) + os.pathsep + env.get("PATH", "")
    # Keep command portable in stored metadata; binary identity is in the sidecar.
    diagnostic = {"command": ["xtb", *command[1:]], "charge": charge, "unpaired_electrons": uhf,
                  "spin_assumption": "Sum of RDKit atom radical electrons; not an inferred coupled spin state",
                  "electronic_temperature_kelvin": config.electronic_temperature_kelvin,
                  "reaction_temperature_used_for_wavefunction": False, "gfn": 2,
                  "geometry_optimization": False, "solvent": None}
    start = time.monotonic()
    try:
        with (job / "stdout.log").open("w", encoding="utf-8") as stdout, (job / "stderr.log").open("w", encoding="utf-8") as stderr:
            result = subprocess.run(command, cwd=job, env=env, stdin=subprocess.DEVNULL,
                                    stdout=stdout, stderr=stderr, shell=False, timeout=config.timeout_seconds,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired) as exc:
        diagnostic.update(elapsed_seconds=time.monotonic() - start, error=str(exc))
        _json_atomic(job / "run.json", diagnostic)
        raise FeatureError(f"xTB execution failed; logs retained at {job}: {exc}") from exc
    output = (job / "stdout.log").read_text(encoding="utf-8", errors="replace")
    output += "\n" + (job / "stderr.log").read_text(encoding="utf-8", errors="replace")
    diagnostic.update(elapsed_seconds=time.monotonic() - start, returncode=result.returncode,
                      warnings=[line.strip() for line in output.splitlines()
                                if any(term in line.lower() for term in ("warning", "topologies differ"))])
    failure = re.search(r"failed to converge|not converged|scc is not converged|abnormal termination|fatal error", output, re.I)
    reason = None
    if result.returncode != 0 or failure or (job / "NOT_CONVERGED").exists():
        reason = failure.group(0) if failure else f"exit {result.returncode} / NOT_CONVERGED"
    elif "normal termination of xtb" not in output.lower():
        reason = "normal termination missing"
    elif not re.search(r"convergence criteria satisfied|scc\s+converged|scf\s+converged", output, re.I):
        reason = "SCF convergence not confirmed"
    elif "ESP plotting routine" not in output:
        reason = "native ESP calculation did not run"
    energies = re.findall(r"\bTOTAL ENERGY\s+(" + _FLOAT + r")\s+Eh\b", output, re.I)
    if not energies:
        reason = reason or "final total energy missing"
    else:
        diagnostic["energy_hartree"] = float(energies[-1].replace("D", "E").replace("d", "e"))
    diagnostic.update(status="failed" if reason else "complete", error=reason)
    _json_atomic(job / "run.json", diagnostic)
    if reason:
        raise FeatureError(f"xTB failed ({reason}); logs retained at {job}")
    return diagnostic


def _embed_fragment(fragment: Chem.Mol, seed: int) -> tuple[np.ndarray, dict]:
    expected = {atom.GetIdx(): atom.GetProp("_CIPCode") for atom in fragment.GetAtoms()
                if atom.HasProp("_CIPCode") and atom.GetProp("_CIPCode") in {"R", "S"}}
    expected_bonds = {(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()): bond.GetStereo()
                      for bond in fragment.GetBonds()
                      if bond.GetStereo() in {Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ}}
    if fragment.GetNumAtoms() == 1:
        conformer = Chem.Conformer(1)
        conformer.SetAtomPosition(0, (0.0, 0.0, 0.0))
        fragment.RemoveAllConformers()
        fragment.AddConformer(conformer)
    else:
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        params.numThreads = 1
        params.enforceChirality = True
        params.clearConfs = True
        if AllChem.EmbedMolecule(fragment, params) < 0:
            raise FeatureError("Single ETKDGv3 conformer embedding failed; no force-field fallback was used")
    xyz = np.asarray(fragment.GetConformer().GetPositions(), dtype=np.float64)
    xyz -= xyz.mean(axis=0, keepdims=True)
    if not np.isfinite(xyz).all():
        raise FeatureError("Embedding produced nonfinite coordinates")
    if len(xyz) > 1:
        distances = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=-1)
        np.fill_diagonal(distances, np.inf)
        if distances.min() < 1e-5:
            raise FeatureError("Embedding produced coincident atoms")
    for i, point in enumerate(xyz):
        fragment.GetConformer().SetAtomPosition(i, point)
    check = Chem.Mol(fragment)
    Chem.AssignStereochemistryFrom3D(check, confId=0, replaceExistingTags=True)
    Chem.AssignStereochemistry(check, cleanIt=True, force=True)
    for index, cip in expected.items():
        atom = check.GetAtomWithIdx(index)
        if not atom.HasProp("_CIPCode") or atom.GetProp("_CIPCode") != cip:
            raise FeatureError(f"Embedded conformer violates supplied stereochemistry at map {atom.GetAtomMapNum()}")
    for (i, j), stereo in expected_bonds.items():
        if check.GetBondBetweenAtoms(i, j).GetStereo() != stereo:
            raise FeatureError(f"Embedded conformer violates supplied double-bond stereochemistry at maps {fragment.GetAtomWithIdx(i).GetAtomMapNum()}/{fragment.GetAtomWithIdx(j).GetAtomMapNum()}")
    return xyz, {"method": "ETKDGv3" if fragment.GetNumAtoms() > 1 else "single_atom_at_origin",
                 "seed": seed, "additional_geometry_optimization": False,
                 "specified_tetrahedral_centers_checked": len(expected),
                 "specified_double_bond_stereochemistry_checked": len(expected_bonds),
                 "unknown_stereochemistry": "Geometry may select one unspecified stereoisomer; labels remain unknown",
                 "geometry_sha256": hashlib.sha256(xyz.astype("<f8").tobytes()).hexdigest()}


def build_state(mapped_smiles: str, cache_dir: Path, config: FeatureConfig) -> Path:
    """Build/cache one fully atom-mapped state and return its NPZ path.

    Cache files have SHA256 names. The matching JSON is the commit marker;
    incomplete/failed runs are never cache hits. raw_policy controls retention:
    'all' keeps every raw attempt, 'failed' keeps failed attempts only, and 'none'
    discards raw files after saving features or a concise failure sidecar.
    failure_policy='mask' retains available modalities, with missing arrays
    zero-filled and masks false. The default 'error' aborts on the first failure.
    """
    cache_dir = Path(cache_dir).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    mol = parse_mapped_smiles(mapped_smiles)
    state = smiles_to_be(mapped_smiles)
    executable, software = _software_identity(config)
    settings = asdict(config)
    for option in ("xtb_executable", "threads", "timeout_seconds", "lock_timeout_seconds",
                   "raw_policy", "cache_layout"):
        settings.pop(option)  # Runtime/storage choices do not change chemical features.
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True, allHsExplicit=True)
    identity = {"schema": SCHEMA_VERSION, "mapped_smiles": canonical, "settings": settings, "software": software}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    prefix_dir = cache_dir / key[:2] / key[2:4]
    entry_dir = prefix_dir if config.cache_layout == "prefix" else cache_dir
    other_dir = cache_dir if config.cache_layout == "prefix" else prefix_dir
    # A layout change need not recompute an already committed entry.
    if not _cache_complete(entry_dir / f"{key}.npz", entry_dir / f"{key}.json", key):
        if _cache_complete(other_dir / f"{key}.npz", other_dir / f"{key}.json", key):
            entry_dir = other_dir
    entry_dir.mkdir(parents=True, exist_ok=True)
    npz_path, metadata_path = entry_dir / f"{key}.npz", entry_dir / f"{key}.json"
    with _cache_lock(entry_dir / f"{key}.lock", config.lock_timeout_seconds):
        if _cache_complete(npz_path, metadata_path, key):
            existing = json.loads(metadata_path.read_text(encoding="utf-8"))
            if existing.get("raw_retained") or existing.get("raw_policy") != config.raw_policy:
                _apply_raw_policy(existing, metadata_path, config)
            return npz_path
        start = time.monotonic()
        # Attempt directories are never overwritten: diagnostics survive retries.
        archive = entry_dir / "raw" / key[:16] / uuid.uuid4().hex[:16]
        archive.mkdir(parents=True)
        n, d, p, k = len(state["atomic_numbers"]), config.steric_directions, config.surface_points, config.occupied + config.virtual
        state.update(coordinates=np.zeros((n, 3), np.float32), frames=np.zeros((n, 3, 3), np.float32),
                     frame_quality=np.zeros(n, np.int8), geometry_mask=np.zeros(n, bool),
                     steric=np.zeros((n, d, 5), np.float32), steric_mask=np.zeros((n, d), bool),
                     esp=np.zeros((n, p, 5), np.float32), esp_mask=np.zeros((n, p), bool),
                     orbital=np.zeros((n, k, 8), np.float32), orbital_mask=np.zeros((n, k), bool),
                     orbital_direction_mask=np.zeros((n, k), bool), modality_mask=np.zeros((n, 3), bool))
        metadata = {**identity, "cache_key": key, "status": "building", "input_smiles": mapped_smiles,
                    "atom_maps": state["atom_maps"].tolist(), "raw_archive": archive.relative_to(entry_dir).as_posix(),
                    "raw_retained": True, "raw_policy": config.raw_policy,
                    "runtime": {"threads": config.threads, "timeout_seconds": config.timeout_seconds},
                    "fragments": [], "failures": [], "units": {"coordinates": "angstrom",
                    "steric": "local unit xyz, clearance/6 angstrom, hit", "esp": "local xyz/3 angstrom, Hartree/e, area/10 angstrom^2",
                    "orbital": "s,px_local,py_local,pz_local,energy Hartree,occupation/2,other_l_coefficient_norm,p_basis_present"},
                    "components": "Independent fragment frames; relative coordinates between components have no physical meaning",
                    "temperature": "Reaction temperature is a separate model condition; xTB electronic smearing temperature is not reaction temperature"}
        fragment_indices: list[tuple[int, ...]] = []
        fragments = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True, fragsMolAtomMapping=fragment_indices)
        try:
            for component, (fragment, indices_tuple) in enumerate(zip(fragments, fragment_indices)):
                indices = np.asarray(indices_tuple, dtype=int)
                job = archive / f"f{component:04d}"
                job.mkdir()
                diagnostic = {"component_id": component, "state_atom_indices": indices.tolist(),
                              "atom_maps": state["atom_maps"][indices].tolist(), "raw_directory": job.relative_to(entry_dir).as_posix()}
                metadata["fragments"].append(diagnostic)
                stage, t0 = "geometry", time.monotonic()
                try:
                    xyz, geometry_info = _embed_fragment(fragment, config.seed)
                    diagnostic["geometry"] = geometry_info
                    diagnostic["embedding_seconds"] = time.monotonic() - t0
                    state["coordinates"][indices] = xyz
                    state["geometry_mask"][indices] = True
                    (job / "embedded.mol").write_text(Chem.MolToMolBlock(fragment), encoding="utf-8")
                    stage, t0 = "steric", time.monotonic()
                    radii = np.asarray([Chem.GetPeriodicTable().GetRvdw(a.GetAtomicNum()) for a in fragment.GetAtoms()])
                    geometric = compute_steric_features(xyz, radii, n_directions=d, surface_points=p)
                    state["frames"][indices] = geometric["frames"]
                    state["frame_quality"][indices] = geometric["frame_quality"]
                    state["steric"][indices, :, :3] = geometric["ray_directions_local"]
                    state["steric"][indices, :, 3] = geometric["ray_entry_distance"] / 6.0
                    state["steric"][indices, :, 4] = geometric["ray_hit"]
                    state["steric_mask"][indices] = True
                    state["modality_mask"][indices, 0] = True
                    diagnostic["steric_seconds"] = time.monotonic() - t0
                    stage = "xtb"
                    if executable is None:
                        raise FeatureError(software["xtb"]["unavailable"])
                    charge = sum(a.GetFormalCharge() for a in fragment.GetAtoms())
                    uhf = sum(a.GetNumRadicalElectrons() for a in fragment.GetAtoms())
                    points = geometric["surface_xyz"]
                    if not len(points):
                        raise FeatureError("No exposed ESP points at this sampling resolution")
                    run_info = _run_xtb(job, xyz, state["atomic_numbers"][indices], points, charge, uhf, executable, config)
                    diagnostic["xtb"] = run_info
                    stage = "esp_validation"
                    potential = parse_esp(job / "xtb_esp.dat", points / BOHR_ANGSTROM)
                    owners = geometric["surface_atom_index"]
                    for atom, state_index in enumerate(indices):
                        selected = np.flatnonzero(owners == atom)
                        local = (points[selected] - xyz[atom]) @ geometric["frames"][atom]
                        size = len(selected)
                        if size > p:
                            raise FeatureError("Surface sampler exceeded per-atom capacity")
                        state["esp"][state_index, :size, :3] = local / 3.0
                        state["esp"][state_index, :size, 3] = potential[selected]
                        state["esp"][state_index, :size, 4] = geometric["surface_area_weights"][selected] / 10.0
                        state["esp_mask"][state_index, :size] = True
                        state["modality_mask"][state_index, 1] = bool(size)
                    diagnostic["esp_point_count"] = len(points)
                    stage, t0 = "molden_validation", time.monotonic()
                    arrays = parse_molden(job / "molden.input")
                    if not np.array_equal(arrays["atomic_numbers"], state["atomic_numbers"][indices]):
                        raise FeatureError("Molden atom/element order differs from the BE/geometry order")
                    if not np.allclose(arrays["coordinates_angstrom"], xyz, rtol=0, atol=2e-5):
                        raise FeatureError("Molden coordinates differ from the shared input conformer")
                    arrays["atom_maps"] = state["atom_maps"][indices]
                    _npz_atomic(job / "raw_orbitals.npz", arrays)
                    orbital, valid, orbital_info = compact_orbitals(arrays, geometric["frames"], geometric["frame_quality"], config.occupied, config.virtual)
                    state["orbital"][indices] = orbital
                    state["orbital_mask"][indices] = valid
                    state["orbital_direction_mask"][indices] = valid & (geometric["frame_quality"][:, None] == 2)
                    state["modality_mask"][indices, 2] = valid.any(axis=1)
                    diagnostic.update(orbitals=orbital_info, orbital_export_seconds=time.monotonic() - t0, status="complete")
                except Exception as exc:
                    failure = {"component_id": component, "stage": stage, "type": type(exc).__name__, "message": str(exc)}
                    metadata["failures"].append(failure)
                    diagnostic.update(status="failed", failure=failure)
                    if config.failure_policy == "error":
                        raise FeatureError(f"Fragment {component} failed at {stage}: {exc}") from exc
            for name, array in state.items():
                if np.issubdtype(array.dtype, np.number) and not np.isfinite(array).all():
                    raise FeatureError(f"Nonfinite feature array: {name}")
            _npz_atomic(npz_path, state)
            metadata.update(status="complete", has_masked_failures=bool(metadata["failures"]),
                            elapsed_seconds=time.monotonic() - start, npz_sha256=_sha256(npz_path))
            _json_atomic(metadata_path, metadata)
        except Exception as exc:
            metadata.update(status="failed", elapsed_seconds=time.monotonic() - start, error=str(exc))
            failure_path = entry_dir / f"{key}.failed.json"
            _json_atomic(failure_path, metadata)
            if config.raw_policy != "none":
                _json_atomic(archive / "failed.json", metadata)
            _apply_raw_policy(metadata, failure_path, config)
            raise
        # Feature NPZ and commit marker are durable before any owned raw deletion.
        _apply_raw_policy(metadata, metadata_path, config)
    return npz_path
