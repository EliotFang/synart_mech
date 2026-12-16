"""CPU SMILES-to-features interface for the existing Synart NPZ contract.

This is orchestration around the bundled, unchanged physics implementation.
Reaction rows require atom mapping and explicit, individually mapped hydrogens;
this module never invents a mapping between reactants and products. A source-only
prediction may assign identities within that one state using ``prepare_source``.
No neural-network import, geometry optimization or image rendering is involved.
"""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import sqlite3
import time
import uuid
import zipfile

import numpy as np

from .data import load_state, _relative_path, _provenance, _feasibility, _extra_conditions
from .legacy_physics_backend import PHYSICS_FILES, load_backend, resolve_backend_root


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode("utf-8")).hexdigest()


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_atomic(path, value):
    path = Path(path)
    temporary = path.with_name("." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def read_preprocess_config(config_path=None, *, workers=None, threads=None,
                           backend_root=None, xtb_executable=None):
    """Resolve portable paths and validate settings without starting xTB.

    ``features`` is exactly the existing backend FeatureConfig. A plain xTB
    executable name uses PATH; paths in a JSON config are relative to that file.
    Explicit Python/CLI path overrides are relative to the working directory.
    The returned backend hash is suitable for a search-cache physics identity.
    """
    base = Path(config_path).expanduser().resolve().parent if config_path else Path.cwd()
    raw = json.loads(Path(config_path).read_text(encoding="utf-8-sig")) if config_path else {}
    if not isinstance(raw, dict):
        raise ValueError("Preprocessing configuration must be an object")
    unknown = set(raw) - {"features", "resources", "backend_root", "description"}
    if unknown:
        raise ValueError(f"Unknown preprocessing config keys: {sorted(unknown)}")
    configured_backend = raw.get("backend_root")
    if backend_root is None and configured_backend:
        backend_root = (base / Path(configured_backend).expanduser()).resolve()
    backend = resolve_backend_root(backend_root)
    features, _, _ = load_backend(backend)
    values = raw.get("features", {})
    resources = raw.get("resources", {})
    if not isinstance(values, dict) or not isinstance(resources, dict):
        raise ValueError("features and resources must be objects")
    if set(resources) - {"preprocess_workers", "cpu_budget"}:
        raise ValueError("resources accepts only preprocess_workers and cpu_budget")
    values = dict(values)
    executable = os.fspath(xtb_executable or values.get("xtb_executable") or os.environ.get("XTB_EXECUTABLE", "xtb"))
    if "/" in executable or "\\" in executable:
        executable_base = Path.cwd() if xtb_executable or not values.get("xtb_executable") else base
        executable = str((executable_base / Path(executable).expanduser()).resolve())
    values["xtb_executable"] = executable
    if threads is not None:
        values["threads"] = threads
    settings = features.FeatureConfig(**values)
    if settings.failure_policy != "error":
        raise ValueError("Preprocessing requires failure_policy='error'; masked quantum failures cannot count as success")
    count = _positive_integer(workers if workers is not None else resources.get("preprocess_workers", 1), "workers")
    budget = _positive_integer(resources.get("cpu_budget", os.cpu_count() or 1), "cpu_budget")
    allocation = os.environ.get("SLURM_CPUS_PER_TASK")
    if allocation:
        budget = min(budget, _positive_integer(int(allocation), "SLURM_CPUS_PER_TASK"))
    if count * settings.threads > budget:
        raise ValueError("preprocess_workers * features.threads exceeds cpu_budget/SLURM_CPUS_PER_TASK")
    return {"features": asdict(settings), "resources": {"preprocess_workers": count, "cpu_budget": budget},
            "backend_root": str(backend),
            "backend_source_sha256": {name: _sha256(backend / name) for name in PHYSICS_FILES}}


def normalize_record(value, *, line_number=None):
    """Preserve labels/conditions while normalizing the legacy input formats."""
    if not isinstance(value, dict):
        raise ValueError("JSONL records must be objects")
    reaction = value.get("reaction_smiles")
    if not isinstance(reaction, str) or len(reaction.split(">>")) != 2:
        raise ValueError("reaction_smiles must contain exactly one source>>target separator")
    source, target = (part.strip() for part in reaction.split(">>"))
    if not source or not target or ">" in source or ">" in target:
        raise ValueError("Both reaction sides must be nonempty; reagent-field SMILES are unsupported")
    sequence = value.get("sequence_id")
    if sequence is None or isinstance(sequence, (dict, list, bool)) or not str(sequence).strip():
        raise ValueError("sequence_id is required; use the same ID for steps in one mechanism")
    temperature = value.get("temperature_kelvin")
    if temperature is not None:
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature_kelvin must be a positive finite number or null")
        temperature = float(temperature)
    metadata = value.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be an object")
    if value.get("is_stop_label") is not None and not isinstance(value["is_stop_label"], bool):
        raise ValueError("is_stop_label must be boolean or null")
    _feasibility(value, _provenance(value))
    _extra_conditions(value)
    result = dict(value)
    # Input file paths are not trusted feature outputs. They are replaced only
    # after this record's features have been computed and verified.
    for key in ("source", "target", "source_smiles", "target_smiles"):
        result.pop(key, None)
    result.update(reaction_smiles=f"{source}>>{target}", sequence_id=str(sequence).strip(),
                  temperature_kelvin=temperature, metadata=dict(metadata))
    if line_number is not None:
        result["line_number"] = line_number
    json.dumps(result, allow_nan=False)
    return result


def parse_record_line(text, line_number):
    text = text.strip()
    if text.startswith("{"):
        value = json.loads(text)
    elif "|" in text:
        reaction, sequence = text.rsplit("|", 1)
        value = {"reaction_smiles": reaction, "sequence_id": sequence}
    else:
        # A bare reaction is one independent observation, not an inferred
        # multi-step mechanism. Dataset splitting still needs curated IDs.
        value = {"reaction_smiles": text, "sequence_id": f"line-{line_number:09d}",
                 "metadata": {"sequence_id_generated": True}}
    return normalize_record(value, line_number=line_number)


def _verified_state(path, expected, root):
    """Require a committed, complete quantum result and exact atom alignment."""
    path = Path(path).resolve()
    path.relative_to(Path(root).resolve())
    if path.suffix != ".npz":
        raise ValueError("Backend did not return an NPZ")
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if metadata.get("status") != "complete" or metadata.get("has_masked_failures") or metadata.get("failures"):
        raise ValueError("Backend quantum features are incomplete or contain masked failures")
    if not metadata.get("fragments") or any(fragment.get("status") != "complete" for fragment in metadata["fragments"]):
        raise ValueError("Backend did not confirm complete features for every fragment")
    if metadata.get("npz_sha256") != _sha256(path):
        raise ValueError("Backend NPZ checksum does not match its commit marker")
    actual = load_state(path)
    # Buried atoms may have no exposed ESP sample and local frames may be
    # degenerate. Require quantum coverage per component, never fabricate a
    # surface point or an orbital direction for those legitimate missing cases.
    if not actual["steric_mask"].any(axis=1).all():
        raise ValueError("Some atoms have no steric tokens")
    for component in np.unique(actual["component_id"]):
        atoms = actual["component_id"] == component
        if not actual["esp_mask"][atoms].any() or not actual["orbital_mask"][atoms].any():
            raise ValueError("A fragment has no valid ESP/orbital tokens")
    if expected is not None:
        for key in ("be", "atomic_numbers", "atom_maps", "atom_stereo", "component_id"):
            if not np.array_equal(actual[key], expected[key]):
                raise ValueError(f"Backend changed {key}; original atom alignment must be preserved")
    return path


def _worker_init(threads):
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["OMP_NUM_THREADS"] = str(threads)


def _process_record(record, output_dir, settings):
    started = time.monotonic()
    try:
        features, chemistry, _ = load_backend(settings["backend_root"])
        source, target = record["reaction_smiles"].split(">>")
        expected_source, expected_target = chemistry.validate_reaction(source, target)
        config = features.FeatureConfig(**settings["features"])
        root = Path(output_dir)
        source_path = _verified_state(features.build_state(source, root / "shards", config), expected_source, root)
        target_path = _verified_state(features.build_state(target, root / "shards", config), expected_target, root)
        result = dict(record)
        result.update(source=source_path.relative_to(root).as_posix(), target=target_path.relative_to(root).as_posix(),
                      preprocessing_seconds=time.monotonic() - started)
        return {"status": "success", "record": result,
                "artifacts": {key: _artifact_stamp(path) for key, path in (("source", source_path), ("target", target_path))}}
    except Exception as error:
        return {"status": "failure", "line_number": record.get("line_number"),
                "sequence_id": record.get("sequence_id"), "error_type": type(error).__name__,
                "error": str(error), "elapsed_seconds": time.monotonic() - started}


@contextmanager
def _output_lock(path):
    """Portable OS lock; persistent file is harmless after process termination."""
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    with os.fdopen(descriptor, "r+b", buffering=0) as stream:
        if os.fstat(stream.fileno()).st_size == 0:
            stream.write(b"0")
        try:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("This output directory already has an active preprocessing writer") from error
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _export_journal(connection, output_dir, filename, status):
    target = output_dir / filename
    temporary = target.with_name("." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            for (payload,) in connection.execute("SELECT payload FROM rows WHERE status=? ORDER BY line_number", (status,)):
                result = json.loads(payload)
                value = result["record"] if status == "success" else result
                stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _artifact_stamp(path):
    metadata = path.with_suffix(".json")
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "metadata_sha256": _sha256(metadata)}


def _resume_success_is_valid(result, output_dir):
    try:
        for key in ("source", "target"):
            path = _relative_path(output_dir, result["record"][key])
            # Already verified on commit. This inexpensive stamp avoids reading
            # terabytes of unchanged feature payloads just to restart a job.
            # Full byte/array verification remains available through dataset QC.
            if _artifact_stamp(path) != result.get("artifacts", {}).get(key):
                _verified_state(path, None, output_dir)
        return True
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return False


def prepare_reactions(input_path, output_dir, config_path=None, *, workers=None,
                      threads=None, limit=None, retry_failed=False,
                      backend_root=None, xtb_executable=None):
    """Stream reaction text/JSONL to training.jsonl and unchanged feature NPZs.

    Returns a report dict. A SQLite journal commits each observation separately;
    workers never write to the journal. Same input/config can resume with a
    larger limit or different CPU settings. A changed dataset, chemical setting
    or software identity requires a fresh output directory. Duplicate reaction
    observations are retained, while identical molecular feature work is cached.

    The full successful journal is exported on every normal return, even when
    this invocation uses a smaller limit than an earlier invocation. Failures
    remain explicit and are retried only with retry_failed=True. A failed final
    export can be recovered by rerunning the exact input and output paths.
    """
    started = time.monotonic()
    if limit is not None:
        _positive_integer(limit, "limit")
    source = Path(input_path).expanduser().resolve()
    root = Path(output_dir).expanduser().resolve()
    if source.is_relative_to(root):
        raise ValueError("Input must be outside the output directory; original data is never overwritten")
    settings = read_preprocess_config(config_path, workers=workers, threads=threads,
                                      backend_root=backend_root, xtb_executable=xtb_executable)
    features, _, _ = load_backend(settings["backend_root"])
    _, software = features._software_identity(features.FeatureConfig(**settings["features"]))
    runtime = {"xtb_executable", "threads", "timeout_seconds", "lock_timeout_seconds", "raw_policy", "cache_layout"}
    identity = {"schema": "synart_mech.preprocess.v1", "input_sha256": _sha256(source),
                "features": {key: value for key, value in settings["features"].items() if key not in runtime},
                "software": software, "backend_source_sha256": settings["backend_source_sha256"]}
    root.mkdir(parents=True, exist_ok=True)
    with _output_lock(root / ".preprocess.lock"):
        identity_path = root / "preprocess_identity.json"
        if identity_path.exists():
            if json.loads(identity_path.read_text(encoding="utf-8")) != identity:
                raise ValueError("Input/chemical settings/software changed; choose a new output directory")
        else:
            if any(path.name != ".preprocess.lock" for path in root.iterdir()):
                raise FileExistsError("Output contains unowned files; choose an empty preprocessing directory")
            _json_atomic(identity_path, identity)
        connection = sqlite3.connect(str(root / "preprocess.sqlite"))
        connection.execute("PRAGMA synchronous=FULL")
        connection.execute("CREATE TABLE IF NOT EXISTS rows (line_number INTEGER PRIMARY KEY, input_digest TEXT NOT NULL, status TEXT NOT NULL, payload TEXT NOT NULL)")
        connection.commit()
        attempted = resumed = selected = 0
        exhausted = True
        pool = None
        pending = {}
        def commit(line_number, input_digest, result):
            connection.execute("INSERT OR REPLACE INTO rows VALUES (?,?,?,?)",
                               (line_number, input_digest, result["status"], json.dumps(result, ensure_ascii=False, allow_nan=False)))
            connection.commit()
        def drain():
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                line_number, input_digest = pending.pop(future)
                # Process-pool crashes are infrastructure failures, not a
                # chemical negative: leave unfinished rows retryable.
                commit(line_number, input_digest, future.result())
        try:
            count = settings["resources"]["preprocess_workers"]
            if count > 1:
                pool = ProcessPoolExecutor(max_workers=count, mp_context=multiprocessing.get_context("spawn"),
                                           initializer=_worker_init, initargs=(settings["features"]["threads"],))
            with source.open(encoding="utf-8-sig") as stream:
                for line_number, text in enumerate(stream, 1):
                    if not text.strip() or text.lstrip().startswith("#"):
                        continue
                    if limit is not None and selected >= limit:
                        exhausted = False
                        break
                    selected += 1
                    input_digest = hashlib.sha256(text.strip().encode("utf-8")).hexdigest()
                    previous = connection.execute("SELECT input_digest, status, payload FROM rows WHERE line_number=?", (line_number,)).fetchone()
                    if previous:
                        if previous[0] != input_digest:
                            raise ValueError("Input changed while preprocessing; no existing record was overwritten")
                        good = previous[1] == "success" and _resume_success_is_valid(json.loads(previous[2]), root)
                        if good or (previous[1] == "failure" and not retry_failed):
                            resumed += 1
                            continue
                    attempted += 1
                    try:
                        record = parse_record_line(text, line_number)
                    except Exception as error:
                        commit(line_number, input_digest, {"status": "failure", "line_number": line_number,
                               "error_type": type(error).__name__, "error": str(error)})
                        continue
                    if pool is None:
                        commit(line_number, input_digest, _process_record(record, root, settings))
                    else:
                        future = pool.submit(_process_record, record, str(root), settings)
                        pending[future] = (line_number, input_digest)
                        if len(pending) >= 2 * count:
                            drain()
            while pending:
                drain()
            if selected == 0:
                raise ValueError("No reaction records found in the input")
            if _sha256(source) != identity["input_sha256"]:
                raise ValueError("Input changed during preprocessing; export refused, use the original input or a new directory")
            _export_journal(connection, root, "training.jsonl", "success")
            _export_journal(connection, root, "failures.jsonl", "failure")
            totals = dict(connection.execute("SELECT status, COUNT(*) FROM rows GROUP BY status"))
            report = {"schema": "synart_mech.preprocess-report.v1", "manifest": str(root / "training.jsonl"),
                      "failures": str(root / "failures.jsonl"), "report": str(root / "preprocess_report.json"),
                      "selected_this_run": selected, "attempted_this_run": attempted, "resumed_this_run": resumed,
                      "successful_records": totals.get("success", 0), "failed_records": totals.get("failure", 0),
                      "limit": limit, "partial": not exhausted, "input_exhausted": exhausted,
                      "complete": exhausted and not totals.get("failure", 0),
                      "resources": settings["resources"], "threads_per_xtb": settings["features"]["threads"],
                      "elapsed_seconds": time.monotonic() - started,
                      "notes": ["Only successful rows are in training.jsonl; inspect failures.jsonl before training.",
                                "Duplicate observations are retained; molecular cache avoids repeated calculation.",
                                "Source physical features feed the model; target physical features never feed the encoder.",
                                "Generated sequence IDs for bare reactions do not establish mechanism-independent splits."]}
            _json_atomic(root / "preprocess_report.json", report)
            return report
        finally:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
            connection.close()


def mapped_source_smiles(smiles):
    """Expand H atoms and assign IDs only within a source state, never a reaction."""
    if not isinstance(smiles, str) or not smiles.strip() or ">" in smiles or "|" in smiles:
        raise ValueError("prepare_source accepts one source SMILES (components separated by '.'), not a reaction")
    from rdkit import Chem
    params = Chem.SmilesParserParams()
    params.removeHs = False
    mol = Chem.MolFromSmiles(smiles, params)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("RDKit could not parse the source SMILES")
    existing = [atom.GetAtomMapNum() for atom in mol.GetAtoms() if atom.GetAtomMapNum()]
    if len(existing) != len(set(existing)):
        raise ValueError("Source contains duplicate atom-map IDs")
    mol = Chem.AddHs(mol)
    next_map = max(existing, default=0) + 1
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            raise ValueError("Wildcard atoms cannot define quantum features")
        if atom.GetAtomMapNum() == 0:
            atom.SetAtomMapNum(next_map)
            next_map += 1
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True, allHsExplicit=True)


def prepare_source(smiles, output_dir, config_path=None, *, backend_root=None,
                   xtb_executable=None, threads=None):
    """Return a committed NPZ for source-only prediction; no product is read."""
    settings = read_preprocess_config(config_path, workers=1, threads=threads,
                                      backend_root=backend_root, xtb_executable=xtb_executable)
    features, chemistry, _ = load_backend(settings["backend_root"])
    mapped = mapped_source_smiles(smiles)
    expected = chemistry.smiles_to_be(mapped)
    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    result = _verified_state(features.build_state(mapped, root / "shards", features.FeatureConfig(**settings["features"])), expected, root)
    requests = root / "source_inputs"
    requests.mkdir(exist_ok=True)
    _json_atomic(requests / (_digest({"input": smiles, "mapped": mapped}) + ".json"),
                 {"input_smiles": smiles, "mapped_smiles": mapped, "source": result.relative_to(root).as_posix(),
                  "identity_assignment": "source-only; existing maps preserved, missing atom/H maps assigned",
                  "product_was_read": False, "backend_source_sha256": settings["backend_source_sha256"]})
    return result
