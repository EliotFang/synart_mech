"""Read-only legacy NPZ adapter for independent Synart mechanism training.

Only source physical features are exposed as model inputs. Target BE/stereo are
labels. Loading a legacy file neither recalculates nor rewrites its features.
"""
from __future__ import annotations

from array import array
import hashlib
import json
import os
import uuid
from pathlib import Path, PurePosixPath, PureWindowsPath
import zipfile

import numpy as np

from .ledger import extract_edits, validate_be, V1_VALENCE_ELECTRONS


_IDENTITY = ("atomic_numbers", "atom_maps", "atom_stereo", "component_id")
_MODALITIES = {"esp": 5, "steric": 5, "orbital": 8}


def _relative_path(base: Path, value) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("source/target must be nonempty relative NPZ paths")
    if PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute() or PureWindowsPath(value).drive:
        raise ValueError("Absolute feature paths are not portable")
    candidate = base.joinpath(*value.replace("\\", "/").split("/")).resolve()
    try:
        candidate.relative_to(base.resolve())
    except ValueError as error:
        raise ValueError("Feature path escapes manifest directory") from error
    if candidate.suffix.lower() != ".npz":
        raise ValueError("Feature file must be NPZ")
    return candidate


def load_state(path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as archive:
        # Restrict to numeric arrays; object arrays are intentionally rejected.
        state = {name: np.asarray(archive[name]).copy() for name in archive.files}
    required = {"be", "coordinates", *_IDENTITY, *_MODALITIES,
                *(name + "_mask" for name in _MODALITIES)}
    missing = required - state.keys()
    if missing:
        raise ValueError(f"Missing NPZ fields: {sorted(missing)}")
    matrix = validate_be(state["be"])
    n = len(matrix)
    for name in _IDENTITY:
        if state[name].shape != (n,) or state[name].dtype.kind not in "iu":
            raise ValueError(f"{name} must have integer shape (N,)")
    if np.any(state["atom_maps"] <= 0) or len(np.unique(state["atom_maps"])) != n:
        raise ValueError("atom_maps must be unique positive integers")
    if np.any(state["atomic_numbers"] <= 0):
        raise ValueError("atomic_numbers must be positive")
    if state["coordinates"].shape != (n, 3):
        raise ValueError("coordinates must have shape (N,3)")
    for name, width in _MODALITIES.items():
        values = state[name]
        if values.ndim != 3 or values.shape[0] != n or values.shape[2] != width:
            raise ValueError(f"{name} must have shape (N,L,{width})")
        if state[name + "_mask"].shape != values.shape[:2]:
            raise ValueError(f"{name}_mask shape mismatch")
    # Old archives lacking geometry-quality additions remain readable, but no
    # arbitrary identity frame or known direction is invented.
    state.setdefault("frames", np.zeros((n, 3, 3), dtype=np.float32))
    state.setdefault("frame_quality", np.zeros(n, dtype=np.int64))
    state.setdefault("geometry_mask", np.zeros(n, dtype=bool))
    # Legacy CIP assignment may depend on atom-map tie breakers. Preserve raw
    # labels for audit, but require explicit revalidation before neural use.
    state.setdefault("atom_stereo_verified_mask", np.zeros(n, dtype=bool))
    state.setdefault("orbital_direction_mask", np.zeros(state["orbital"].shape[:2], dtype=bool))
    state.setdefault("modality_mask", np.column_stack([state[name + "_mask"].any(axis=1)
                                                       for name in ("steric", "esp", "orbital")]))
    shapes = {"frames": (n, 3, 3), "frame_quality": (n,), "geometry_mask": (n,),
              "orbital_direction_mask": state["orbital"].shape[:2], "modality_mask": (n, 3),
              "atom_stereo_verified_mask": (n,)}
    for name, shape in shapes.items():
        if state[name].shape != shape:
            raise ValueError(f"{name} shape mismatch; expected {shape}")
    for name, values in state.items():
        if values.dtype.kind not in "biuf":
            raise ValueError(f"{name} must be a numeric/boolean array")
        if not np.isfinite(values).all():
            raise ValueError(f"{name} contains NaN or infinity")
        if name.endswith("_mask") and not np.isin(values, [0, 1]).all():
            raise ValueError(f"{name} must contain only boolean values")
    return state


def load_target_labels(path) -> dict[str, np.ndarray]:
    """Read only labels from a minimal or legacy full target NPZ.

    NPZ members are decompressed on access. Deliberately do not iterate through
    all members here: target ESP/steric/orbital arrays are not model inputs.
    Missing stereo is represented by zero plus a false mask, never inferred.
    This checks label integrity, not any unused physical arrays in the archive.
    """
    required = ("be", "atomic_numbers", "atom_maps")
    with np.load(Path(path), allow_pickle=False) as archive:
        missing = set(required) - set(archive.files)
        if missing:
            raise ValueError(f"Missing target NPZ labels: {sorted(missing)}")
        target = {name: np.asarray(archive[name]).copy() for name in required}
        if "atom_stereo" in archive.files:
            target["atom_stereo"] = np.asarray(archive["atom_stereo"]).copy()
    n = len(validate_be(target["be"]))
    target.setdefault("atom_stereo", np.zeros(n, dtype=np.int64))
    for name in ("atomic_numbers", "atom_maps", "atom_stereo"):
        values = target[name]
        if values.shape != (n,) or values.dtype.kind not in "iu" or not np.isfinite(values).all():
            raise ValueError(f"Target {name} must have finite integer shape (N,)")
    if np.any(target["atomic_numbers"] <= 0):
        raise ValueError("Target atomic_numbers must be positive")
    if np.any(target["atom_maps"] <= 0) or len(np.unique(target["atom_maps"])) != n:
        raise ValueError("Target atom_maps must be unique positive integers")
    target["atom_stereo_mask"] = target["atom_stereo"] != 0
    return target


def _provenance(entry) -> dict:
    metadata = entry.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be an object")
    supplied = entry.get("label_provenance", metadata.get("label_provenance", {}))
    if isinstance(supplied, str):
        supplied = {"kind": supplied}
    if not isinstance(supplied, dict):
        raise ValueError("label_provenance must be an object or a textual kind")
    result = dict(supplied)
    result.setdefault("kind", "unspecified_step_annotation")
    result.setdefault("is_synthetic_negative", False)
    result.setdefault("is_experimental_failure", False)
    if any(not isinstance(result[key], bool) for key in ("is_synthetic_negative", "is_experimental_failure")):
        raise ValueError("Provenance evidence flags must be JSON booleans")
    if "synthetic" in str(result["kind"]).lower():
        result["is_synthetic_negative"] = True
    if result["is_synthetic_negative"] and result["is_experimental_failure"]:
        raise ValueError("A synthetic negative cannot be labelled an experimental failure")
    result["evidence_is_verified_by_loader"] = False
    return result


def _feasibility(entry, provenance: dict) -> tuple[int | None, bool]:
    """Expose explicit labels; never invent experimental negatives or positives.

    The evidence whitelist is intentionally narrow for the first interface.
    A true mask authorizes supervised use according to the supplied provenance;
    the loader cannot independently verify the experimental evidence itself.
    """
    label = entry.get("feasibility_label")
    if label is None:
        return None, False
    if isinstance(label, bool) or not isinstance(label, (int, float)) or label not in (0, 1):
        raise ValueError("feasibility_label must be explicit numeric 0, 1, or null")
    label = int(label)
    kind = str(provenance.get("kind", "")).strip().lower()
    expected = {"experimental_success": 1, "experimental_failure": 0}
    supervised = kind in expected and not provenance["is_synthetic_negative"]
    if supervised and label != expected[kind]:
        raise ValueError("feasibility_label contradicts experimental success/failure provenance")
    if supervised and kind == "experimental_success" and provenance["is_experimental_failure"]:
        raise ValueError("Experimental success provenance also claims experimental failure")
    return label, supervised


def _extra_conditions(entry):
    """Optional numeric conditions require explicit missingness; no inference."""
    values, mask = entry.get("conditions"), entry.get("condition_mask")
    if values is None:
        if mask is not None:
            raise ValueError("condition_mask supplied without conditions")
        return {}
    values, mask = np.asarray(values), np.asarray(mask)
    if values.ndim != 1 or values.dtype.kind not in "iuf":
        raise ValueError("conditions must be a numeric vector")
    if mask.shape != values.shape or not np.isin(mask, (0, 1)).all():
        raise ValueError("conditions require a matching explicit boolean condition_mask")
    mask = mask.astype(bool)
    if not np.isfinite(values[mask]).all():
        raise ValueError("Known conditions must be finite")
    return {"conditions": np.where(mask, values, 0).astype(np.float32), "condition_mask": mask}

def _adapt(entry: dict, base: Path) -> dict:
    if not isinstance(entry, dict):
        raise ValueError("Manifest row must be a JSON object")
    source = load_state(_relative_path(base, entry.get("source")))
    target = load_target_labels(_relative_path(base, entry.get("target")))
    maps = source["atom_maps"]
    if set(map(int, maps)) != set(map(int, target["atom_maps"])):
        raise ValueError("Source and target atom-map inventories differ")
    target_indices = {int(value): index for index, value in enumerate(target["atom_maps"])}
    order = np.asarray([target_indices[int(value)] for value in maps])
    if not np.array_equal(source["atomic_numbers"], target["atomic_numbers"][order]):
        raise ValueError("Source/target atomic elements differ for the same atom_map")
    target_be = target["be"][np.ix_(order, order)].copy()
    target_stereo = target["atom_stereo"][order].copy()
    target_stereo_mask = target["atom_stereo_mask"][order].copy()
    event = extract_edits(source["be"], target_be)
    raw_temperature = entry.get("temperature_kelvin")
    if raw_temperature is not None:
        if isinstance(raw_temperature, bool) or not isinstance(raw_temperature, (int, float)):
            raise ValueError("temperature_kelvin must be numeric Kelvin or null")
        if not np.isfinite(raw_temperature) or raw_temperature <= 0:
            raise ValueError("Known temperature_kelvin must be finite and positive")
    status = event.status
    if status == "unchanged" and np.any(target_stereo_mask & (source["atom_stereo"] != target_stereo)):
        status = "stereo_changed"
    if entry.get("is_stop_label") is not None and not isinstance(entry["is_stop_label"], bool):
        raise ValueError("is_stop_label must be an explicitly provided boolean or null")
    provenance = _provenance(entry)
    feasibility_label, feasibility_mask = _feasibility(entry, provenance)
    return {"source": source, "target_be": target_be, "target_stereo": target_stereo,
            "target_stereo_mask": target_stereo_mask,
            "atom_maps": maps.copy(), "condition": {"temperature_kelvin": float(raw_temperature or 0.0),
            "temperature_mask": raw_temperature is not None}, "label_provenance": provenance,
            "feasibility_label": feasibility_label, "feasibility_mask": feasibility_mask,
            "event": event, "status": status, "is_stop_label": entry.get("is_stop_label"),
            "sequence_id": str(entry.get("sequence_id", "")),
            "reaction_smiles": str(entry.get("reaction_smiles", "")),
            "feature_provenance": {"adapter": "synart_mech_legacy_npz_v1", "recomputed": False}} | _extra_conditions(entry)


class ReactionDataset:
    """Small byte-offset index; NPZs load only when a record is requested."""

    def __init__(self, manifest):
        self.manifest = Path(manifest).resolve()
        self._offsets = array("Q")
        with self.manifest.open("rb") as stream:
            while True:
                position = stream.tell()
                line = stream.readline()
                if not line:
                    break
                text = line.removeprefix(b"\xef\xbb\xbf").strip()
                if text and not text.startswith(b"#"):
                    self._offsets.append(position)

    def __len__(self):
        return len(self._offsets)

    def _entry(self, index):
        with self.manifest.open("rb") as stream:
            stream.seek(self._offsets[index])
            return json.loads(stream.readline().decode("utf-8-sig"))

    def __getitem__(self, index):
        weight = 1.0
        if isinstance(index, tuple):
            if len(index) != 2:
                raise TypeError("Weighted dataset index must be (index, weight)")
            index, weight = index
        if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
            raise TypeError("Dataset index must be an integer")
        if isinstance(weight, (bool, np.bool_)) or not isinstance(weight, (int, float, np.integer, np.floating)) or not np.isfinite(weight) or weight < 0:
            raise ValueError("Sample weight must be finite and nonnegative")
        index = int(index)
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError("Dataset index out of range")
        result = _adapt(self._entry(index), self.manifest.parent)
        result["_record_index"] = index
        result["_sample_weight"] = float(weight)
        return result

    def atom_counts(self, cache_path=None, limit=None):
        """Read only each source's atomic_numbers.npy header, never its tensors.

        Optional NPZ sidecar is keyed by manifest SHA256, byte size and record
        count. Source archives must be immutable while reusing this cache;
        rebuild it if NPZ files were replaced without changing the manifest.
        Writers use atomic replacement. Under DDP, rank 0 should build first,
        then other ranks may read after the caller's barrier. No torch required.
        ``limit`` indexes only the requested manifest prefix.
        """
        if limit is not None and (isinstance(limit, (bool, np.bool_)) or not isinstance(limit, (int, np.integer)) or limit < 0):
            raise ValueError("limit must be a nonnegative integer or None")
        count = len(self) if limit is None else min(int(limit), len(self))
        cache = Path(cache_path).expanduser().resolve() if cache_path is not None else None
        if cache == self.manifest:
            raise ValueError("Atom-count cache must not overwrite the manifest")
        identity = None
        if cache is not None:
            digest = hashlib.sha256()
            with self.manifest.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            identity = {"manifest_sha256": digest.hexdigest(),
                        "manifest_size_bytes": self.manifest.stat().st_size,
                        "records_total": len(self)}
            if cache.is_file():
                try:
                    with np.load(cache, allow_pickle=False) as archive:
                        if "atomic_numbers" in archive.files or "be" in archive.files:
                            raise FileExistsError("Atom-count cache points to a molecular feature archive; choose a separate cache path")
                        matches = all(archive[key].item() == value for key, value in identity.items())
                        counts = np.asarray(archive["atom_counts"])
                        if (matches and counts.ndim == 1 and counts.dtype.kind in "iu"
                                and count <= len(counts) <= len(self) and np.all(counts > 0)):
                            return counts[:count].astype(np.int64, copy=True)
                except FileExistsError:
                    raise
                except (OSError, ValueError, TypeError, KeyError, EOFError, zipfile.BadZipFile):
                    pass  # Corrupt or obsolete index: rebuild from source headers.
        counts = np.empty(count, dtype=np.int64)
        for index in range(count):
            entry = self._entry(index)
            if not isinstance(entry, dict):
                raise ValueError(f"Manifest record {index} must be an object")
            path = _relative_path(self.manifest.parent, entry.get("source"))
            if cache == path:
                raise ValueError("Atom-count cache must not overwrite a source archive")
            try:
                counts[index] = read_npz_atom_count(path)
            except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as error:
                raise ValueError(f"Cannot index atom count at record {index}: {error}") from error
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache.with_name(".atom-index-" + uuid.uuid4().hex + ".tmp")
            try:
                with temporary.open("wb") as stream:
                    np.savez_compressed(stream, atom_counts=counts, **identity)
                os.replace(temporary, cache)
            finally:
                temporary.unlink(missing_ok=True)
        return counts


def read_npz_atom_count(path):
    """Inspect a single ZIP member's NPY header; do not load its array payload.

    Reading the small compressed header can decompress bytes of that member,
    but ESP, steric, orbital and all other ZIP members are never opened.
    This is a size index, not the full load_state integrity/chemical audit.
    """
    with zipfile.ZipFile(Path(path), "r") as archive:
        with archive.open("atomic_numbers.npy", "r") as stream:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError(f"Unsupported atomic_numbers NPY header version {version}; re-export as numeric NPY v1/v2")
    if len(shape) != 1 or shape[0] < 1 or dtype.kind not in "iu" or dtype.hasobject:
        raise ValueError("atomic_numbers header must describe a positive-length integer vector")
    return int(shape[0])

def load_record(manifest, index=0) -> dict:
    """Convenient one-off reader; reuse ReactionDataset for repeated access."""
    return ReactionDataset(manifest)[index]


def audit_dataset(manifest, limit=None) -> dict:
    dataset = ReactionDataset(manifest)
    if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit < 0):
        raise ValueError("limit must be a nonnegative integer or None")
    count = len(dataset) if limit is None else min(limit, len(dataset))
    report = {"manifest": str(dataset.manifest), "records_total": len(dataset),
              "records_checked": count, "records_valid": 0, "records_invalid": 0,
              "known_temperatures": 0, "atoms_checked": 0, "known_stereo_atoms": 0,
              "unsupported_v1_element_atoms": 0, "open_shell_diagonal_atoms": 0,
              "feasibility_labels_present": 0, "supervised_feasibility_labels": {"0": 0, "1": 0},
              "max_atoms": 0, "max_event_edits": 0, "event_length_histogram": {},
              "v1_decoder_coverage": {
                  "scope": "decoder limits only; these are not universal chemistry rules",
                  "max_diagonal": 8, "max_offdiagonal": 3,
                  "source_diagonal_entries_above_8": 0, "target_diagonal_entries_above_8": 0,
                  "source_unique_bonds_above_3": 0, "target_unique_bonds_above_3": 0,
                  "source_out_of_bounds_records": 0, "target_out_of_bounds_records": 0,
                  "either_side_out_of_bounds_records": 0},
              "statuses": {}, "modality_valid_atoms": {key: 0 for key in _MODALITIES},
              "geometry_valid_atoms": 0, "errors": [], "errors_truncated": False,
              "scope": "source feature integrity and target label readability/alignment/bookkeeping; not target physical arrays or chemical feasibility"}
    for index in range(count):
        try:
            item = dataset[index]
            source = item["source"]
            report["records_valid"] += 1
            report["max_atoms"] = max(report["max_atoms"], len(source["be"]))
            event_length = len(item["event"].edits)
            report["max_event_edits"] = max(report["max_event_edits"], event_length)
            event_bin = str(event_length)
            report["event_length_histogram"][event_bin] = report["event_length_histogram"].get(event_bin, 0) + 1
            coverage = report["v1_decoder_coverage"]
            either_side = False
            for side, matrix in (("source", source["be"]), ("target", item["target_be"])):
                diagonal_over = int(np.count_nonzero(np.diag(matrix) > 8 + 1e-6))
                # BE is symmetric; count each offending bond once, not twice.
                bond_over = int(np.count_nonzero(np.triu(matrix, k=1) > 3 + 1e-6))
                coverage[side + "_diagonal_entries_above_8"] += diagonal_over
                coverage[side + "_unique_bonds_above_3"] += bond_over
                outside = bool(diagonal_over or bond_over)
                coverage[side + "_out_of_bounds_records"] += int(outside)
                either_side |= outside
            coverage["either_side_out_of_bounds_records"] += int(either_side)
            report["known_temperatures"] += int(item["condition"]["temperature_mask"])
            report["feasibility_labels_present"] += int(item["feasibility_label"] is not None)
            if item["feasibility_mask"]:
                report["supervised_feasibility_labels"][str(item["feasibility_label"])] += 1
            report["atoms_checked"] += len(source["be"])
            report["known_stereo_atoms"] += int(np.count_nonzero(source["atom_stereo"]))
            report["geometry_valid_atoms"] += int(np.count_nonzero(source["geometry_mask"]))
            report["open_shell_diagonal_atoms"] += int(np.count_nonzero(np.rint(np.diag(source["be"])).astype(np.int64) % 2))
            report["unsupported_v1_element_atoms"] += sum(int(z) not in V1_VALENCE_ELECTRONS for z in source["atomic_numbers"])
            report["statuses"][item["status"]] = report["statuses"].get(item["status"], 0) + 1
            for key in _MODALITIES:
                report["modality_valid_atoms"][key] += int(source[key + "_mask"].astype(bool).any(axis=1).sum())
        except (OSError, ValueError, TypeError, KeyError, IndexError, EOFError, zipfile.BadZipFile) as error:
            report["records_invalid"] += 1
            if len(report["errors"]) < 100:
                report["errors"].append({"record_index": index, "error_type": type(error).__name__, "message": str(error)})
            else:
                report["errors_truncated"] = True
    denominator = report["atoms_checked"]
    report["modality_coverage"] = {key: (value / denominator if denominator else None)
                                   for key, value in report["modality_valid_atoms"].items()}
    report["temperature_coverage"] = (report["known_temperatures"] / report["records_valid"]
                                      if report["records_valid"] else None)
    return report



