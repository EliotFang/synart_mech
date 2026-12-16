"""Streaming, read-only quality checks for prepared reaction records.

This extends the existing data adapter, rather than defining a new NPZ schema.
Only source physical arrays and target labels are read. Missing wavefunctions,
invalid bookkeeping and excluded model scope are never experimental negatives.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np

from .data import ReactionDataset, _adapt, _relative_path
from .ledger import V1_VALENCE_ELECTRONS, be_to_rdkit


def _positive_integer(value, name, *, zero=False):
    if isinstance(value, bool) or not isinstance(value, int) or value < (0 if zero else 1):
        raise ValueError(f"{name} must be {'nonnegative' if zero else 'positive'} integer")


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _issue(code, message, severity="error"):
    return {"code": code, "severity": severity, "message": message}


def _scope_issues(state, target_be=None):
    issues = []
    elements = state["atomic_numbers"]
    unsupported = sorted(set(map(int, elements)) - V1_VALENCE_ELECTRONS.keys())
    if unsupported:
        issues.append(_issue("unsupported_elements", f"Outside current main-group/spectator scope: Z={unsupported}"))
    for side, matrix in (("source", state["be"]), ("target", target_be)):
        if matrix is None:
            continue
        if np.any(np.rint(np.diag(matrix)).astype(np.int64) % 2):
            issues.append(_issue("open_shell", f"{side}: odd nonbonding electron population outside closed-shell scope"))
        if np.any(np.diag(matrix) > 8) or np.any(np.triu(matrix, k=1) > 3):
            issues.append(_issue("decoder_bounds", f"{side}: BE exceeds current decoder diagonal <=8 or bond order <=3"))
    return issues


def _feature_issues(state, require_complete):
    issues = []
    names = ("steric", "esp", "orbital")
    masks = {name: state[name + "_mask"].astype(bool) for name in names}
    observed = np.column_stack([masks[name].any(axis=1) for name in names])
    if not np.array_equal(observed, state["modality_mask"].astype(bool)):
        issues.append(_issue("modality_mask_mismatch", "modality_mask must equal token presence in steric, ESP, orbital order"))
    geometry = state["geometry_mask"].astype(bool)
    quality = state["frame_quality"]
    if quality.dtype.kind not in "iu" or not np.isin(quality, [0, 1, 2]).all():
        issues.append(_issue("frame_quality", "frame_quality must be integer 0, 1 or 2"))
    if np.any((quality > 0) & ~geometry):
        issues.append(_issue("geometry_mask_mismatch", "A defined local frame requires a valid geometry"))
    if np.any(observed.any(axis=1) & ~geometry):
        issues.append(_issue("geometry_mask_mismatch", "Physical tokens claim atoms without valid geometry"))
    frame_atoms = (quality > 0) & geometry
    if np.any(frame_atoms):
        frames = state["frames"][frame_atoms]
        gram = np.einsum("aji,ajk->aik", frames, frames)
        if not np.allclose(gram, np.eye(3), atol=2e-5, rtol=0) or not np.allclose(np.linalg.det(frames), 1, atol=2e-5, rtol=0):
            issues.append(_issue("invalid_local_frame", "Defined local frames must be orthonormal and right-handed"))
    direction = state["orbital_direction_mask"].astype(bool)
    if np.any(direction & ~(masks["orbital"] & (quality[:, None] == 2) & geometry[:, None])):
        issues.append(_issue("orbital_direction_mask", "Orbital directions require valid orbital tokens and a quality-2 frame"))
    components = state["component_id"]
    if np.any(components < 0):
        issues.append(_issue("component_id", "component_id must contain nonnegative integers"))
    different = components[:, None] != components[None, :]
    if np.any((state["be"] > 0) & different):
        issues.append(_issue("component_bonds", "A covalent bond crosses declared independent fragments"))
    severity = "error" if require_complete else "warning"
    for component in np.unique(components):
        selection = components == component
        missing = []
        if not geometry[selection].all():
            missing.append("geometry")
        # Buried atoms legitimately have no exposed ESP points. Require some
        # ESP points per fragment, not points around every individual atom.
        for name in names:
            present = masks[name][selection].any(axis=1)
            complete = present.any() if name == "esp" else present.all()
            if not complete:
                missing.append(name)
        if missing:
            issues.append(_issue("incomplete_modalities", f"Fragment {int(component)} missing {', '.join(missing)}", severity))
    return issues


def _metadata_issues(path, state, require_metadata, verify_hash):
    """Check original preprocess and aligned bridge sidecars without raw files."""
    sidecar = path.with_suffix(".json")
    if not sidecar.is_file():
        return [_issue("metadata_missing", "No adjacent JSON: computation provenance/convergence unverified", "error" if require_metadata else "warning")], "unverified"
    if not sidecar.resolve().is_relative_to(path.parent.resolve()):
        return [_issue("metadata_path", "Sidecar symlink escapes source directory")], "invalid"
    try:
        outer = json.loads(sidecar.read_text(encoding="utf-8-sig"))
        if not isinstance(outer, dict):
            raise ValueError("Sidecar must be a JSON object")
        metadata = outer.get("backend_metadata", outer)
        if not isinstance(metadata, dict):
            raise ValueError("backend_metadata must be an object")
        issues = []
        expected = outer.get("output_npz_sha256") if "backend_metadata" in outer else outer.get("npz_sha256")
        if verify_hash:
            if not expected:
                issues.append(_issue("hash_missing", "Sidecar has no output NPZ SHA256", "warning"))
            elif not isinstance(expected, str) or expected.lower() != _sha256(path):
                issues.append(_issue("hash_mismatch", "Source NPZ SHA256 differs from sidecar"))
        fragments = metadata.get("fragments", [])
        if not isinstance(fragments, list) or not all(isinstance(item, dict) for item in fragments):
            raise ValueError("fragments must be a list of objects")
        failed = (metadata.get("status") not in ("complete",)
                  or bool(metadata.get("has_masked_failures")) or bool(metadata.get("failures")))
        failed |= any(item.get("status") != "complete" or bool(item.get("failure")) for item in fragments)
        failed |= any(isinstance(item.get("xtb"), dict) and item["xtb"].get("status") != "complete" for item in fragments)
        if failed:
            issues.append(_issue("physics_failed", "Sidecar records unfinished/failed/masked physics; complete file status alone is insufficient"))
        maps = state["atom_maps"]
        if metadata.get("atom_maps") is not None and sorted(metadata["atom_maps"]) != sorted(maps.tolist()):
            issues.append(_issue("metadata_atom_maps", "Sidecar atom inventory differs from source NPZ"))
        coverage = []
        for fragment in fragments:
            fragment_maps = fragment.get("atom_maps")
            if fragment_maps is None:
                issues.append(_issue("fragment_maps_missing", "Fragment atom-map alignment not verifiable", "warning"))
                continue
            if not isinstance(fragment_maps, list) or len(set(fragment_maps)) != len(fragment_maps) or not set(fragment_maps).issubset(set(maps.tolist())):
                issues.append(_issue("metadata_atom_maps", "Fragment atom maps are duplicated or absent from source"))
                continue
            coverage.extend(fragment_maps)
            indices = np.flatnonzero(np.isin(maps, fragment_maps))
            xtb = fragment.get("xtb")
            if not isinstance(xtb, dict):
                issues.append(_issue("xtb_diagnostic_missing", "Fragment has no xTB convergence/spin diagnostic", "error" if require_metadata else "warning"))
                continue
            if xtb.get("unpaired_electrons", 0) != 0:
                issues.append(_issue("open_shell", "xTB diagnostic declares unpaired electrons outside restricted orbital scope"))
            if xtb.get("charge") is not None and all(int(z) in V1_VALENCE_ELECTRONS for z in state["atomic_numbers"][indices]):
                charge = sum(V1_VALENCE_ELECTRONS[int(z)] for z in state["atomic_numbers"][indices]) - float(state["be"][np.ix_(indices, indices)].sum())
                if xtb["charge"] != charge:
                    issues.append(_issue("charge_mismatch", "Fragment xTB charge differs from BE electron ledger"))
        if fragments and sorted(coverage) != sorted(maps.tolist()):
            issues.append(_issue("metadata_atom_maps", "Fragment metadata does not cover every source atom exactly once"))
        if not fragments:
            issues.append(_issue("fragment_diagnostics_missing", "No fragment-level computation evidence", "error" if require_metadata else "warning"))
        status = "failed" if any(item["severity"] == "error" for item in issues) else ("unverified" if issues else "metadata_checked")
        return issues, status
    except (OSError, ValueError, TypeError, KeyError, UnicodeError) as error:
        return [_issue("metadata_invalid", f"{type(error).__name__}: {error}")], "invalid"


def _new_destination(value, name):
    if value is None:
        return None
    path = Path(value).expanduser().resolve()
    if path.exists():
        raise FileExistsError(f"{name} must be a new file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def audit_prepared(manifest, limit=None, *, max_atoms=256, max_event_edits=32,
                   require_complete_modalities=True, require_metadata=False,
                   verify_hash=True, check_rdkit=False, clean_manifest=None,
                   report_path=None, max_issues=1000):
    """Audit all records or a prefix without recomputation, training or mutation.

    Returns JSON-serializable counts and classified issues. ``records_valid``
    means accepted by the selected integrity/scope policy, not experimentally
    feasible or independently validated quantum chemistry. Missing legacy
    metadata remains explicitly unverified unless ``require_metadata`` rejects
    it. Masked computational failures are errors even in missing-modality mode.

    A new clean manifest contains only checked, accepted observations, including
    duplicates. It never includes unexamined rows when limit is set. Its folder
    must contain all source paths (same folder or an ancestor of the original
    manifest folder); relative paths are rebased without copying NPZ files.
    Neither clean manifests nor reports overwrite existing files.
    """
    if limit is not None:
        _positive_integer(limit, "limit", zero=True)
    _positive_integer(max_atoms, "max_atoms")
    _positive_integer(max_event_edits, "max_event_edits", zero=True)
    _positive_integer(max_issues, "max_issues", zero=True)
    for name, value in (("require_complete_modalities", require_complete_modalities), ("require_metadata", require_metadata), ("verify_hash", verify_hash), ("check_rdkit", check_rdkit)):
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be boolean")
    if check_rdkit:
        try:
            from rdkit import Chem  # noqa: F401; fail once, not once per record.
        except ImportError as error:
            raise RuntimeError("check_rdkit requires RDKit; no package was installed") from error
    dataset = ReactionDataset(manifest)
    clean = _new_destination(clean_manifest, "clean_manifest")
    report_file = _new_destination(report_path, "report_path")
    if clean and (not dataset.manifest.parent.is_relative_to(clean.parent)):
        raise ValueError("clean_manifest must be in the original manifest folder or an ancestor; feature paths cannot escape it")
    if clean is not None and clean == report_file:
        raise ValueError("clean_manifest and report_path must differ")
    count = len(dataset) if limit is None else min(limit, len(dataset))
    report = {"schema": "synart_mech_prepared_audit_v1", "manifest": str(dataset.manifest),
              "records_total": len(dataset), "records_checked": count, "records_unchecked": len(dataset) - count,
              "records_valid": 0, "records_invalid": 0, "records_with_warnings": 0,
              "scope": "source physics integrity/provenance and target labels; not experimental feasibility, target physics, or independent quantum validation",
              "policy": {"max_atoms": max_atoms, "max_event_edits": max_event_edits,
                         "require_complete_modalities": require_complete_modalities,
                         "require_metadata": require_metadata, "verify_hash": verify_hash, "check_rdkit": check_rdkit},
              "max_atoms_observed": 0, "max_event_edits_observed": 0,
              "modality_valid_atoms": {name: 0 for name in ("steric", "esp", "orbital")},
              "atoms_checked": 0, "error_counts": {}, "warning_counts": {}, "physics_status_counts": {},
              "issues": [], "issues_truncated": False, "issues_total": 0,
              "clean_manifest": str(clean) if clean else None, "clean_records": 0,
              "labels_created": 0, "experimental_failure_inferred_from_computation": False}
    errors, warnings, physics = Counter(), Counter(), Counter()
    temporary = None
    output = None
    try:
        if clean:
            descriptor, name = tempfile.mkstemp(prefix=".quality-", suffix=".jsonl", dir=clean.parent)
            temporary = Path(name)
            output = os.fdopen(descriptor, "w", encoding="utf-8", newline="\n")
        for index in range(count):
            entry = None
            issues = []
            try:
                entry = dataset._entry(index)
                item = _adapt(entry, dataset.manifest.parent)
                state = item["source"]
                n, edits = len(state["be"]), len(item["event"].edits)
                report["max_atoms_observed"] = max(report["max_atoms_observed"], n)
                report["max_event_edits_observed"] = max(report["max_event_edits_observed"], edits)
                report["atoms_checked"] += n
                for modality in report["modality_valid_atoms"]:
                    report["modality_valid_atoms"][modality] += int(state[modality + "_mask"].astype(bool).any(axis=1).sum())
                if n > max_atoms:
                    issues.append(_issue("max_atoms", f"{n} atoms exceed configured {max_atoms}; no truncation was performed"))
                if edits > max_event_edits:
                    issues.append(_issue("max_event_edits", f"{edits} edits exceed configured {max_event_edits}; label was not truncated"))
                issues.extend(_scope_issues(state, item["target_be"]))
                issues.extend(_feature_issues(state, require_complete_modalities))
                path = _relative_path(dataset.manifest.parent, entry["source"])
                metadata_issues, status = _metadata_issues(path, state, require_metadata, verify_hash)
                issues.extend(metadata_issues)
                physics[status] += 1
                if check_rdkit:
                    for side, be in (("source", state["be"]), ("target", item["target_be"])):
                        try:
                            be_to_rdkit(be, state["atomic_numbers"], state["atom_maps"])
                        except Exception as error:
                            issues.append(_issue("valence_sanitization", f"{side}: {type(error).__name__}: {error}"))
            except (OSError, ValueError, TypeError, KeyError, IndexError, EOFError, UnicodeError, zipfile.BadZipFile) as error:
                issues.append(_issue("schema_or_alignment", f"{type(error).__name__}: {error}"))
                physics["not_checked"] += 1
            invalid = any(issue["severity"] == "error" for issue in issues)
            report["records_invalid" if invalid else "records_valid"] += 1
            report["records_with_warnings"] += int(any(issue["severity"] == "warning" for issue in issues))
            for issue in issues:
                (errors if issue["severity"] == "error" else warnings)[issue["code"]] += 1
                report["issues_total"] += 1
                if len(report["issues"]) < max_issues:
                    report["issues"].append({"record_index": index, "source": entry.get("source") if isinstance(entry, dict) else None,
                                             "row_id": entry.get("_row_id") if isinstance(entry, dict) else None, **issue})
                else:
                    report["issues_truncated"] = True
            if output is not None and not invalid:
                copied = dict(entry)
                for side in ("source", "target"):
                    copied[side] = _relative_path(dataset.manifest.parent, entry[side]).relative_to(clean.parent).as_posix()
                output.write(json.dumps(copied, ensure_ascii=False, allow_nan=False) + "\n")
                report["clean_records"] += 1
        if output:
            output.close()
            output = None
            # Exclusive creation also protects against another audit finishing
            # at the same destination between initial check and final commit.
            with clean.open("xb") as destination, temporary.open("rb") as source:
                shutil.copyfileobj(source, destination)
    finally:
        if output:
            output.close()
        if temporary:
            temporary.unlink(missing_ok=True)
    report.update(error_counts=dict(errors), warning_counts=dict(warnings), physics_status_counts=dict(physics))
    report["complete_audit"] = count == len(dataset)
    report["accepted_all_checked"] = report["records_invalid"] == 0
    if report_file:
        with report_file.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
    return report
