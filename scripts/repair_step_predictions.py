#!/usr/bin/env python3
"""Repair existing single-step predictions offline; never read reaction answers.

The shared electronic-state repair is applied to source/candidate SMILES only.
Original candidate slots and scores are retained. Only a unique repair is
adopted; alternatives and protonation suggestions are diagnostic, not predictions.
No neural model, checkpoint, xTB calculation, or feature preparation is invoked.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.metadata
import io
import json
from collections import Counter
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VERSION = "synart_offline_electronic_repair_v3.0"


def repair_candidate(*args, **kwargs):
    # Lazy import keeps --help and wrapper-only tests independent of chemistry
    # runtimes, and never imports the model or Torch.
    from synart_mech.electronic_repair import repair_candidate as implementation
    return implementation(*args, **kwargs)


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _check_paths(input_path, output_path, report_path, annotations_path):
    inputs = [input_path] + ([annotations_path] if annotations_path else [])
    outputs = [output_path, report_path]
    resolved = [p.resolve() for p in outputs]
    if len(set(resolved)) != len(resolved):
        raise ValueError("output and report must be different files")
    if set(resolved) & {p.resolve() for p in inputs}:
        raise ValueError("output/report must not overwrite input or annotations")
    for path in outputs:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Choose a fresh output/report path: {path}")


def _load_rows(raw):
    rows = []
    row_ids, line_ids = set(), set()
    for physical_line, text in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        if not text.strip():
            continue
        try:
            row = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid prediction JSON at input line {physical_line}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Prediction line {physical_line} must be an object")
        if "offline_repair" in row:
            raise ValueError("Input already has offline_repair metadata; use original predictions")
        row_id, line = row.get("row_id"), row.get("gt_line_number")
        if row_id is None and line is None:
            raise ValueError(f"Prediction line {physical_line} has no stable sample identity")
        if row_id is not None:
            if not isinstance(row_id, str) or not row_id or row_id in row_ids:
                raise ValueError(f"Invalid/duplicate row_id at input line {physical_line}")
            row_ids.add(row_id)
        if line is not None:
            if isinstance(line, bool) or not isinstance(line, int) or line < 1 or line in line_ids:
                raise ValueError(f"Invalid/duplicate gt_line_number at input line {physical_line}")
            line_ids.add(line)
        candidates = row.get("candidates")
        if candidates is not None and (not isinstance(candidates, list)
                                      or any(not isinstance(c, dict) for c in candidates)):
            raise ValueError(f"candidates at input line {physical_line} must be a list of objects")
        rows.append(row)
    if not rows:
        raise ValueError("Prediction input contains no records")
    return rows


def _read_annotations(path, rows):
    """Read human review ONLY after repair; labels are never accuracy or inputs."""
    raw = path.read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    required = {"gt_line_number", "model", "manual_label", "note"}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError("Annotation CSV needs gt_line_number, model, manual_label and note")
    by_line = {r["gt_line_number"]: r for r in rows if r.get("gt_line_number") is not None}
    index, unmatched, labels, seen = [], [], Counter(), set()
    ignored_other_models = 0
    for entry in reader:
        if (entry.get("model") or "").strip().casefold() != "synart":
            ignored_other_models += 1
            continue
        try:
            line = int(entry["gt_line_number"])
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid gt_line_number in annotation CSV") from exc
        if line < 1 or line in seen:
            raise ValueError("Invalid/duplicate Synart line in annotation CSV")
        seen.add(line)
        label = (entry.get("manual_label") or "").strip()
        note = entry.get("note") or ""
        labels[label or "unreviewed"] += 1
        item = {"gt_line_number": line, "model": "Synart",
                "manual_label": label, "note": note}
        row = by_line.get(line)
        if row is None:
            unmatched.append(item)
            continue
        sequence = (entry.get("sequence_id") or "").strip()
        if sequence and row.get("sequence_id") is not None and sequence != str(row["sequence_id"]):
            raise ValueError(f"Annotation sequence_id mismatch at gt_line_number {line}")
        item.update(row_id=row.get("row_id"), sequence_id=row.get("sequence_id"))
        if label or note.strip():
            index.append(item)
    return {"file_name": path.name, "sha256": _sha256(raw),
            "scope": "human review labels only; not measured prediction accuracy",
            "used_for_repair": False, "labels": dict(labels),
            "ignored_other_models": ignored_other_models,
            "review_index": index, "unmatched_annotations": unmatched}


def run_file(input_path, output_path, report_path, *, annotations_path=None,
             max_variants=128, max_assignments=128, max_search_nodes=20000,
             max_alternatives=4, suggest_protonation=True, bond_templates=True):
    input_path, output_path, report_path = map(Path, (input_path, output_path, report_path))
    annotations_path = Path(annotations_path) if annotations_path is not None else None
    _check_paths(input_path, output_path, report_path, annotations_path)
    settings = dict(max_variants=max_variants, max_assignments=max_assignments,
                    max_search_nodes=max_search_nodes, max_alternatives=max_alternatives,
                    suggest_protonation=suggest_protonation, bond_templates=bond_templates)
    for name in ("max_variants", "max_assignments", "max_search_nodes", "max_alternatives"):
        value = settings[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    started = time.perf_counter()
    code_paths = {"script": Path(__file__),
                  "repair": ROOT / "synart_mech" / "electronic_repair.py",
                  "validation": ROOT / "synart_mech" / "electronic_state.py",
                  "ledger": ROOT / "synart_mech" / "ledger.py"}
    code_hashes = {key: _sha256(path.read_bytes()) for key, path in code_paths.items()}
    raw = input_path.read_bytes()
    rows = _load_rows(raw)
    counts, empty, outputs = Counter(), [], []
    for row in rows:
        out = copy.deepcopy(row)
        counts["rows"] += 1
        out["offline_repair"] = {"version": VERSION, "ranking": "original_slots_unchanged",
                                 "source_only": True, "target_used": False,
                                 "annotations_used_for_repair": False}
        candidates = out.get("candidates") or []
        if not candidates:
            counts["rows_without_candidates"] += 1
            empty.append({k: row.get(k) for k in
                          ("row_id", "gt_line_number", "sequence_id", "status", "error", "rejected")})
            out["offline_repair"]["status"] = "no_candidate_to_repair"
        modified = False
        source = row.get("source")
        for rank, candidate in enumerate(candidates, 1):
            counts["candidates"] += 1
            original = candidate.get("smiles")
            if not isinstance(source, str) or not source.strip():
                result = {"status": "input_error", "selected_smiles": None, "alternatives": [],
                          "diagnostics": {"reason": "missing_source_smiles"},
                          "protonation_suggestions": []}
            else:
                result = repair_candidate(original, source_smiles=source, **settings)
            if not isinstance(result, dict) or not isinstance(result.get("status"), str):
                raise RuntimeError("Electronic repair returned an invalid result contract")
            status = result["status"]
            candidate["original_smiles"] = original
            candidate["original_rank"] = rank
            candidate["repair"] = result
            candidate["scores_apply_to"] = "original_smiles"
            counts["candidate_" + status] += 1
            suggestions = result.get("protonation_suggestions") or []
            counts["protonation_suggestions"] += len(suggestions)
            counts["candidates_with_protonation_suggestions"] += int(bool(suggestions))
            if status == "repaired_unique":
                selected = result.get("selected_smiles")
                if not isinstance(selected, str) or not selected.strip():
                    raise RuntimeError("repaired_unique must contain a nonempty selected_smiles")
                candidate["smiles"] = selected
                modified |= selected != original
                counts["adopted_candidates"] += 1
        counts["rows_with_adopted_repair"] += int(modified)
        outputs.append(out)

    # No annotation file is opened until ALL chemical decisions are complete.
    # Human labels/notes are a report-only review index, not prediction metadata
    # or a target that could be used to select an alternative candidate.
    annotations = _read_annotations(annotations_path, rows) if annotations_path else None
    try:
        rdkit_version = importlib.metadata.version("rdkit")
    except importlib.metadata.PackageNotFoundError:
        rdkit_version = None
    if any(_sha256(path.read_bytes()) != code_hashes[key] for key, path in code_paths.items()):
        raise RuntimeError("Repair code changed during execution; rerun with a stable source tree")
    report = {"version": VERSION, "rdkit_version": rdkit_version,
              "input_name": input_path.name, "input_sha256": _sha256(raw),
              "script_sha256": code_hashes["script"],
              "core_sha256": code_hashes["repair"], "code_sha256": code_hashes,
              "settings": settings, "stats": dict(counts), "rows_without_candidates": empty,
              "elapsed_seconds": round(time.perf_counter() - started, 3),
              "annotations": annotations,
              "notes": ["No GT read and no model or feature computation.",
                        "Only repaired_unique is adopted; alternatives remain diagnostic.",
                        "Original candidate slots and score values are preserved.",
                        "Scores apply to original_smiles, not probabilities of repaired structures.",
                        "Empty/error records are retained; no predictions are fabricated.",
                        "Human review labels are not accuracy and never guide repairs."]}
    # Serialize first so invalid numbers or a broken core contract cannot leave
    # an apparently successful, partially serialized result. Exclusive opens
    # also protect against another process creating these paths in the meantime.
    output_text = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in outputs)
    output_raw = output_text.encode("utf-8")
    report["output_sha256"] = _sha256(output_raw)
    report_text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(output_text)
    with report_path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(report_text)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Original prediction JSONL")
    parser.add_argument("--output", type=Path, required=True, help="Fresh repaired JSONL path")
    parser.add_argument("--report", type=Path, required=True, help="Fresh JSON audit report path")
    parser.add_argument("--annotations", type=Path,
                        help="Optional review CSV; read after repairs, never used for selection")
    parser.add_argument("--max-variants", type=int, default=128)
    parser.add_argument("--max-assignments", type=int, default=128)
    parser.add_argument("--max-search-nodes", type=int, default=20000)
    parser.add_argument("--max-alternatives", type=int, default=4)
    parser.add_argument("--no-protonation-suggestions", action="store_true")
    parser.add_argument("--no-bond-templates", action="store_true")
    args = parser.parse_args(argv)
    report = run_file(args.input, args.output, args.report, annotations_path=args.annotations,
                      max_variants=args.max_variants, max_assignments=args.max_assignments,
                      max_search_nodes=args.max_search_nodes, max_alternatives=args.max_alternatives,
                      suggest_protonation=not args.no_protonation_suggestions,
                      bond_templates=not args.no_bond_templates)
    print(json.dumps({"version": report["version"], "stats": report["stats"],
                      "elapsed_seconds": report["elapsed_seconds"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
