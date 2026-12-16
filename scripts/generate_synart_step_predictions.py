#!/usr/bin/env python3
"""Export ID-bearing, source-only single-step predictions for common evaluation.

Uses the existing neural weights, loading a checkpoint once. A request
contains row_id and/or gt_line_number, source_smiles and source_npz (relative to
the request JSONL). Missing features are NOT calculated unless explicitly
requested. Target structures or target features are never passed to the model.
This is sequential inference, not a DDP or batched-throughput implementation.
"""
from __future__ import annotations

import argparse
import hashlib
import gzip
import json
import math
import os
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class InputError(ValueError):
    """A recoverable, identified request or source-feature error."""


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_requests(path):
    """Validate IDs before any inference. Malformed JSON cannot be safely aligned."""
    rows, seen_ids, seen_lines = [], set(), set()
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Request line {number}: invalid JSON; restore its original ID before running") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Request line {number}: expected an object")
            row_id, gt_line = row.get("row_id"), row.get("gt_line_number")
            if row_id is None and gt_line is None:
                raise ValueError(f"Request line {number}: row_id or gt_line_number is required")
            if row_id is not None:
                if not isinstance(row_id, str) or not row_id.strip() or row_id in seen_ids:
                    raise ValueError(f"Request line {number}: invalid or duplicate row_id")
                seen_ids.add(row_id)
            if gt_line is not None:
                if isinstance(gt_line, bool) or not isinstance(gt_line, int) or gt_line < 1 or gt_line in seen_lines:
                    raise ValueError(f"Request line {number}: invalid or duplicate gt_line_number")
                seen_lines.add(gt_line)
            # Do not carry target labels, features or arbitrary metadata forward.
            rows.append({key: row[key] for key in (
                "row_id", "gt_line_number", "sequence_id", "source_smiles",
                "source_npz", "temperature_kelvin") if key in row})
    if not rows:
        raise ValueError("No requests were supplied")
    return rows


def _temperature(row):
    value = row.get("temperature_kelvin")
    if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                              or not math.isfinite(value) or value <= 0):
        raise InputError("temperature_kelvin must be a positive finite number or null")
    return {"temperature_kelvin": value or 0, "temperature_mask": value is not None}


def source_record(row, *, request_dir, compute_source_features=False,
                  source_cache_dir=".cache/source", preprocess_config=None,
                  max_atoms=256, source_error_policy="error"):
    """Validate source SMILES against the NPZ before passing source-only arrays.

    BE is checked here only as an external identity ledger. Encoder inputs and
    single-source predict semantics are unchanged. Per-row data errors are
    wrapped explicitly; errors from model execution are never caught here.
    With ``source_error_policy='record'``, failures in source feature
    generation (for example xTB or ETKDG) are recorded as ``input_error`` and
    the row is skipped; model/OOM errors remain fatal.
    """
    import numpy as np
    from physics_backend.chemistry import smiles_to_be
    from synart_mech.data import load_state
    from synart_mech.preprocessing import mapped_source_smiles

    condition = _temperature(row)
    try:
        mapped = mapped_source_smiles(row.get("source_smiles"))
        expected = smiles_to_be(mapped)
    except ValueError as exc:
        raise InputError(f"Source SMILES: {exc}") from exc
    if len(expected["atom_maps"]) > max_atoms:
        raise InputError(f"Source has {len(expected['atom_maps'])} atoms including H; max_atoms={max_atoms}")

    filename = row.get("source_npz")
    if filename is not None:
        if not isinstance(filename, str) or not filename.strip():
            raise InputError("source_npz must be a nonempty NPZ filename")
        path = Path(filename.replace("\\", "/")).expanduser()
        if not path.is_absolute():
            path = Path(request_dir) / path
        if path.suffix.lower() != ".npz":
            raise InputError("source_npz must have the .npz suffix")
    elif compute_source_features:
        from synart_mech.preprocessing import prepare_source
        try:
            path = prepare_source(row["source_smiles"], source_cache_dir,
                                  config_path=preprocess_config)
        except Exception as exc:
            if source_error_policy == "record":
                raise InputError(
                    f"Source preprocessing failed: {type(exc).__name__}: {exc}"
                ) from exc
            raise
    else:
        raise InputError("Missing source_npz; attach existing source features by ID, or explicitly enable --compute-source-features")
    try:
        state = load_state(path)
    except (ValueError, FileNotFoundError, zipfile.BadZipFile, EOFError) as exc:
        raise InputError(f"Source NPZ: {exc}") from exc
    # Align only for comparison; keep every actual feature axis untouched.
    positions = {int(value): index for index, value in enumerate(state["atom_maps"])}
    if set(positions) != set(map(int, expected["atom_maps"])):
        raise InputError("Source NPZ atom maps do not match source_smiles")
    order = np.asarray([positions[int(value)] for value in expected["atom_maps"]])
    for name in ("atomic_numbers", "atom_stereo"):
        if not np.array_equal(state[name][order], expected[name]):
            raise InputError(f"Source NPZ {name} does not match source_smiles")
    if not np.array_equal(state["be"][np.ix_(order, order)], expected["be"]):
        raise InputError("Source NPZ BE does not match source_smiles; do not reuse another state's features")
    return {"source": state, "condition": condition}


def _supervision_options(saved):
    supervision = saved.get("supervision", {})
    def saw_both(name):
        counts = supervision.get(name, {})
        return all(counts.get(str(label), 0) > 0 for label in (0, 1))
    return {"enable_stop": saw_both("stop_labels_seen"),
            "enable_feasibility": saw_both("feasibility_labels_seen")}


def compact_candidates(candidates):
    """Keep ranks/scores, not N-by-N ledgers repeated for every candidate."""
    compact = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            compact.append(candidate)
            continue
        state = candidate.get("state", {})
        structure = state.get("structure", {}) if isinstance(state, dict) else {}
        smiles = structure.get("smiles", structure.get("mapped_smiles"))
        if structure.get("available") is False:
            smiles = None
        item = {key: candidate[key] for key in (
            "terminal", "policy_log_probability", "ranking_score", "weighted_score", "feasibility",
            "edits", "event_metadata")
            if key in candidate}
        item["smiles"] = smiles if isinstance(smiles, str) else candidate.get("smiles")
        if structure.get("available") and structure.get("mapped_smiles"):
            item["mapped_smiles"] = structure["mapped_smiles"]
        if isinstance(state, dict) and "electronic_validation" in state:
            item["electronic_validation"] = state["electronic_validation"]
        if structure.get("error"):
            item["structure_error"] = structure["error"]
        compact.append(item)
    return compact


def _diagnostics_path(output):
    """Default sidecar path for the complete electronic diagnostics."""
    name = Path(output).name
    if name.endswith(".jsonl"):
        name = name[:-6]
    return Path(output).with_name(name + ".diagnostics.jsonl.gz")


def _open_diagnostics(path):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "xt", encoding="utf-8", newline="\n")
    return path.open("x", encoding="utf-8", newline="\n")


def compact_prediction_result(result):
    """Return the legacy prediction schema for the main evaluation file.

    All electronic/repair diagnostics belong to the diagnostics sidecar. The
    main file keeps only the pre-electronic fields needed by the common
    evaluator and downstream top-k analysis.
    """
    row = {key: result[key] for key in (
        "row_id", "gt_line_number", "sequence_id", "schema", "source",
        "requests_sha256", "status", "search_settings", "attempts", "rejected", "error",
    ) if key in result}
    search_settings = row.get("search_settings")
    if isinstance(search_settings, dict):
        search_settings = dict(search_settings)
        search_settings.pop("electronic_constraints", None)
        row["search_settings"] = search_settings
    compacted_candidates = []
    for candidate in result.get("candidates", []):
        if not isinstance(candidate, dict):
            compacted_candidates.append(candidate)
            continue
        compacted_candidates.append({key: candidate[key] for key in (
            "terminal", "policy_log_probability", "ranking_score", "weighted_score",
            "feasibility", "smiles", "structure_error",
        ) if key in candidate})
    row["candidates"] = compacted_candidates
    return row


def export_predictions(rows, stream, model, saved, *, load_source, predict_one,
                       search_options=None, requests_sha256=None,
                       diagnostics_stream=None):
    """Testable orchestration; only InputError is recoverable, never model errors."""
    options = dict(search_options or {})
    if options.get("max_steps", 1) != 1:
        raise ValueError("Common single-step evaluation requires max_steps=1")
    options.update(max_steps=1, include_smiles=True, **_supervision_options(saved))
    counts = {"rows": 0, "ok": 0, "input_error": 0, "empty_candidates": 0}
    for row in rows:
        result = {key: row[key] for key in ("row_id", "gt_line_number", "sequence_id") if key in row}
        result.update(schema="synart_step_predictions_v1", source=row.get("source_smiles"),
                      requests_sha256=requests_sha256, candidates=[])
        try:
            record = load_source(row)
        except InputError as exc:
            result.update(status="input_error", error=str(exc))
            counts["input_error"] += 1
        else:
            # No blanket try/except: OOM, checkpoint, device and code failures
            # must terminate the job instead of masquerading as chemical misses.
            prediction = predict_one(model, record, **options)
            result.update(status="ok", candidates=compact_candidates(prediction["candidates"]),
                          search_settings=prediction.get("search_settings", {}),
                          attempts=prediction.get("attempts"), rejected=prediction.get("rejected", []))
            if "electronic_diagnostics" in prediction:
                result["electronic_diagnostics"] = prediction["electronic_diagnostics"]
            counts["ok"] += 1
            counts["empty_candidates"] += not bool(result["candidates"])
        if diagnostics_stream is not None:
            diagnostics_stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            diagnostics_stream.flush()
            result = compact_prediction_result(result)
        stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        counts["rows"] += 1
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--diagnostics-output",
        type=Path,
        help="complete diagnostic JSONL; default is <output-stem>.diagnostics.jsonl.gz",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--beam-width", type=int, default=5)
    parser.add_argument("--max-edits", type=int, default=12)
    parser.add_argument("--center-top-k", type=int, default=32)
    parser.add_argument("--edit-beam", type=int, default=8)
    parser.add_argument("--ranking-weight", type=float, default=1.0)
    parser.add_argument("--max-expansions", type=int, default=1000)
    parser.add_argument("--proposals-per-state", type=int)
    parser.add_argument("--max-atoms", type=int, default=256)
    parser.add_argument("--compute-source-features", action="store_true")
    parser.add_argument("--source-cache-dir", type=Path, default=Path(".cache/source"))
    parser.add_argument("--preprocess-config", type=Path)
    parser.add_argument(
        "--source-error-policy",
        choices=("error", "record"),
        default="error",
        help="error: abort on source feature failure; record: write input_error and continue",
    )
    parser.add_argument("--electronic-config", type=Path,
                        help="JSON electronic-state policy; omitted keeps the legacy off mode")
    args = parser.parse_args(argv)
    for name in ("beam_width", "max_edits", "center_top_k", "edit_beam", "max_expansions", "max_atoms"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.proposals_per_state is not None and args.proposals_per_state < 1:
        parser.error("--proposals-per-state must be positive")
    if not math.isfinite(args.ranking_weight) or args.ranking_weight < 0:
        parser.error("--ranking-weight must be finite and nonnegative")
    if args.preprocess_config and not args.compute_source_features:
        parser.error("--preprocess-config requires --compute-source-features")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("This exporter is single-process; do not launch it with multi-rank torchrun")
    summary_path = args.output.with_name(args.output.name + ".run.json")
    diagnostics_path = args.diagnostics_output or _diagnostics_path(args.output)
    if diagnostics_path.resolve() == args.output.resolve():
        parser.error("--diagnostics-output must differ from --output")
    if args.output.exists() or summary_path.exists() or diagnostics_path.exists():
        parser.error("Use a fresh output filename; line-count resume/overwrite is unsupported")
    rows = read_requests(args.requests)
    # Import/model allocation errors are deliberately outside row recovery.
    from synart_mech.learning import load_model
    from synart_mech.inference import predict
    model, saved = load_model(args.checkpoint, args.device)
    search = {key: getattr(args, key) for key in (
        "beam_width", "max_edits", "center_top_k", "edit_beam", "ranking_weight",
        "max_expansions", "proposals_per_state")}
    if args.electronic_config:
        from synart_mech.electronic_state import ElectronicConfig
        search["electronic_constraints"] = ElectronicConfig.from_mapping(
            json.loads(args.electronic_config.read_text(encoding="utf-8-sig"))).to_dict()
    digest = sha256_file(args.requests)
    metadata = {"schema": "synart_step_run_v1", "complete": False,
                "requests_sha256": digest, "checkpoint_sha256": sha256_file(args.checkpoint),
                "script_sha256": sha256_file(__file__), "requested_rows": len(rows),
                "device": args.device, "search_options": search, "max_atoms": args.max_atoms,
                "source_features_may_be_computed": args.compute_source_features,
                "target_used": False, "prediction_mode": "sequential_single_step",
                "output_mode": "legacy_main_with_diagnostics_sidecar",
                "diagnostics_output": str(diagnostics_path),
                "diagnostics_compressed": diagnostics_path.suffix == ".gz"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
    def load_source(row):
        return source_record(row, request_dir=args.requests.resolve().parent,
                             compute_source_features=args.compute_source_features,
                             source_cache_dir=args.source_cache_dir,
                             preprocess_config=args.preprocess_config,
                             max_atoms=args.max_atoms,
                             source_error_policy=args.source_error_policy)
    # A run sidecar remains complete=false on interruption. Never treat a
    # truncated output file as a completed model evaluation.
    with args.output.open("x", encoding="utf-8", newline="\n") as stream, \
            _open_diagnostics(diagnostics_path) as diagnostics, \
            summary_path.open("x", encoding="utf-8", newline="\n") as summary:
        json.dump(metadata, summary, ensure_ascii=False, indent=2, allow_nan=False)
        counts = export_predictions(rows, stream, model, saved, load_source=load_source,
                                    predict_one=predict, search_options=search,
                                    requests_sha256=digest,
                                    diagnostics_stream=diagnostics)
    metadata.update(complete=True, counts=counts)
    with summary_path.open("w", encoding="utf-8", newline="\n") as summary:
        json.dump(metadata, summary, ensure_ascii=False, indent=2, allow_nan=False)
        summary.write("\n")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
