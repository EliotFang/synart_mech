#!/usr/bin/env python3
"""Compare elementary-step predictions without loading either model.

Ground truth is ``source>>target|sequence_id`` text. JSONL predictions should
carry row_id or gt_line_number; source/target/sequence metadata is accepted only
when it identifies a unique row. Native FlowER output needs a genuine output-
order sidecar, or explicit --allow-positional (reported as unverified). Invalid
candidate slots and duplicate slots retain their rank. No model or xTB is run.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

from rdkit import Chem, rdBase
EVALUATOR_VERSION = "2.0.0"
CANDIDATE_POLICY = "original_rank_slots; invalid_and_duplicate_slots_retained; no_rank_promotion"
PARSER = Chem.SmilesParserParams()
PARSER.removeHs = False
PARSER.sanitize = True


def _stereo_policy(stereo):
    if stereo not in ("ignore", "preserve"):
        raise ValueError("stereo must be 'ignore' or 'preserve'")


def canonical_smiles(value, stereo="ignore"):
    """Normalize maps/H notation while preserving all components and isotopes."""
    _stereo_policy(stereo)
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        # Suppress parser diagnostics only within this call, not globally for
        # applications that import the evaluator.
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(value.strip(), PARSER)
        if molecule is None or molecule.GetNumAtoms() == 0:
            return None
        for atom in molecule.GetAtoms():
            atom.SetAtomMapNum(0)
        if stereo == "ignore":
            Chem.RemoveStereochemistry(molecule)
        molecule = Chem.AddHs(molecule)
        # isomericSmiles also controls isotope output. Keep it True even after
        # explicitly removing stereochemistry, otherwise isotopes disappear.
        return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True,
                                allHsExplicit=True)
    except (ValueError, RuntimeError, TypeError, OverflowError):
        return None


def product_side(reaction):
    if not isinstance(reaction, str) or reaction.count(">>") != 1:
        return None
    return reaction.split(">>", 1)[1]


def _data_lines(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            raw = line.rstrip("\r\n")
            if raw.strip() and not raw.lstrip().startswith("#"):
                yield line_number, raw


def _row_id(line_number, raw):
    return f"{line_number}:{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}"


def read_gt(path, stereo="ignore", invalid_policy="error"):
    """Read every non-comment observation, retaining invalid rows on request."""
    _stereo_policy(stereo)
    if invalid_policy not in ("error", "record"):
        raise ValueError("invalid_policy must be 'error' or 'record'")
    rows = []
    for line_number, raw in _data_lines(path):
        row = {"row_id": _row_id(line_number, raw), "line_number": line_number,
               "gt_line_number": line_number, "source": None, "target": None,
               "sequence_id": None, "source_canonical": None,
               "target_canonical": None, "valid": False, "error": None,
               "raw": raw}
        try:
            if "|" not in raw:
                raise ValueError("expected source>>target|sequence_id")
            # FlowER permits intervening annotation fields after the reaction.
            # The first field is the reaction, the last is the sequence ID.
            fields = raw.split("|")
            reaction, sequence = fields[0], fields[-1]
            row["sequence_id"] = sequence.strip()
            if not row["sequence_id"]:
                raise ValueError("sequence_id must not be empty")
            if reaction.count(">>") != 1:
                raise ValueError("expected exactly one >> separator")
            row["source"], row["target"] = (part.strip() for part in reaction.split(">>"))
            if not row["source"] or not row["target"] or ">" in row["source"] or ">" in row["target"]:
                raise ValueError("both reaction sides must be nonempty; reagent-field syntax is unsupported")
            row["source_canonical"] = canonical_smiles(row["source"], stereo)
            row["target_canonical"] = canonical_smiles(row["target"], stereo)
            bad = [name for name in ("source", "target") if row[name + "_canonical"] is None]
            if bad:
                raise ValueError("invalid " + " and ".join(bad) + " SMILES")
            row["valid"] = True
        except ValueError as error:
            row["error"] = str(error)
            if invalid_policy == "error":
                raise ValueError(f"{path}:{line_number}: {error}") from error
        rows.append(row)
    return rows


def _candidate_text(item):
    text = None
    if isinstance(item, dict) and item.get("conserved") is False:
        return None
    if isinstance(item, (list, tuple)) and len(item) > 2 and item[2] is False:
        return None
    if isinstance(item, str):
        text = item
    elif isinstance(item, (list, tuple)) and item and isinstance(item[0], str):
        text = item[0]
    elif isinstance(item, dict):
        for key in ("smiles", "product_smiles", "candidate", "mapped_reaction_smiles", "reaction_smiles"):
            if isinstance(item.get(key), str):
                text = item[key]
                break
        if text is None and isinstance(item.get("state"), dict):
            state = item["state"]
            structure = state.get("structure")
            if isinstance(structure, dict):
                if structure.get("available") is False:
                    return None
                for key in ("smiles", "mapped_smiles"):
                    if isinstance(structure.get(key), str):
                        text = structure[key]
                        break
            if text is None:
                for key in ("smiles", "mapped_smiles"):
                    if isinstance(state.get(key), str):
                        text = state[key]
                        break
    if not isinstance(text, str) or not text.strip():
        return None
    if ">>" in text:
        text = product_side(text)
    return text.strip() if isinstance(text, str) and text.strip() else None


def extract_topk(value):
    """Keep one slot per supplied candidate, including invalid/unknown slots."""
    return [_candidate_text(item) for item in value] if isinstance(value, list) else []


def _frequency_rank(value):
    """Stable descending sample frequency; ties keep producer order."""
    def frequency(item):
        count = item.get("count", 0) if isinstance(item, dict) else (item[1] if isinstance(item, (list, tuple)) and len(item) > 1 else 0)
        try:
            return max(0, int(count))
        except (ValueError, TypeError, OverflowError):
            return 0
    return extract_topk(sorted(value, key=frequency, reverse=True))


def parse_native_flower_predictions(text):
    try:
        parts = text.split("|", 2)
        if len(parts) != 3:
            return None
        value = ast.literal_eval(parts[2].strip())
    except (ValueError, SyntaxError, TypeError, RecursionError):
        return None
    return _frequency_rank(value) if isinstance(value, list) else None


def _prediction_row(value, line_number, *, flower=False):
    if not isinstance(value, dict):
        raise ValueError("prediction JSON must be an object")
    row = dict(value)
    # Reader line_number denotes the physical output line; a line_number inside
    # JSON is an explicit GT alias, never an ID inferred from file position.
    if "gt_line_number" in value and "line_number" in value and value["gt_line_number"] != value["line_number"]:
        row["identity_error"] = "conflicting gt_line_number and line_number aliases"
    row["gt_line_number"] = value.get("gt_line_number", value.get("line_number"))
    row["line_number"] = line_number
    row["prediction_line_number"] = line_number
    row["_line_number_is_output"] = True
    row["source"] = value.get("source_smiles", value.get("source"))
    row["target"] = value.get("target_smiles", value.get("target"))
    row["sequence_id"] = value.get("sequence_id")
    row["error"] = value.get("error")
    payload = value
    if not any(key in payload for key in ("topk", "candidates", "predictions")):
        for key in ("prediction", "result"):
            if isinstance(value.get(key), dict):
                payload = value[key]
                break
    raw = next((payload[key] for key in ("topk", "candidates", "predictions") if key in payload), [])
    count_format = flower and isinstance(raw, list) and any(
        isinstance(item, (tuple, list)) and len(item) > 1 or isinstance(item, dict) and "count" in item
        for item in raw)
    row["topk"] = _frequency_rank(raw) if count_format else extract_topk(raw)
    row["ranking_policy"] = "sample_frequency_descending_stable_ties" if count_format else "supplied_order"
    if not isinstance(raw, list):
        row["error"] = row["error"] or "candidate container must be a list"
    status = str(value.get("status", "")).lower()
    if row["error"] or status in {"failed", "failure", "error", "invalid", "skipped", "parse_error", "input_error", "preparation_failed", "prediction_failed"}:
        row["error"] = row["error"] or f"producer status: {status}"
        row["topk"] = []
    return row


def _read_predictions(path, *, flower):
    rows = []
    # Unlike GT comments, each physical prediction line is an output slot.
    # Preserve blank/corrupt rows so an actual output-order sidecar can align it.
    def output_lines():
        with Path(path).open(encoding="utf-8-sig") as stream:
            yield from enumerate(stream, 1)
    for line_number, text in output_lines():
        raw = text.rstrip("\r\n")
        try:
            if flower and not raw.lstrip().startswith(("{", "[")):
                topk = parse_native_flower_predictions(raw)
                if topk is None:
                    raise ValueError("invalid native FlowER prediction line")
                row = {"line_number": line_number, "prediction_line_number": line_number,
                       "_line_number_is_output": True, "topk": topk, "error": None,
                       "ranking_policy": "sample_frequency_descending_stable_ties"}
            else:
                row = _prediction_row(json.loads(raw), line_number, flower=flower)
        except (ValueError, TypeError, RecursionError) as error:
            # Preserve the row's position. A malformed JSON row has no trusted
            # identity: a real output sidecar or explicit positional opt-in is
            # needed to align it; IDs are never guessed from damaged JSON.
            row = {"line_number": line_number, "prediction_line_number": line_number,
                   "_line_number_is_output": True, "topk": [],
                   "error": f"{type(error).__name__}: {error}"}
        rows.append(row)
    return rows


def read_synart(path):
    return _read_predictions(path, flower=False)


def read_flower(path):
    return _read_predictions(path, flower=True)


def _gt_line(row):
    value = row.get("gt_line_number")
    if value is None and not row.get("_line_number_is_output"):
        value = row.get("line_number")
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
        raise ValueError("gt_line_number must be a positive integer")
    return value


def _same_smiles(left, right, stereo):
    if not isinstance(left, str) or not isinstance(right, str):
        return False
    a, b = canonical_smiles(left, stereo), canonical_smiles(right, stereo)
    return a == b if a is not None and b is not None else left.strip() == right.strip()


def _check_metadata(gt, prediction, stereo):
    if prediction.get("identity_error"):
        raise ValueError(prediction["identity_error"])
    for name in ("source", "target"):
        supplied = prediction.get(name)
        if supplied is not None and not _same_smiles(supplied, gt.get(name), stereo):
            raise ValueError(f"Prediction {name} conflicts with GT row {gt['row_id']}")
    sequence = prediction.get("sequence_id")
    if sequence is not None and str(sequence) != str(gt.get("sequence_id")):
        raise ValueError(f"Prediction sequence_id conflicts with GT row {gt['row_id']}")


def align_predictions(gt_rows, predictions, *, stereo="ignore", allow_positional=False):
    """Return an ID-aligned list; missing predictions remain None, never vanish."""
    _stereo_policy(stereo)
    by_id = {row["row_id"]: index for index, row in enumerate(gt_rows)}
    by_line = {row["line_number"]: index for index, row in enumerate(gt_rows)}
    if len(by_id) != len(gt_rows) or len(by_line) != len(gt_rows):
        raise ValueError("Ground truth contains duplicate row identities")
    metadata = {}
    for index, row in enumerate(gt_rows):
        key = (canonical_smiles(row.get("source"), stereo),
               canonical_smiles(row.get("target"), stereo), str(row.get("sequence_id")))
        if key[0] is not None and key[1] is not None:
            metadata.setdefault(key, []).append(index)
    aligned = [None] * len(gt_rows)
    methods = {"row_id": 0, "gt_line_number": 0, "unique_metadata": 0, "positional_unverified": 0}
    for position, prediction in enumerate(predictions):
        if not isinstance(prediction, dict):
            raise ValueError("Each prediction record must be an object")
        if prediction.get("identity_error"):
            raise ValueError(prediction["identity_error"])
        row_id, line = prediction.get("row_id"), _gt_line(prediction)
        if row_id is not None:
            if not isinstance(row_id, str) or row_id not in by_id:
                raise ValueError(f"Unknown prediction row_id: {row_id!r}")
            index, method = by_id[row_id], "row_id"
            if line is not None and by_line.get(line) != index:
                raise ValueError(f"Conflicting row_id and gt_line_number: {row_id!r}, {line!r}")
        elif line is not None:
            if line not in by_line:
                raise ValueError(f"Unknown prediction gt_line_number: {line}")
            index, method = by_line[line], "gt_line_number"
        elif all(prediction.get(name) is not None for name in ("source", "target", "sequence_id")):
            key = (canonical_smiles(prediction["source"], stereo),
                   canonical_smiles(prediction["target"], stereo), str(prediction["sequence_id"]))
            matches = metadata.get(key, [])
            if len(matches) != 1:
                raise ValueError("Prediction source/target/sequence metadata is unknown or ambiguous; provide row_id")
            index, method = matches[0], "unique_metadata"
        else:
            if not allow_positional:
                raise ValueError("Prediction lacks a trusted ID or unique source/target/sequence metadata; use an output-order index or explicitly --allow-positional")
            if len(predictions) != len(gt_rows):
                raise ValueError("Positional alignment requires exactly equal prediction and GT row counts")
            index, method = position, "positional_unverified"
        if aligned[index] is not None:
            raise ValueError(f"Duplicate prediction for GT row {gt_rows[index]['row_id']}")
        _check_metadata(gt_rows[index], prediction, stereo)
        aligned[index] = prediction
        methods[method] += 1
    return aligned, {"methods": methods, "verified": methods["positional_unverified"] == 0,
                     "missing_rows": sum(row is None for row in aligned)}


def apply_prediction_index(predictions, path):
    """Attach IDs from a producer-written *output-order* JSONL sidecar.

    Each row must have prediction_line_number (physical output line) and/or
    index_scope='prediction_output_order', plus row_id or gt_line_number.
    The input_index.jsonl from --prepare-dir is deliberately not acceptable.
    """
    entries = []
    for line_number, raw in _data_lines(path):
        try:
            entry = json.loads(raw)
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: invalid output index JSON") from error
        if not isinstance(entry, dict):
            raise ValueError("Output index rows must be JSON objects")
        scope = entry.get("index_scope")
        if scope is not None and scope != "prediction_output_order":
            raise ValueError("Index is not prediction_output_order; an input-order index cannot identify reordered native outputs")
        if scope != "prediction_output_order" and "prediction_line_number" not in entry:
            raise ValueError("Output index must declare prediction_output_order or prediction_line_number; input order is not evidence of output order")
        if entry.get("row_id") is None and _gt_line(entry) is None:
            raise ValueError("Output index row needs row_id or gt_line_number")
        entries.append(entry)
    if len(entries) != len(predictions):
        raise ValueError("Output index and prediction files must have equal record counts")
    result = []
    for prediction, entry in zip(predictions, entries):
        output_line = entry.get("prediction_line_number")
        if output_line is not None and (isinstance(output_line, bool) or not isinstance(output_line, int)
                                        or output_line != prediction.get("prediction_line_number", prediction.get("line_number"))):
            raise ValueError("Output index prediction_line_number does not match the actual output line")
        combined = dict(prediction)
        for name, value in (("row_id", entry.get("row_id")), ("gt_line_number", _gt_line(entry))):
            if value is not None:
                if combined.get(name) is not None and combined[name] != value:
                    raise ValueError(f"Output index conflicts with prediction {name}")
                combined[name] = value
        result.append(combined)
    return result


def _score_rows(gt_rows, predictions, k=5, stereo="ignore", allow_positional=False):
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    aligned, alignment = align_predictions(gt_rows, predictions, stereo=stereo, allow_positional=allow_positional)
    counts = {"top1_hits": 0, "top5_hits": 0, "topk_hits": 0}
    usable, missing, failed, invalid_slots = 0, 0, 0, 0
    invalid_gt, details = [], []
    for gt, prediction in zip(gt_rows, aligned):
        source = canonical_smiles(gt.get("source"), stereo)
        target = canonical_smiles(gt.get("target"), stereo)
        valid = source is not None and target is not None and gt.get("valid", True) and not gt.get("error")
        detail = {"row_id": gt["row_id"], "gt_line_number": gt["line_number"],
                  "sequence_id": gt.get("sequence_id"), "valid_gt": bool(valid),
                  "prediction_present": prediction is not None,
                  "top1_hit": False, "top5_hit": False, "topk_hit": False}
        if not valid:
            issue = {"row_id": gt["row_id"], "gt_line_number": gt["line_number"],
                     "error": gt.get("error") or "invalid source or target SMILES"}
            invalid_gt.append(issue)
            detail.update(status="invalid_ground_truth", error=issue["error"])
            details.append(detail)
            continue
        usable += 1
        if prediction is None:
            missing += 1
            detail.update(status="missing_prediction", candidate_canonical=[])
        else:
            error = prediction.get("error")
            raw = prediction.get("topk", []) if not error else []
            canonical = [canonical_smiles(item, stereo) for item in extract_topk(raw)]
            invalid_slots += sum(item is None for item in canonical)
            failed += bool(error)
            detail.update(status="prediction_error" if error else "scored", error=error,
                          candidate_canonical=canonical,
                          prediction_line_number=prediction.get("prediction_line_number", prediction.get("line_number")))
            for name, width in (("top1", 1), ("top5", 5), ("topk", k)):
                hit = target in canonical[:width]
                detail[name + "_hit"] = hit
                counts[name + "_hits"] += int(hit)
        details.append(detail)
    report = {"gt_rows": len(gt_rows), "usable_rows": usable, "prediction_rows": len(predictions),
              "invalid_gt_rows": len(invalid_gt), "invalid_gt": invalid_gt,
              "invalid_target": sum(canonical_smiles(row.get("target"), stereo) is None for row in gt_rows),
              "missing_predictions": missing, "failed_predictions": failed,
              "invalid_candidate_slots": invalid_slots, "k": k, "stereo": stereo,
              "candidate_policy": CANDIDATE_POLICY, "alignment": alignment, **counts}
    for name in ("top1", "top5", "topk"):
        report[name] = counts[name + "_hits"] / usable if usable else None
    return report, details


def count_hits(gt_rows, predictions, k=5, stereo="ignore", allow_positional=False):
    return _score_rows(gt_rows, predictions, k, stereo, allow_positional)[0]


def _file_info(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "sha256": digest.hexdigest(), "bytes": path.stat().st_size}


def check_input_hash(predictions, expected_hash):
    """Validate producer provenance when available; absent hashes are reported."""
    checked = 0
    for row in predictions:
        supplied = row.get("input_sha256")
        if supplied is not None:
            if supplied != expected_hash:
                raise ValueError("Prediction input_sha256 differs from --gt; use the exact original input file")
            checked += 1
    return {"rows_with_verified_input_hash": checked,
            "rows_without_input_hash": len(predictions) - checked}


def _check_destinations(outputs, inputs):
    resolved = [Path(path).resolve() for path in outputs]
    if len(set(resolved)) != len(resolved):
        raise ValueError("Output paths must be distinct")
    for output in resolved:
        for original in inputs:
            original = Path(original).resolve()
            if output == original or (output.exists() and original.exists() and os.path.samefile(output, original)):
                raise ValueError(f"Refusing to overwrite input file: {output}")


def _write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                                         prefix="." + path.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)


def _preparation_files(directory, gt, provenance):
    directory = Path(directory)
    valid = [row for row in gt if row["valid"]]
    invalid = [row for row in gt if not row["valid"]]
    sources = [{"row_id": row["row_id"], "gt_line_number": row["line_number"],
                "source_smiles": row["source"], "sequence_id": row["sequence_id"]} for row in valid]
    input_index = [{"index_scope": "model_input_order", "input_line_number": index,
                    "row_id": row["row_id"], "gt_line_number": row["line_number"],
                    "sequence_id": row["sequence_id"]} for index, row in enumerate(valid, 1)]
    preflight = {**provenance, "gt_rows": len(gt), "valid_rows": len(valid), "invalid_rows": len(invalid),
                 "features_computed": False, "model_loaded": False, "sources_contain_targets": False,
                 "index_scope": "model_input_order",
                 "index_warning": "input_index.jsonl describes input order only. It MUST NOT be used as a native FlowER output-order sidecar; the producer must write IDs in its actual output order."}
    return {
        directory / "ground_truth.jsonl": _jsonl(valid),
        directory / "sources.jsonl": _jsonl(sources),
        directory / "invalid_ground_truth.jsonl": _jsonl(invalid),
        directory / "input_index.jsonl": _jsonl(input_index),
        directory / "test_common.txt": "".join(f"{row['source']}>>{row['target']}|{row['sequence_id']}\n" for row in valid),
        directory / "preflight.json": json.dumps(preflight, indent=2, ensure_ascii=False) + "\n",
    }, preflight


def main(argv=None):
    # CLI JSON is UTF-8 on Windows as well as POSIX; importers keep their own IO.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt", required=True, type=Path)
    parser.add_argument("--flower", type=Path)
    parser.add_argument("--synart", type=Path)
    parser.add_argument("--flower-index", type=Path, help="Producer-written prediction OUTPUT-order JSONL IDs; never the prepared input_index.jsonl")
    parser.add_argument("--synart-index", type=Path, help="Producer-written prediction OUTPUT-order JSONL IDs")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--stereo", choices=("ignore", "preserve"), default="ignore")
    parser.add_argument("--invalid-gt", "--invalid-gt-policy", dest="invalid_gt", choices=("error", "record"), default="error")
    parser.add_argument("--allow-positional", action="store_true", help="Explicitly allow unverified same-length positional matching")
    parser.add_argument("--prepare-dir", type=Path, help="Prepare validated shared text, source-only inputs and identities without inference")
    parser.add_argument("--per-row", type=Path, help="Write aligned per-observation comparison JSONL")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("--k must be positive")
    if bool(args.flower) != bool(args.synart):
        parser.error("Provide both --flower and --synart for comparison")
    if not args.flower and not args.prepare_dir:
        parser.error("Provide both prediction files, or use --prepare-dir without predictions")
    if args.flower_index and not args.flower or args.synart_index and not args.synart:
        parser.error("An output index requires its prediction file")
    if args.per_row and not args.flower:
        parser.error("--per-row requires prediction files")
    try:
        inputs = [path for path in (args.gt, args.flower, args.synart, args.flower_index, args.synart_index) if path is not None]
        gt = read_gt(args.gt, args.stereo, args.invalid_gt)
        provenance = {"evaluator_version": EVALUATOR_VERSION, "rdkit_version": rdBase.rdkitVersion,
                      "evaluator_sha256": _file_info(Path(__file__))["sha256"],
                      "inputs": {name: _file_info(path) for name, path in (
                          ("gt", args.gt), ("flower", args.flower), ("synart", args.synart),
                          ("flower_index", args.flower_index), ("synart_index", args.synart_index)) if path is not None},
                      "stereo": args.stereo, "invalid_gt_policy": args.invalid_gt,
                      "candidate_policy": CANDIDATE_POLICY,
                      "canonicalization": "remove maps; AddHs; preserve all components, charges and isotopes; no tautomer or salt normalization"}
        report = {**provenance, "gt": str(args.gt), "k": args.k, "rows": len(gt),
                  "invalid_gt": [{"row_id": row["row_id"], "gt_line_number": row["line_number"],
                                  "error": row["error"]} for row in gt if not row["valid"]]}
        files = {}
        if args.prepare_dir:
            files, report["preparation"] = _preparation_files(args.prepare_dir, gt, provenance)
        per_model = {}
        if args.flower:
            for name, path, index_path, reader in (
                    ("flower", args.flower, args.flower_index, read_flower),
                    ("synart", args.synart, args.synart_index, read_synart)):
                predictions = reader(path)
                if index_path:
                    predictions = apply_prediction_index(predictions, index_path)
                input_provenance = check_input_hash(predictions, provenance["inputs"]["gt"]["sha256"])
                report[name], per_model[name] = _score_rows(gt, predictions, args.k, args.stereo, args.allow_positional)
                report[name]["input_hash_verification"] = input_provenance
            if args.per_row:
                if args.per_row in files:
                    raise ValueError("Per-row output collides with a preparation output")
                files[args.per_row] = _jsonl({"row_id": row["row_id"], "gt_line_number": row["line_number"],
                    "sequence_id": row["sequence_id"], "valid_gt": row["valid"],
                    "flower": per_model["flower"][index], "synart": per_model["synart"][index]}
                    for index, row in enumerate(gt))
        report["note"] = "Top-1 uses original slot 1; top-5 always uses slots 1-5; top-k uses slots 1-k. Missing/failed predictions count as misses on the common valid-GT denominator. Native output without reliable IDs is never assumed aligned."
        text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
        if args.output:
            if args.output in files:
                raise ValueError("Report output collides with another output")
            files[args.output] = text + "\n"
        _check_destinations(files, inputs)
        for path, content in files.items():
            _write_text(path, content)
        print(text)
    except (OSError, ValueError, TypeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
