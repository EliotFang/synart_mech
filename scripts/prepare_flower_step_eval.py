#!/usr/bin/env python3
"""Create an ID-bearing FlowER single-step evaluation copy; never edit upstream.

This generator uses only the Python standard library. The generated evaluator
uses the existing FlowER environment and checkpoint. Run it with torchrun and
the same environment variables as FlowER's eval_multiGPU.py. If the generated
file is outside FlowER, set FLOWER_ROOT at runtime. RESULT_PATH must be fresh:
line-count-based resume is deliberately unsupported.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
from pathlib import Path
import sys


SUPPORTED_AST = {
    "eval_multiGPU.py": "06fa01152674d20d124c74b199bc97d3dd38df0e6ca4df1298d779c0c07061a5",
    "utils/data_utils.py": "6866cf659c7e715d38ed3ab470a8f35573e0d6f33ed7de569be34ad5a523aee8",
    "train.py:init_loader": "8ac44450432e85e4cb41b2d8b0797c983913dbbeaaa3fa9a08520b0afa19b74d",
}


LEGACY_OUTPUT = '''                    if write_o is not None: 
                        write_o.write(f"{metric}|{not_sym}|{predictions}\\n")
                        write_o.flush()
'''

IDENTIFIED_OUTPUT = '''                    if write_o is not None:
                        identity = args.common_rows[data_idx]
                        if identity["source"] != reac_smi or identity["target"] != product_smi:
                            raise RuntimeError("FlowER batch index does not match the original input identity")
                        row = _common_result(identity, "ok", args.sample_size,
                                             metric=metric, not_sym=not_sym, predictions=predictions)
                        _common_write(write_o, row, args.common_written_rows)
'''

LEGACY_RUN = '''        os.makedirs(args.result_path, exist_ok=True)
        results_path = os.path.join(args.result_path, f'{phase}-{args.sample_size}-{checkpoint.split(".")[-2]}.txt')
        if os.path.isfile(results_path):
            with open(results_path, 'r') as fp:
                n_lines = len(fp.readlines())
                file_mod = 'a'
                start = n_lines
            log_rank_0(f"Continuing previous runs at reaction {start}...")
        else:
            log_rank_0("Starting new run...")
            file_mod = 'w'
            start = 0

        if args.do_validate:
            with open(args.val_path, 'r') as test_o:
                test_smiles_list = test_o.readlines()[start:]
        else:
            with open(args.test_path, 'r') as test_o:
                test_smiles_list = test_o.readlines()[start:]
        
        assert len(test_smiles_list) > 0, "Nothing to do inference"
        
        test_dataset = ReactionDataset(args, test_smiles_list)
        test_loader = init_loader(args, test_dataset,
                                batch_size=args.test_batch_size,
                                shuffle=False, epoch=None, use_sort=False)

        with open(results_path, file_mod) as result_o:
            metrics = get_predictions(args, attn_model, flow, test_loader, write_o=result_o)
        if dist.get_rank() == 0:
            metrics = np.array(metrics)
            topk_accuracies = np.mean(metrics[:, 0].astype(bool)) # correct smiles
            log_rank_0(f"Topk accuracies: {(topk_accuracies * 100): .2f}")
'''

# Added helpers are deliberately self-contained so they can be tested without
# importing torch, FlowER, loading a checkpoint, or starting inference.
HELPERS = r'''

def _common_input(path, process):
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    lines = raw.decode("utf-8-sig").splitlines()
    if not lines:
        raise ValueError("The shared input file is empty")
    accepted, rejected, valid_lines = [], [], []
    for number, line in enumerate(lines, 1):
        # Match the common GT reader: comments and empty lines are not
        # observations, but later rows retain their physical file line numbers.
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.strip().split("|")
        reaction = fields[0]
        sides = reaction.split(">>")
        source, target = sides if len(sides) == 2 else (None, None)
        identity = {
            "gt_line_number": number,
            "source": source,
            "target": target,
            "sequence_id": fields[-1] if len(fields) > 1 else None,
            "input_sha256": digest,
        }
        try:
            if len(sides) != 2 or not source or not target:
                raise ValueError("Expected one nonempty source>>target reaction")
            parsed = process(line)
            if (parsed["src_len"] <= 0 or parsed["tgt_len"] != parsed["src_len"]
                    or parsed["src_smi"] != source or parsed["tgt_smi"] != target):
                raise ValueError("FlowER rejected the BE/vocabulary parse or atom alignment")
        except MemoryError:
            raise
        except Exception as exc:
            row = dict(identity)
            row["error"] = type(exc).__name__ + ": " + str(exc)
            rejected.append(row)
        else:
            accepted.append(identity)
            valid_lines.append(line)
    if not accepted and not rejected:
        raise ValueError("The shared input file contains no reaction observations")
    return accepted, rejected, valid_lines


def _common_dataset_check(dataset, accepted):
    if (len(dataset.src_smis) != len(accepted)
            or len(dataset.tgt_smis) != len(accepted)):
        raise RuntimeError("FlowER skipped records after preflight; cannot safely map prediction IDs")
    for identity, source, target in zip(accepted, dataset.src_smis, dataset.tgt_smis):
        if identity["source"] != source or identity["target"] != target:
            raise RuntimeError("FlowER reordered or changed records after preflight")
    # src_data_indices must refer to accepted rows, not original line numbers.
    if list(dataset.data_indices) != list(range(len(accepted))):
        raise RuntimeError("Unexpected initial FlowER dataset index mapping")


def _common_result(identity, status, sample_size, *, metric=None, not_sym=None, predictions=()):
    row = dict(identity)
    row.update(schema="flower_step_predictions_v1", status=status,
               sample_size=int(sample_size),
               metric=None if metric is None else [int(v) for v in metric],
               not_sym=None if not_sym is None else int(not_sym),
               predictions=[[smi, int(count), bool(conserved)] for smi, count, conserved in predictions],
               upstream_sha256=FLOWER_UPSTREAM_SHA256)
    return row


def _common_write(stream, row, written):
    number = row["gt_line_number"]
    if number in written:
        raise RuntimeError("Duplicate original input row in prediction output: " + str(number))
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()
    written.add(number)


def _common_consensus(accepted, rejected):
    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return
    identities = accepted + rejected
    signature = (identities[0]["input_sha256"], tuple(r["gt_line_number"] for r in accepted),
                 tuple(r["gt_line_number"] for r in rejected))
    signatures = [None] * dist.get_world_size()
    dist.all_gather_object(signatures, signature)
    if any(value != signatures[0] for value in signatures):
        raise RuntimeError("Distributed ranks read different input files or disagreed on parse eligibility")


def _common_evaluate(args, phase, checkpoint, model, flow):
    input_path = args.val_path if args.do_validate else args.test_path
    accepted, rejected, valid_lines = _common_input(input_path, process_smiles)
    _common_consensus(accepted, rejected)
    args.common_rows = accepted
    args.common_written_rows = set()
    loader = None
    if accepted:
        # Serial parsing avoids per-rank multiprocessing pools after CUDA setup.
        # This intentionally rechecks the real Dataset rather than trusting the
        # preflight alone; an unexpected skip/reorder is fatal, never guessed.
        dataset = ReactionDataset(args, valid_lines, parallel=False)
        _common_dataset_check(dataset, accepted)
        loader = init_loader(args, dataset, batch_size=args.test_batch_size,
                             shuffle=False, epoch=None, use_sort=False)
        if len(dataset.data_indices) != len(accepted) or list(dataset.data_indices) != list(range(len(accepted))):
            raise RuntimeError("Evaluation loader changed the input index order")
        if any(int(size) <= 0 for size in dataset.batch_sizes):
            raise ValueError("FlowER created an empty token batch; increase TEST_BATCH_SIZE")
    rank = dist.get_rank() if dist.is_initialized() else 0
    output_path = Path(args.result_path) / (phase + "-" + str(args.sample_size)
                                           + "-" + Path(checkpoint).stem + ".common.jsonl")
    stream, failure = None, [None]
    if rank == 0:
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            # Exclusive creation prevents mixing checkpoints, data, or partial
            # runs. Resume by output line count is explicitly unsupported.
            stream = output_path.open("x", encoding="utf-8", newline="\n")
        except Exception as exc:
            failure[0] = type(exc).__name__ + ": " + str(exc)
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.broadcast_object_list(failure, src=0)
    if failure[0]:
        raise RuntimeError("Cannot create a fresh common JSONL output; use a new RESULT_PATH. " + failure[0])
    try:
        if rank == 0:
            for identity in rejected:
                _common_write(stream, _common_result(identity, "parse_error", args.sample_size),
                              args.common_written_rows)
        # No inference exception is caught: CUDA OOM/model errors must terminate
        # the job and leave an explicitly incomplete ID-bearing output.
        metrics = [] if loader is None else get_predictions(args, model, flow, loader, write_o=stream)
        if rank == 0:
            expected = {r["gt_line_number"] for r in accepted + rejected}
            if args.common_written_rows != expected:
                raise RuntimeError("Incomplete original-row coverage in FlowER common output")
            hits = sum(int(row[0]) > 0 for row in metrics)
            total = len(expected)
            log_rank_0("Common output: " + str(output_path))
            log_rank_0(f"Any-sample hit rate (not ranked top-k): {100.0 * hits / total:.2f}% "
                       f"over {total} input rows; parse failures: {len(rejected)}")
    finally:
        if stream is not None:
            stream.close()

'''


BOOTSTRAP = r'''
import ast
import hashlib
import json
from pathlib import Path
import sys

_flower_root = Path(os.environ.get("FLOWER_ROOT", str(Path(__file__).resolve().parent))).resolve()
if not (_flower_root / "utils/data_utils.py").is_file():
    raise RuntimeError("Set FLOWER_ROOT to the FlowER checkout, or place this generated file in that checkout")
for _relative, _expected in FLOWER_RUNTIME_AST.items():
    _file, _, _function = _relative.partition(":")
    _tree = ast.parse((_flower_root / _file).read_text(encoding="utf-8-sig"))
    if _function:
        _nodes = [n for n in _tree.body if isinstance(n, ast.FunctionDef) and n.name == _function]
        if len(_nodes) != 1:
            raise RuntimeError("FlowER runtime function is missing or ambiguous: " + _relative)
        _tree = _nodes[0]
    _digest = hashlib.sha256(ast.dump(_tree, include_attributes=False).encode()).hexdigest()
    if _digest != _expected:
        raise RuntimeError("FlowER runtime changed after adapter generation: " + _relative)
sys.path.insert(0, str(_flower_root))
'''


def ast_fingerprint(source: str, function: str | None = None) -> str:
    tree = ast.parse(source)
    if function is not None:
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function]
        if len(nodes) != 1:
            raise ValueError(f"Expected exactly one upstream function {function}")
        tree = nodes[0]
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


def replace_once(source: str, marker: str, replacement: str, label: str) -> str:
    if source.count(marker) != 1:
        raise ValueError(f"Unsupported FlowER source: expected exactly one {label} marker; upstream was not modified")
    return source.replace(marker, replacement, 1)


def render_source(source: str, license_text: str, source_hashes: dict[str, str]) -> str:
    source = replace_once(source, "import os\n", "import os\n" + BOOTSTRAP, "bootstrap import")
    source = replace_once(source,
                          "from utils.data_utils import ReactionDataset, BEmatrix_to_mol, ps\n",
                          "from utils.data_utils import ReactionDataset, BEmatrix_to_mol, ps, process_smiles\n",
                          "data parser import")
    source = replace_once(source, LEGACY_OUTPUT, IDENTIFIED_OUTPUT, "native prediction writer")
    source = replace_once(source, LEGACY_RUN,
                          "        _common_evaluate(args, phase, checkpoint, attn_model, flow)\n",
                          "legacy output/resume block")
    source = replace_once(source,
                          "        pretrain_args.local_rank = args.local_rank\n",
                          "        pretrain_args.local_rank = args.local_rank\n"
                          "        pretrain_args.model_path = args.model_path\n",
                          "checkpoint runtime model directory")
    source = replace_once(source, "def main(args):\n", HELPERS + "def main(args):\n", "evaluation entry point")
    header = ("#!/usr/bin/env python3\n"
              "# Generated by Synart scripts/prepare_flower_step_eval.py.\n"
              "# Derived from https://github.com/FongMunHong/FlowER (eval_multiGPU.py).\n"
              "# Changes: original-row IDs, parse-error records, fresh JSONL output; model unchanged.\n"
              "# This is a separate evaluator; the upstream checkout is not overwritten.\n")
    header += "".join("# " + line + "\n" for line in license_text.splitlines())
    header += "\nFLOWER_UPSTREAM_SHA256 = " + repr(source_hashes) + "\n"
    header += "FLOWER_RUNTIME_AST = " + repr({k: v for k, v in SUPPORTED_AST.items() if k != "eval_multiGPU.py"}) + "\n"
    result = header + source
    compile(result, "generated_flowER_common_eval.py", "exec")
    return result


def generate(flower_root: Path, output: Path) -> dict:
    root, output = flower_root.resolve(), output.resolve()
    if output == (root / "eval_multiGPU.py").resolve():
        raise ValueError("Output must be a new evaluator file; overwriting upstream eval_multiGPU.py is forbidden")
    if output.exists():
        raise FileExistsError("Output already exists; choose a new filename instead of overwriting it")
    sources, hashes = {}, {}
    for label, expected in SUPPORTED_AST.items():
        relative, _, function = label.partition(":")
        path = root / relative
        raw = path.read_bytes()
        source = raw.decode("utf-8-sig").replace("\r\n", "\n")
        if ast_fingerprint(source, function or None) != expected:
            raise ValueError(f"Unsupported FlowER version: {label} changed. Review the adapter before updating it; upstream was not modified")
        sources[relative] = source
        hashes[relative] = hashlib.sha256(raw).hexdigest()
    license_path = root / "LICENSE"
    license_text = license_path.read_text(encoding="utf-8-sig")
    if "MIT License" not in license_text or "Copyright" not in license_text:
        raise ValueError("Unrecognized upstream license; review it before distributing a generated copy")
    hashes["LICENSE"] = hashlib.sha256(license_path.read_bytes()).hexdigest()
    rendered = render_source(sources["eval_multiGPU.py"], license_text, hashes)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(rendered)
    return {"output": str(output), "upstream_sha256": hashes}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flower-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        result = generate(args.flower_root, args.output)
    except (OSError, ValueError, SyntaxError) as exc:
        print("ERROR: " + str(exc), file=sys.stderr)
        return 2
    print("Generated separate FlowER common evaluator: " + result["output"])
    print("Run in the existing FlowER environment with torchrun. Set FLOWER_ROOT if the copy is outside its checkout.")
    print("Use a fresh RESULT_PATH. Outputs end with .common.jsonl; no line-count resume is supported.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
