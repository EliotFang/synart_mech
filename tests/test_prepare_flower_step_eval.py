"""No-model tests for the FlowER common single-step evaluation adapter."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/prepare_flower_step_eval.py"
SPEC = importlib.util.spec_from_file_location("prepare_flower_common_fixture", SCRIPT)
adapter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(adapter)


class LocalRank:
    @staticmethod
    def is_initialized():
        return False


def parser_fixture(line):
    source, target = line.strip().split("|")[0].split(">>")
    if source == "INVALID":
        return dict(src_smi="", tgt_smi="", src_len=0, tgt_len=0)
    return dict(src_smi=source, tgt_smi=target, src_len=3, tgt_len=3)


def helpers():
    namespace = dict(Path=Path, hashlib=hashlib, json=json, dist=LocalRank(),
                     FLOWER_UPSTREAM_SHA256={"eval_multiGPU.py": "fixture"})
    exec(compile(adapter.HELPERS, "adapter_helpers", "exec"), namespace)
    return namespace


class AdapterHelpersTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.namespace = helpers()

    def input(self, text):
        path = self.root / "test_clean.txt"
        path.write_text(text, encoding="utf-8", newline="\n")
        return path

    def test_original_line_ids_survive_failed_and_duplicate_records(self):
        path = self.input("A>>B|s1\nINVALID>>B|s2\nA>>B|s1\nmalformed\n\nC>>D|class|condition|step|s6\n")
        accepted, rejected, lines = self.namespace["_common_input"](path, parser_fixture)
        self.assertEqual([r["gt_line_number"] for r in accepted], [1, 3, 6])
        self.assertEqual([r["gt_line_number"] for r in rejected], [2, 4])
        self.assertEqual(accepted[-1]["sequence_id"], "s6")
        self.assertEqual(lines, ["A>>B|s1", "A>>B|s1", "C>>D|class|condition|step|s6"])
        self.assertEqual({r["input_sha256"] for r in accepted + rejected},
                         {hashlib.sha256(path.read_bytes()).hexdigest()})
        self.assertEqual(rejected[0]["source"], "INVALID")
        self.assertIn("FlowER rejected", rejected[0]["error"])

    def test_comments_and_blank_lines_keep_physical_ids_but_are_not_observations(self):
        path = self.input("# shared test\n\nA>>B|s1\n  # comment\nC>>D|s2\n")
        accepted, rejected, _ = self.namespace["_common_input"](path, parser_fixture)
        self.assertEqual([row["gt_line_number"] for row in accepted], [3, 5])
        self.assertEqual(rejected, [])
        with self.assertRaisesRegex(ValueError, "no reaction observations"):
            self.namespace["_common_input"](self.input("# only comments\n\n"), parser_fixture)

    def test_memory_error_is_not_a_parse_failure(self):
        def out_of_memory(_):
            raise MemoryError("allocation failed")
        with self.assertRaises(MemoryError):
            self.namespace["_common_input"](self.input("A>>B|s\n"), out_of_memory)

    def test_dataset_drop_reorder_and_index_change_fail(self):
        accepted, _, _ = self.namespace["_common_input"](self.input("A>>B|s1\nC>>D|s2\n"), parser_fixture)
        valid = SimpleNamespace(src_smis=["A", "C"], tgt_smis=["B", "D"], data_indices=[0, 1])
        self.namespace["_common_dataset_check"](valid, accepted)
        for changed in (SimpleNamespace(src_smis=["A"], tgt_smis=["B"], data_indices=[0]),
                        SimpleNamespace(src_smis=["C", "A"], tgt_smis=["D", "B"], data_indices=[0, 1]),
                        SimpleNamespace(src_smis=["A", "C"], tgt_smis=["B", "D"], data_indices=[1, 0])):
            with self.subTest(changed=changed), self.assertRaises(RuntimeError):
                self.namespace["_common_dataset_check"](changed, accepted)

    def test_json_serialization_and_duplicate_id_rejection(self):
        class Numeric:
            def __int__(self):
                return 2
        identity = dict(gt_line_number=3, source="A", target="B", sequence_id="s", input_sha256="hash")
        row = self.namespace["_common_result"](identity, "ok", 2,
                      metric=[Numeric(), 0, 0, 0, 0], not_sym=Numeric(),
                      predictions=[("B", Numeric(), True)])
        stream, written = io.StringIO(), set()
        self.namespace["_common_write"](stream, row, written)
        self.assertEqual(json.loads(stream.getvalue())["predictions"], [["B", 2, True]])
        with self.assertRaisesRegex(RuntimeError, "Duplicate"):
            self.namespace["_common_write"](stream, row, written)

    def configure_run(self, input_text="A>>B|s1\nINVALID>>B|s2\nC>>D|s3\n"):
        path = self.input(input_text)
        args = SimpleNamespace(test_path=path, val_path=path, do_validate=False,
                               result_path=self.root / "results", sample_size=4, test_batch_size=100)
        calls = []
        class Dataset:
            def __init__(self, arguments, lines, parallel):
                self.src_smis = [line.split("|")[0].split(">>")[0] for line in lines]
                self.tgt_smis = [line.split("|")[0].split(">>")[1] for line in lines]
                self.data_indices = list(range(len(lines)))
                self.batch_sizes = [len(lines)]
                calls.append(("dataset", parallel))
        def loader(arguments, dataset, **kwargs):
            calls.append(("loader", kwargs))
            return dataset
        def predict(arguments, model, flow, dataset, write_o):
            # Emulate a different gather order. Only identity, not file position,
            # may align this output to the shared ground truth.
            metrics = []
            for index in reversed(range(len(arguments.common_rows))):
                identity = arguments.common_rows[index]
                metric = [4, 0, 0, 0, 0]
                row = self.namespace["_common_result"](identity, "ok", arguments.sample_size,
                         metric=metric, not_sym=0, predictions=[(identity["target"], 4, True)])
                self.namespace["_common_write"](write_o, row, arguments.common_written_rows)
                metrics.append(metric)
            return metrics
        self.namespace.update(process_smiles=parser_fixture, ReactionDataset=Dataset,
                              init_loader=loader, get_predictions=predict, log_rank_0=lambda _: None)
        return args, calls

    def test_mixed_parse_failures_keep_complete_id_coverage(self):
        args, calls = self.configure_run()
        self.namespace["_common_evaluate"](args, "test", "checkpoint.pt", object(), object())
        output = args.result_path / "test-4-checkpoint.common.jsonl"
        rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["gt_line_number"] for r in rows], [2, 3, 1])
        self.assertEqual(rows[0]["status"], "parse_error")
        self.assertEqual(rows[0]["predictions"], [])
        self.assertIsNone(rows[0]["metric"])
        self.assertEqual(calls[0], ("dataset", False))
        self.assertFalse(calls[1][1]["shuffle"])
        self.assertFalse(calls[1][1]["use_sort"])

    def test_existing_output_is_not_resumed_or_overwritten(self):
        args, _ = self.configure_run()
        args.result_path.mkdir()
        output = args.result_path / "test-4-checkpoint.common.jsonl"
        output.write_text("existing\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "fresh"):
            self.namespace["_common_evaluate"](args, "test", "checkpoint.pt", None, None)
        self.assertEqual(output.read_text(encoding="utf-8"), "existing\n")

    def test_all_parse_failures_are_written_without_calling_inference(self):
        args, calls = self.configure_run("INVALID>>B|s1\n")
        self.namespace["get_predictions"] = mock.Mock(side_effect=AssertionError("Must not infer"))
        self.namespace["_common_evaluate"](args, "test", "checkpoint.pt", None, None)
        self.assertEqual(calls, [])
        self.namespace["get_predictions"].assert_not_called()
        row = json.loads((args.result_path / "test-4-checkpoint.common.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(row["status"], "parse_error")

    def test_model_oom_and_missing_output_are_fatal(self):
        args, _ = self.configure_run()
        self.namespace["get_predictions"] = mock.Mock(side_effect=RuntimeError("CUDA out of memory"))
        with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
            self.namespace["_common_evaluate"](args, "test", "checkpoint.pt", None, None)
        args.result_path = self.root / "missing_outputs"
        self.namespace["get_predictions"] = mock.Mock(return_value=[])
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            self.namespace["_common_evaluate"](args, "test", "checkpoint.pt", None, None)

    def test_distributed_parse_disagreement_is_fatal(self):
        class DistFixture:
            def is_initialized(self): return True
            def get_world_size(self): return 2
            def all_gather_object(self, results, signature):
                results[:] = [signature, (signature[0], (999,), ())]
        self.namespace["dist"] = DistFixture()
        accepted, rejected, _ = self.namespace["_common_input"](self.input("A>>B|s\n"), parser_fixture)
        with self.assertRaisesRegex(RuntimeError, "Distributed ranks"):
            self.namespace["_common_consensus"](accepted, rejected)


class GeneratorTests(unittest.TestCase):
    def fixture(self, root):
        (root / "utils").mkdir()
        source = ("import os\n"
                  "from utils.data_utils import ReactionDataset, BEmatrix_to_mol, ps\n"
                  "def get_predictions(args, write_o):\n"
                  "    if True:\n        if True:\n            if True:\n                if True:\n"
                  + adapter.LEGACY_OUTPUT
                  + "def main(args):\n    for checkpoint in []:\n"
                  + "        pretrain_args.local_rank = args.local_rank\n" + adapter.LEGACY_RUN)
        sources = {"eval_multiGPU.py": source, "utils/data_utils.py": "def process_smiles(line):\n    return line\n",
                   "train.py": "def init_loader(args):\n    return args\n"}
        for name, content in sources.items():
            (root / name).write_text(content, encoding="utf-8")
        (root / "LICENSE").write_text("MIT License\nCopyright (c) fixture\nPermission fixture.\n", encoding="utf-8")
        fingerprints = {name: adapter.ast_fingerprint(content, "init_loader" if name == "train.py" else None)
                        for name, content in sources.items()}
        fingerprints["train.py:init_loader"] = fingerprints.pop("train.py")
        return sources, fingerprints

    def test_fixture_generation_keeps_upstream_and_license(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sources, fingerprints = self.fixture(root)
            output = root / "portable_common.py"
            with mock.patch.dict(adapter.SUPPORTED_AST, fingerprints, clear=True):
                adapter.generate(root, output)
            generated = output.read_text(encoding="utf-8")
            compile(generated, str(output), "exec")
            self.assertIn("# Copyright (c) fixture", generated)
            self.assertIn("_common_evaluate(args, phase, checkpoint, attn_model, flow)", generated)
            self.assertNotIn("start = n_lines", generated)
            self.assertNotIn("readlines()[start:]", generated)
            self.assertIn("pretrain_args.model_path = args.model_path", generated)
            self.assertNotIn(str(root), generated)
            for name, original in sources.items():
                self.assertEqual((root / name).read_text(encoding="utf-8"), original)

    def test_changed_upstream_and_overwrites_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, fingerprints = self.fixture(root)
            with self.assertRaisesRegex(ValueError, "overwriting upstream"):
                adapter.generate(root, root / "eval_multiGPU.py")
            output = root / "copy.py"
            output.write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                adapter.generate(root, output)
            with mock.patch.dict(adapter.SUPPORTED_AST, fingerprints, clear=True):
                (root / "utils/data_utils.py").write_text("value = 1\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Unsupported FlowER version"):
                    adapter.generate(root, root / "new.py")
            self.assertFalse((root / "new.py").exists())

    def test_marker_mismatch_is_explicit(self):
        with self.assertRaisesRegex(ValueError, "exactly one"):
            adapter.replace_once("missing", "marker", "replacement", "fixture")
        with self.assertRaisesRegex(ValueError, "exactly one"):
            adapter.replace_once("marker marker", "marker", "replacement", "fixture")


if __name__ == "__main__":
    unittest.main()
