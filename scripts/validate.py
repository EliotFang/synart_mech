"""Run functional CPU tests and record reproducible results; no GPU benchmark."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import importlib.metadata
import json
from pathlib import Path
import sys
import time
import unittest

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
parser = argparse.ArgumentParser()
parser.add_argument("--output", default=str(root / ".work" / "validation"))
args = parser.parse_args()
out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
with (out / "tests.log").open("w", encoding="utf-8") as stream:
    with redirect_stdout(stream), redirect_stderr(stream):
        suite = unittest.defaultTestLoader.discover(str(root / "tests"))
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
versions = {}
for name in ("torch", "numpy", "rdkit"):
    try:
        versions[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        versions[name] = None
report = {"tests_run": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
          "skipped": len(result.skipped), "successful": result.wasSuccessful(),
          "elapsed_seconds": time.perf_counter() - started, "python": sys.version, "dependencies": versions,
          "scope": "CPU functional tests; not predictive chemistry accuracy or hardware performance"}
(out / "result.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False))
raise SystemExit(0 if result.wasSuccessful() else 1)
