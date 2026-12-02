"""Read-only public release check. Exit 1 means review is required."""
from __future__ import annotations

import argparse
from pathlib import Path

try:
    from .public_files import check_public
except ImportError:
    from public_files import check_public


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    try:
        files, findings = check_public(args.root)
    except (ValueError, OSError):
        print(".:0:cannot_inspect_project_root")
        return 1
    for finding in findings:
        print(f"{finding.path}:{finding.line}:{finding.category}")
    print(f"Public files: {len(files)}; findings: {len(findings)}")
    print("Git history is not scanned. Export a new public tree; manually review scientific data and attribution.")
    return int(bool(findings))


if __name__ == "__main__":
    raise SystemExit(main())
