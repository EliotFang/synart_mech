"""Export only checked public sources to a new directory or .zip, never Git history."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import zipfile

try:
    from .public_files import MAX_PUBLIC_FILE_BYTES, check_public, is_link, scan_text
except ImportError:
    from public_files import MAX_PUBLIC_FILE_BYTES, check_public, is_link, scan_text


class PublicReleaseError(ValueError):
    """A safe release cannot be created without review."""


def export_public(root: Path, output: Path | None = None, *, dry_run: bool = False) -> dict:
    root = Path(root).absolute()
    files, findings = check_public(root)
    if findings:
        summary = "\n".join(f"{item.path}:{item.line}:{item.category}" for item in findings)
        raise PublicReleaseError("Public release blocked:\n" + summary)
    destination = None
    if output is not None:
        destination = Path(output).absolute()
        canonical_root = root.resolve()
        canonical_destination = destination.resolve()
        if canonical_destination == canonical_root or canonical_root in canonical_destination.parents:
            raise PublicReleaseError("Output must be outside the source project")
        if destination.exists() or destination.is_symlink():
            raise PublicReleaseError("Output already exists; choose a new destination")
        if not destination.parent.is_dir():
            raise PublicReleaseError("Output parent must already exist")
        if any(is_link(parent) for parent in (destination.parent, *destination.parent.parents)):
            raise PublicReleaseError("Output must not pass through a linked directory")
    # Snapshot checked bytes, not metadata or paths into the source environment.
    # Recheck each snapshot so edits during inventory cannot introduce credentials.
    snapshots: list[tuple[str, bytes]] = []
    for path in files:
        if is_link(path):
            raise PublicReleaseError("Public source changed into a link during export")
        relative = path.relative_to(root).as_posix()
        if path.stat().st_size > MAX_PUBLIC_FILE_BYTES:
            raise PublicReleaseError(f"{relative}:0:unexpected_large_public_file")
        raw = path.read_bytes()
        if len(raw) > MAX_PUBLIC_FILE_BYTES:
            raise PublicReleaseError(f"{relative}:0:unexpected_large_public_file")
        try:
            findings = scan_text(relative, raw.decode("utf-8-sig"))
        except UnicodeError as exc:
            raise PublicReleaseError("Public source changed into unreadable text") from exc
        if findings or b"\0" in raw:
            raise PublicReleaseError(f"{relative}:0:public_source_changed_during_export")
        snapshots.append((relative, raw))
    report = {"dry_run": bool(dry_run or destination is None), "files": len(snapshots),
              "bytes": sum(len(raw) for _, raw in snapshots), "includes_git_history": False,
              "sha256": {name: hashlib.sha256(raw).hexdigest() for name, raw in snapshots}}
    if report["dry_run"]:
        return report
    assert destination is not None
    if destination.suffix.lower() == ".zip":
        # Exclusive creation prevents replacing any existing artifact.
        with destination.open("xb") as handle:
            with zipfile.ZipFile(handle, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
                for relative, raw in snapshots:
                    archive.writestr(relative, raw)
        report["format"] = "zip"
    else:
        destination.mkdir(exist_ok=False)
        for relative, raw in snapshots:
            path = destination.joinpath(*relative.split("/"))
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as handle:
                handle.write(raw)
        report["format"] = "directory"
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, help="New directory or .zip outside the project; omitted means dry-run")
    parser.add_argument("--dry-run", action="store_true", help="Validate and inventory without writing")
    args = parser.parse_args(argv)
    try:
        report = export_public(args.root, args.output, dry_run=args.dry_run)
    except PublicReleaseError as exc:
        print(str(exc))
        return 1
    except (OSError, ValueError):
        print(".:0:cannot_complete_public_export")
        return 1
    mode = "Dry-run" if report["dry_run"] else "Exported"
    print(f"{mode}: {report['files']} public files, {report['bytes']} bytes; Git history excluded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
