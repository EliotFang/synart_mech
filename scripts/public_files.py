"""Explicit public-source inventory and conservative privacy checks (stdlib only).

This is a release guard, not a proof that material is anonymous. It never reads
training data or installed environments. Findings omit matched source contents.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath
import re
import stat
import struct
import subprocess
import zlib

PUBLIC_DIRECTORIES = frozenset({"synart_mech", "physics_backend", "configs", "scripts", "tests", "slurm"})
PUBLIC_ROOT_FILES = frozenset({
    "pyproject.toml", "run.py", ".gitignore", ".gitattributes", "gpu_env.sh", "README.md", "README.zh-CN.md", "README_HPC.md",
    "README_HPC_MULTI_GPU.md", "ARCHITECTURE.md", "BATCH_TRAINING.md", "PRIOR_ART.md",
    "PROGRESS.md", "VALIDATION.md", "SINGLE_STEP_EVALUATION.md", "ELECTRONIC_VALIDATION.md",
    "MODEL_CARD.md", "RELEASING.md",
})
PUBLIC_EXTENSIONS = frozenset({".py", ".json", ".md", ".sh", ".sbatch", ".toml"})
EXCLUDED_PARTS = frozenset({
    ".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".cache", ".tmp",
    ".venv", "venv", "env", "synart_mech_env", "archive", "archives", ".local", "local",
    "private", ".private", ".migration_backups", "runs", "data", "reports", "dist", "build", "outputs",
})
MAX_PUBLIC_FILE_BYTES = 8 * 1024 * 1024
# Exact, reviewed documentation asset names only: arbitrary docs binaries are
# not part of the public inventory. Pixel content still needs human review.
PUBLIC_PNG_FILES = frozenset({"docs/architecture.png", "docs/architecture_electronic_current.png"})
PUBLIC_DOC_FILES = frozenset({"docs/ARCHITECTURE_ELECTRONIC.md"})
PUBLIC_ASSET_DIRECTORIES = frozenset(path.split("/", 1)[0] for path in PUBLIC_PNG_FILES | PUBLIC_DOC_FILES)
MAX_PUBLIC_PNG_DIMENSION = 8192
MAX_PUBLIC_PNG_PIXELS = 16 * 1024 * 1024
PLACEHOLDER_WORDS = frozenset({"example", "example-user", "username", "user", "your-user", "placeholder"})


@dataclass(frozen=True, order=True)
class Finding:
    path: str
    line: int
    category: str


def _notice_name(name: str) -> bool:
    return any(name.upper() == prefix or name.upper().startswith(prefix + ".")
               or name.upper().startswith(prefix + "-") or name.upper().endswith("-" + prefix)
               for prefix in ("LICENSE", "LICENCE", "COPYING", "NOTICE"))


def allowed_relative(relative: str | PurePosixPath) -> bool:
    """Accept source/documentation only; private/runtime content is denylisted first."""
    path = PurePosixPath(str(relative).replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or not path.parts:
        return False
    parts = tuple(part.lower() for part in path.parts)
    if any(part in EXCLUDED_PARTS or part.endswith(".egg-info") or part.endswith(".local")
           or ".local." in part for part in parts):
        return False
    if len(path.parts) == 1:
        return path.name in PUBLIC_ROOT_FILES or _notice_name(path.name)
    if path.as_posix() in PUBLIC_PNG_FILES | PUBLIC_DOC_FILES:
        return True
    if path.parts[0] not in PUBLIC_DIRECTORIES:
        return False
    return (path.suffix.lower() in PUBLIC_EXTENSIONS or _notice_name(path.name)
            or (path.parts[:2] == ("physics_backend", "upstream_notices") and path.suffix.lower() == ".txt"))


def is_link(path: Path) -> bool:
    """Reject symlinks and Windows directory junction/reparse points."""
    metadata = path.lstat()
    return stat.S_ISLNK(metadata.st_mode) or bool(
        getattr(metadata, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def public_inventory(root: Path) -> tuple[list[Path], list[Finding]]:
    root = Path(root).absolute()
    if not root.is_dir() or is_link(root):
        raise ValueError("Project root must be an existing regular directory, not a link")
    files: list[Path] = []
    findings: list[Finding] = []
    for item in sorted(root.iterdir(), key=lambda path: path.name):
        relevant = item.name in (PUBLIC_DIRECTORIES | PUBLIC_ASSET_DIRECTORIES) or allowed_relative(item.name)
        if not relevant:
            continue
        if is_link(item):
            findings.append(Finding(item.name, 0, "linked_public_path"))
            continue
        if item.is_file():
            if allowed_relative(item.name):
                files.append(item)
            continue
        if item.name not in (PUBLIC_DIRECTORIES | PUBLIC_ASSET_DIRECTORIES):
            continue
        for directory, children, names in os.walk(item, followlinks=False):
            folder = Path(directory)
            safe_children = []
            for child in sorted(children):
                child_path = folder / child
                relative = child_path.relative_to(root).as_posix()
                if is_link(child_path):
                    findings.append(Finding(relative, 0, "linked_public_path"))
                elif (child.lower() not in EXCLUDED_PARTS and not child.lower().endswith((".egg-info", ".local"))
                      and ".local." not in child.lower()):
                    safe_children.append(child)
            children[:] = safe_children
            for name in sorted(names):
                path = folder / name
                relative = path.relative_to(root).as_posix()
                if is_link(path):
                    findings.append(Finding(relative, 0, "linked_public_path"))
                elif allowed_relative(relative):
                    files.append(path)
    return sorted(files), findings


EMAIL = re.compile(r"(?<![\w.+-])[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}(?![\w.-])", re.I)
HOME_PATH = re.compile(r"(?:[A-Z]:[\\/](?:Users|Documents and Settings)[\\/]|/(?:home|Users)/)([^\s/\\\"'<>`{}$;,)]+)", re.I)
WINDOWS_PATH = re.compile(r"(?<![\w])([A-Z]:[\\/])([^\s\"'<>`]+)", re.I)
SITE_PATH = re.compile(r"/(?:gpfs|lustre|beegfs|panfs)/[^\s\"'<>`]+", re.I)
PRIVATE_KEY = re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----")
ACCESS_TOKEN = re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|AKIA[A-Z0-9]{16}|xox[baprs]-[A-Za-z0-9-]{20,}|sk-(?:proj-)?[A-Za-z0-9_-]{30,})\b")
SECRET_ASSIGNMENT = re.compile(r"\b(?:password|passwd|api_key|access_token|secret_key|client_secret|aws_secret_access_key|github_token|pypi_token|hf_token)\b[\"']?\s*[:=]\s*[\"']([^\"'\s]{8,})[\"']", re.I)
URL_PASSWORD = re.compile(r"https?://[^\s/:@]+:[^\s/@]+@", re.I)
SLURM_ACCOUNT = re.compile(r"^\s*#SBATCH\s+(?:--account(?:=|\s+)|-A\s+)([^\s#]+)")


def _placeholder(value: str) -> bool:
    lowered = value.lower()
    return (lowered in PLACEHOLDER_WORDS or lowered.startswith(("your_", "your-", "example_", "example-", "replace_", "replace-"))
            or "${" in lowered or "<" in lowered or lowered in {"changeme", "change-me", "redacted"})


def scan_text(relative: str, text: str) -> list[Finding]:
    """Only license/notice files can contain attribution email addresses.

    Reserved example.com/org/net and .invalid email domains are safe elsewhere.
    Generic C:/data and C:/example fixtures are allowed, as are /tmp and env://.
    No site-specific user identity or credential appears in these rules.
    """
    path = PurePosixPath(relative)
    attribution = _notice_name(path.name) or path.parts[:2] == ("physics_backend", "upstream_notices")
    findings: set[Finding] = set()
    for number, line in enumerate(text.splitlines(), 1):
        def report(category: str) -> None:
            findings.add(Finding(relative, number, category))
        for match in HOME_PATH.finditer(line):
            if not _placeholder(match.group(1)):
                report("personal_home_path")
        for match in WINDOWS_PATH.finditer(line):
            tail = match.group(2).replace("\\", "/").lower().rstrip(".,);]")
            first = tail.split("/", 1)[0]
            if first not in {"data", "example", "examples", "tmp"} and not _placeholder(first):
                report("absolute_workstation_path")
        if SITE_PATH.search(line):
            report("site_absolute_storage_path")
        if not attribution:
            for match in EMAIL.finditer(line):
                domain = match.group(0).rsplit("@", 1)[1].lower()
                if domain not in {"example.com", "example.org", "example.net"} and not domain.endswith(".invalid"):
                    report("personal_email_review")
        if PRIVATE_KEY.search(line):
            report("private_key")
        if ACCESS_TOKEN.search(line):
            report("access_token")
        if URL_PASSWORD.search(line):
            report("url_embedded_credentials")
        for match in SECRET_ASSIGNMENT.finditer(line):
            if not _placeholder(match.group(1)):
                report("credential_assignment")
        match = SLURM_ACCOUNT.search(line)
        if match and not _placeholder(match.group(1)):
            report("site_slurm_account")
    return sorted(findings)


def _validate_public_png(raw: bytes) -> None:
    """Conservative stdlib-only validator for the allowlisted public RGB(A) diagrams.

    Only 8-bit noninterlaced RGB/RGBA IHDR, IDAT and IEND chunks are accepted.
    Metadata, comments, profiles, unknown chunks, invalid CRCs, excess pixels,
    extra compressed streams and bytes after IEND are rejected. This does not
    detect private text drawn into pixels or pixel steganography; review the
    rendered diagram before publication. The exporter never strips/re-encodes.
    """
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("png_invalid_signature")
    offset, expected, row_size, height = 8, None, None, None
    chunks = []
    ended = False
    while offset < len(raw):
        if offset + 12 > len(raw):
            raise ValueError("png_truncated_chunk")
        length = struct.unpack_from(">I", raw, offset)[0]
        kind = raw[offset + 4:offset + 8]
        end = offset + 12 + length
        if end > len(raw):
            raise ValueError("png_truncated_chunk")
        payload = raw[offset + 8:offset + 8 + length]
        crc = struct.unpack_from(">I", raw, end - 4)[0]
        if zlib.crc32(kind + payload) & 0xffffffff != crc:
            raise ValueError("png_invalid_crc")
        if kind == b"IHDR":
            if offset != 8 or length != 13 or expected is not None:
                raise ValueError("png_invalid_header")
            width, height, depth, color, compression, filtering, interlace = struct.unpack(">IIBBBBB", payload)
            if not (1 <= width <= MAX_PUBLIC_PNG_DIMENSION and 1 <= height <= MAX_PUBLIC_PNG_DIMENSION) or width * height > MAX_PUBLIC_PNG_PIXELS:
                raise ValueError("png_dimensions_outside_limits")
            if depth != 8 or color not in (2, 6) or (compression, filtering, interlace) != (0, 0, 0):
                raise ValueError("png_requires_8bit_noninterlaced_rgb_or_rgba")
            row_size = width * (3 if color == 2 else 4) + 1
            expected = row_size * height
        elif kind == b"IDAT":
            if expected is None or ended:
                raise ValueError("png_invalid_chunk_order")
            chunks.append(payload)
        elif kind == b"IEND":
            if expected is None or not chunks or length:
                raise ValueError("png_invalid_end")
            if end != len(raw):
                raise ValueError("png_trailing_data")
            ended = True
        else:
            raise ValueError("png_metadata_or_unapproved_chunk")
        offset = end
    if not ended or expected is None:
        raise ValueError("png_missing_end")
    try:
        inflater = zlib.decompressobj()
        pixels = inflater.decompress(b"".join(chunks), expected + 1)
    except zlib.error as error:
        raise ValueError("png_invalid_compressed_pixels") from error
    if len(pixels) != expected or not inflater.eof or inflater.unused_data or inflater.unconsumed_tail:
        raise ValueError("png_pixel_stream_length_or_trailing_data")
    if any(pixels[row * row_size] > 4 for row in range(height)):
        raise ValueError("png_invalid_row_filter")


def scan_bytes(relative: str, raw: bytes) -> list[Finding]:
    """One byte-level policy shared by inventory checking and export snapshots."""
    if len(raw) > MAX_PUBLIC_FILE_BYTES:
        return [Finding(relative, 0, "unexpected_large_public_file")]
    if PurePosixPath(relative.replace("\\", "/")).as_posix() in PUBLIC_PNG_FILES:
        try:
            _validate_public_png(raw)
            return []
        except ValueError as error:
            return [Finding(relative, 0, str(error))]
    if b"\0" in raw:
        return [Finding(relative, 0, "binary_in_public_source")]
    try:
        return scan_text(relative, raw.decode("utf-8-sig"))
    except UnicodeError:
        return [Finding(relative, 0, "unreadable_public_text")]


def _git_boundary(root: Path) -> list[Finding]:
    """Inspect tracked names only, never Git objects/history or private file bodies."""
    if not (root / ".git").exists():
        return []
    try:
        result = subprocess.run(["git", "-C", str(root), "ls-files", "-z"],
                                capture_output=True, check=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return [Finding(".git", 0, "cannot_inspect_git_tracked_files")]
    findings = []
    for name in result.stdout.decode("utf-8", errors="surrogateescape").split("\0"):
        if name and not allowed_relative(name):
            findings.append(Finding(name, 0, "tracked_outside_public_allowlist"))
    return findings


def check_public(root: Path, *, inspect_git: bool = True) -> tuple[list[Path], list[Finding]]:
    root = Path(root).absolute()
    files, findings = public_inventory(root)
    for path in files:
        relative = path.relative_to(root).as_posix()
        try:
            if path.stat().st_size > MAX_PUBLIC_FILE_BYTES:
                findings.append(Finding(relative, 0, "unexpected_large_public_file"))
                continue
            raw = path.read_bytes()
            findings.extend(scan_bytes(relative, raw))
        except (OSError, UnicodeError):
            findings.append(Finding(relative, 0, "unreadable_public_text"))
    if inspect_git:
        findings.extend(_git_boundary(root))
    return files, sorted(set(findings))
