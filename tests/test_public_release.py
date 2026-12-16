"""User-run tests for public inventory, redacted reporting and safe exports."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import subprocess
import struct
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import zlib

from scripts.check_public import main as check_main
from scripts.export_public import PublicReleaseError, export_public
from scripts.public_files import allowed_relative, check_public, scan_text, scan_bytes

ROOT = Path(__file__).resolve().parents[1]


class PublicReleaseTests(unittest.TestCase):
    def setUp(self):
        temporary = ROOT / ".tmp"
        temporary.mkdir(exist_ok=True)
        self.context = tempfile.TemporaryDirectory(dir=temporary, prefix="public-release-")
        self.addCleanup(self.context.cleanup)
        self.base = Path(self.context.name)
        self.source = self.base / "source"
        self.source.mkdir()
        self.write("README.md", "# Public example\n")
        self.write("synart_mech/model.py", "VALUE = 1\n")
        self.write("configs/train.json", '{"train_manifest": "../data/train/training.jsonl"}\n')
        self.write("physics_backend/upstream_notices/LICENSE.txt", "Official attribution: maintainer@science.invalid\n")

    def write(self, name, text):
        path = self.source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    @staticmethod
    def png_chunk(kind, payload):
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xffffffff)

    def png(self, *, width=1, height=1, pixel_stream=None, metadata=b""):
        header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
        pixels = zlib.compress(b"\0\xff\xff\xff") if pixel_stream is None else pixel_stream
        return (b"\x89PNG\r\n\x1a\n" + self.png_chunk(b"IHDR", header) + metadata
                + self.png_chunk(b"IDAT", pixels) + self.png_chunk(b"IEND", b""))

    def write_png(self, raw=None):
        path = self.source / "docs" / "architecture.png"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(self.png() if raw is None else raw)
        return path

    def test_allowlist_excludes_data_environment_private_and_archives(self):
        excluded = ["data/record.npz", "runs/last.pt", "synart_mech_env/bin/python", "reports/report.md",
                    "dist/archive.zip", ".migration_backups/README.md", "configs/archive/old.json",
                    "configs/train.local.json", "configs/.local/train.json", "scripts/__pycache__/cache.pyc",
                    "private/README.md", ".git/config", "private_notes.md"]
        for relative in excluded:
            self.assertFalse(allowed_relative(relative), relative)
            self.write(relative, "local-only content")
        # Do not invoke Git for this fixture: the fake .git directory is not a repository.
        files, findings = check_public(self.source, inspect_git=False)
        self.assertEqual(findings, [])
        self.assertEqual(len(files), 4)
        self.assertTrue(allowed_relative("gpu_env.sh"))
        self.assertTrue(allowed_relative("SINGLE_STEP_EVALUATION.md"))
        self.assertTrue(allowed_relative(".gitattributes"))
        self.assertTrue(allowed_relative("physics_backend/upstream_notices/LICENSE.txt"))
        self.assertTrue(allowed_relative("physics_backend/upstream_notices/Upstream-LICENSE"))
        self.assertFalse(allowed_relative("../README.md"))

    def test_current_release_docs_export_but_private_assets_do_not(self):
        public_docs = ("MODEL_CARD.md", "RELEASING.md", "ELECTRONIC_VALIDATION.md",
                       "docs/ARCHITECTURE_ELECTRONIC.md")
        for name in public_docs:
            self.write(name, "# Public documentation\n")
            self.assertTrue(allowed_relative(name))
        diagram = self.source / "docs/architecture_electronic_current.png"
        diagram.write_bytes(self.png())
        for name in ("release/weights/best.pt", "checkpoints/config.snapshot.json",
                     "analysis_1000/metrics.json", "docs/private_notes.md"):
            self.write(name, "private fixture")
            self.assertFalse(allowed_relative(name))
        output = self.base / "release-source.zip"
        export_public(self.source, output)
        with zipfile.ZipFile(output) as archive:
            names = set(archive.namelist())
            self.assertTrue(set(public_docs).issubset(names))
            self.assertIn("docs/architecture_electronic_current.png", names)
            self.assertFalse(any(name.startswith(("release/", "checkpoints/", "analysis_1000/"))
                                 for name in names))

    def test_personal_values_are_detected_but_never_printed(self):
        home = "/" + "home/" + "private-sample-account" + "/data/train.jsonl"
        token = "ghp_" + "a" * 36
        email = "private-sample" + "@" + "mail.test"
        self.write("README.md", "\n".join([home, token, email]))
        captured = io.StringIO()
        with redirect_stdout(captured):
            status = check_main(["--root", str(self.source)])
        output = captured.getvalue()
        self.assertEqual(status, 1)
        for value in (home, token, email, "private-sample-account"):
            self.assertNotIn(value, output)
        self.assertIn("README.md:1:personal_home_path", output)
        self.assertIn("access_token", output)
        self.assertIn("personal_email_review", output)

    def test_protocols_and_generic_path_fixtures_are_allowed(self):
        text = "env://\n/tmp/state.npz\nC:/data/state.npz\n../data/train.jsonl\n${HOME}/project\nuser@example.com\n"
        self.assertEqual(scan_text("tests/fixture.py", text), [])

    def test_official_attribution_email_exception_is_file_scoped(self):
        text = "Maintainer: " + "public-contact" + "@" + "project.test"
        self.assertEqual(scan_text("physics_backend/upstream_notices/LICENSE.txt", text), [])
        self.assertEqual(scan_text("physics_backend/upstream_notices/Upstream-LICENSE", text), [])
        self.assertTrue(scan_text("README.md", text))
        key = "-----BEGIN " + "PRIVATE KEY-----"
        self.assertTrue(scan_text("physics_backend/upstream_notices/LICENSE.txt", key))

    def test_default_export_is_dry_run_and_excludes_private_files(self):
        self.write("synart_mech_env/private.txt", "not public")
        report = export_public(self.source)
        self.assertTrue(report["dry_run"])
        self.assertEqual(report["files"], 4)
        destination = self.base / "public-source"
        export_public(self.source, destination, dry_run=True)
        self.assertFalse(destination.exists())
        report = export_public(self.source, destination)
        self.assertFalse(report["includes_git_history"])
        self.assertTrue((destination / "synart_mech/model.py").is_file())
        self.assertFalse((destination / "synart_mech_env").exists())
        with self.assertRaises(PublicReleaseError):
            export_public(self.source, destination)

    def test_zip_contents_match_directory_inventory(self):
        destination = self.base / "public-source.zip"
        report = export_public(self.source, destination)
        with zipfile.ZipFile(destination) as archive:
            self.assertEqual(set(archive.namelist()), set(report["sha256"]))
            self.assertEqual(archive.read("README.md"), (self.source / "README.md").read_bytes())
        with self.assertRaises(PublicReleaseError):
            export_public(self.source, destination)

    def test_export_refuses_source_descendants_and_findings(self):
        with self.assertRaises(PublicReleaseError):
            export_public(self.source, self.source / "release")
        self.write("README.md", "/" + "home/" + "private-account" + "/records\n")
        with self.assertRaises(PublicReleaseError):
            export_public(self.source, self.base / "public-source")
        self.assertFalse((self.base / "public-source").exists())

    def test_linked_sources_are_rejected_and_not_followed(self):
        outside = self.base / "outside.py"
        outside.write_text("PRIVATE = True\n", encoding="utf-8")
        try:
            (self.source / "scripts").mkdir()
            (self.source / "scripts/linked.py").symlink_to(outside)
        except OSError as exc:
            self.skipTest(f"Symlink privilege unavailable: {type(exc).__name__}")
        files, findings = check_public(self.source)
        self.assertTrue(any(item.category == "linked_public_path" for item in findings))
        self.assertNotIn(self.source / "scripts/linked.py", files)
        with self.assertRaises(PublicReleaseError):
            export_public(self.source, self.base / "public-source")

    def test_tracked_private_path_blocks_release_even_if_gitignored(self):
        (self.source / ".git").mkdir()
        tracked = subprocess.CompletedProcess([], 0, b"README.md\0runs/last.pt\0", b"")
        with patch("scripts.public_files.subprocess.run", return_value=tracked):
            _, findings = check_public(self.source)
        self.assertTrue(any(item.path == "runs/last.pt" and item.category == "tracked_outside_public_allowlist"
                            for item in findings))

    def test_chinese_readme_and_only_exact_png_are_exported(self):
        self.write("README.zh-CN.md", "# Public documentation\n")
        diagram = self.write_png()
        self.write("docs/private.png", "excluded")
        self.write("docs/unknown.bin", "excluded")
        self.assertTrue(allowed_relative("docs/architecture.png"))
        for name in ("docs/private.png", "docs/sub/architecture.png", "docs/ARCHITECTURE.png", "docs/unknown.bin"):
            self.assertFalse(allowed_relative(name), name)
        report = export_public(self.source, self.base / "with-diagram.zip")
        self.assertEqual(report["images_require_manual_privacy_review"], ["docs/architecture.png"])
        with zipfile.ZipFile(self.base / "with-diagram.zip") as archive:
            self.assertEqual(archive.read("docs/architecture.png"), diagram.read_bytes())
            self.assertIn("README.zh-CN.md", archive.namelist())
            self.assertNotIn("docs/private.png", archive.namelist())

    def test_png_metadata_and_bytes_after_iend_are_rejected(self):
        invalid = [self.png(metadata=self.png_chunk(b"tEXt", b"Comment\0private")),
                   self.png(metadata=self.png_chunk(b"iTXt", b"private")),
                   self.png() + b"private trailing data"]
        for raw in invalid:
            with self.subTest(raw_length=len(raw)):
                self.write_png(raw)
                _, findings = check_public(self.source)
                self.assertTrue(any(item.path == "docs/architecture.png" for item in findings))
                with self.assertRaises(PublicReleaseError):
                    export_public(self.source)

    def test_png_crc_dimensions_filters_and_streams_are_checked(self):
        corrupt_crc = bytearray(self.png())
        corrupt_crc[-1] ^= 1
        invalid = [b"not a PNG", bytes(corrupt_crc), self.png(width=0), self.png(width=9000),
                   self.png(pixel_stream=zlib.compress(b"\5\xff\xff\xff")),
                   self.png(pixel_stream=zlib.compress(b"too many pixel bytes")),
                   self.png(pixel_stream=zlib.compress(b"\0\xff\xff\xff") + zlib.compress(b"hidden")),
                   self.png()[:-12]]
        for raw in invalid:
            with self.subTest(raw_length=len(raw)):
                self.assertTrue(scan_bytes("docs/architecture.png", raw))
        self.assertEqual(scan_bytes("docs/architecture.png", self.png()), [])

    def test_snapshot_png_is_rechecked_after_inventory(self):
        diagram = self.write_png(self.png() + b"extra")
        with patch("scripts.export_public.check_public", return_value=([diagram], [])):
            with self.assertRaises(PublicReleaseError):
                export_public(self.source)

    def test_unapproved_binary_path_is_never_treated_as_png(self):
        self.assertTrue(scan_bytes("synart_mech/pretend.py", self.png()))


if __name__ == "__main__":
    unittest.main()
