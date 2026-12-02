"""User-run tests for public inventory, redacted reporting and safe exports."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts.check_public import main as check_main
from scripts.export_public import PublicReleaseError, export_public
from scripts.public_files import allowed_relative, check_public, scan_text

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
        self.assertTrue(allowed_relative(".gitattributes"))
        self.assertTrue(allowed_relative("physics_backend/upstream_notices/LICENSE.txt"))
        self.assertTrue(allowed_relative("physics_backend/upstream_notices/Upstream-LICENSE"))
        self.assertFalse(allowed_relative("../README.md"))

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


if __name__ == "__main__":
    unittest.main()
