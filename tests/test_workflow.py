"""Lightweight integrity and execution tests for the BOAS EEG repository."""

import ast
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.workflow import (
    SOURCE, SEEDS, IMPLEMENTATION, sha, workspace
)


class RepositoryTests(unittest.TestCase):

    def test_python_sources(self):
        for folder in ("src", "scripts", "tests"):
            for path in (ROOT / folder).rglob("*.py"):
                with self.subTest(file=path.name):
                    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    def test_fixed_seeds(self):
        self.assertEqual(SEEDS, (7, 42, 99, 123, 2025))

    def test_original_implementation_integrity(self):
        registry = json.loads(
            (ROOT / "configs/artifact_registry.json").read_text(encoding="utf-8")
        )
        for name in SOURCE:
            with self.subTest(script=name):
                expected = registry["original_source_hashes"]["scripts/" + name]
                self.assertEqual(sha(IMPLEMENTATION / name), expected)

    def test_workspace_initialization(self):
        runs = ROOT / "runs"
        runs.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="test-", dir=runs
        ) as folder:
            path = workspace(Path(folder), create=True)
            self.assertTrue((path / "WORKSPACE.json").is_file())

            for name in SOURCE:
                self.assertEqual(
                    sha(path / "scripts" / name),
                    sha(IMPLEMENTATION / name)
                )

            self.assertEqual(workspace(path), path)

    def test_workspace_boundary(self):
        with self.assertRaises(SystemExit):
            workspace(ROOT, create=True)

    def test_upstream_licenses(self):
        expected = {
            "TinySleepNet": "b8ff9ab2c93331dbc050c9b95074a1e1c469c5746833e72d7385fa6223c74d4a",
            "DeepSleepNet": "d8183d8a7dd31a602208b1bf06a8395da730dc5a02dc0f00e97ce2cf2dfdaff2",
            "SleepDG": "495ea4b1d2911220b8f6d5f9b30f76b0c8460effca42a6c85169ba76e9af766b",
        }
        for name, digest in expected.items():
            with self.subTest(model=name):
                path = ROOT / "licenses" / f"{name}-LICENSE.txt"
                self.assertEqual(sha(path), digest)

    def test_command_line_entrypoints(self):
        scripts = (
            "01_environment.py",
            "02_preprocessing.py",
            "03_training.py",
            "04_evaluation.py",
            "05_results.py",
        )
        for name in scripts:
            with self.subTest(script=name):
                result = subprocess.run(
                    [sys.executable, "-B", str(ROOT / "scripts" / name), "--help"],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout.lower())


if __name__ == "__main__":
    unittest.main()
