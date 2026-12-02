"""Ownership, reset, trimming, and compatibility checks for tokenizer scratch reuse."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


CORE = Path(__file__).resolve().parents[1]


class TokenizerWorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            raise unittest.SkipTest("A C++11 compiler is required for workspace tests")
        cls.temp = tempfile.TemporaryDirectory(prefix="exp3d6-tokenizer-workspace-")
        cls.binary = Path(cls.temp.name) / "tokenizer_workspace_runner.exe"
        subprocess.run(
            [compiler, "-std=c++11", "-O2", "-Wall", "-Wextra", "-Werror", "-pedantic",
             str(CORE / "tests/tokenizer_workspace_runner.cpp"),
             str(CORE / "wordpiece_tokenizer.cpp"), "-o", str(cls.binary)],
            check=True, cwd=CORE, capture_output=True, text=True,
        )

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "temp"):
            cls.temp.cleanup()

    def test_workspace_ownership_reset_trim_errors_and_compatibility(self):
        result = subprocess.run([str(self.binary)], check=True, capture_output=True, text=True)
        self.assertEqual(result.stdout.strip(),
                         "PASS workspace ownership reset trim early-errors independent-workspaces backward-compatibility")


if __name__ == "__main__":
    unittest.main()
