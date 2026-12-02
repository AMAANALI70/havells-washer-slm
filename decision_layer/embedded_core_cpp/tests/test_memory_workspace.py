"""Strict C++11 capacity and reuse checks for resolver/rule workspaces."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = HERE.parent


class WorkspaceTests(unittest.TestCase):
    def test_capacity_errors_and_repeated_workspace_reuse(self):
        compiler = shutil.which("g++")
        if not compiler:
            self.skipTest("g++ is required for embedded-core workspace checks")
        with tempfile.TemporaryDirectory(prefix="slm-workspace-") as temp:
            executable = Path(temp) / "workspace_runner.exe"
            subprocess.run(
                [compiler, "-std=c++11", "-O2", "-Wall", "-Wextra", "-Werror", "-pedantic",
                 "-I", str(CORE), str(HERE / "memory_workspace_runner.cpp"),
                 str(CORE / "output_decoder.cpp"), str(CORE / "clause_aware_rule_processor.cpp"),
                 str(CORE / "candidate_intent_resolver.cpp"), "-o", str(executable)],
                check=True, capture_output=True, text=True,
            )
            run = subprocess.run([str(executable)], check=True, capture_output=True, text=True)
            self.assertEqual(run.stdout.strip(), "capacity_errors=3 workspace_reuse=pass stale_state=none")


if __name__ == "__main__":
    unittest.main()
