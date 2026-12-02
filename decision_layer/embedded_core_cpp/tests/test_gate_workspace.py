"""C++11 capacity checks for the reusable execution-gate scratch workspace."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = HERE.parent


class GateWorkspaceTests(unittest.TestCase):
    def test_capacity_and_reuse(self):
        compiler = shutil.which("g++")
        if not compiler:
            self.skipTest("g++ is required for embedded-core gate workspace checks")
        with tempfile.TemporaryDirectory(prefix="slm-gate-workspace-") as temp:
            executable = Path(temp) / "gate_workspace.exe"
            subprocess.run(
                [compiler, "-std=c++11", "-O2", "-Wall", "-Wextra", "-Werror", "-pedantic",
                 "-I", str(CORE), str(HERE / "gate_workspace_runner.cpp"),
                 str(CORE / "execution_safety_gate.cpp"), str(CORE / "output_decoder.cpp"),
                 "-o", str(executable)],
                check=True, capture_output=True, text=True,
            )
            result = subprocess.run([str(executable)], check=True, capture_output=True, text=True)
            self.assertRegex(result.stdout.strip(),
                             r"^gate_capacity_checks=4 workspace_reuse=pass request_context_bytes=\d+$")


if __name__ == "__main__":
    unittest.main()
