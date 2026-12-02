"""Strict host-native regression for the standalone state-aware command gate."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

CORE = Path(__file__).resolve().parents[1]


class StateAwareCommandCoreTests(unittest.TestCase):
    def test_state_transitions_and_default_deny(self):
        compiler = shutil.which("g++")
        if not compiler:
            self.skipTest("g++ is required for the C++ state-aware command core")
        with tempfile.TemporaryDirectory(prefix="washer-command-core-") as temp:
            executable = Path(temp) / "command_core.exe"
            subprocess.run(
                [compiler, "-std=c++11", "-O2", "-Wall", "-Wextra", "-Werror", "-pedantic",
                 "-I", str(CORE), str(CORE / "washer_command_core.cpp"),
                 str(CORE / "test_washer_command_core.cpp"), "-o", str(executable)],
                check=True, capture_output=True, text=True,
            )
            result = subprocess.run([str(executable)], check=True, capture_output=True, text=True)
            self.assertIn("8 embedded command-core assertions passed", result.stdout)


if __name__ == "__main__":
    unittest.main()
