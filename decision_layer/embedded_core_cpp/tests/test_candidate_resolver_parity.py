"""Three-way fixture check: Python golden reference against the C++11 resolver."""
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = HERE.parent
FIXTURE = HERE / "fixtures" / "candidate_resolver_golden.json"
OPTIONS = ["CHILD_LOCK", "DRUM_CLEAN", "EXTRA_RINSE", "PREWASH", "SOAK", "STAIN_REMOVAL", "STEAM"]


def scalar(value):
    if value is None:
        return "~"
    if isinstance(value, bool):
        return "b:" + ("1" if value else "0")
    if isinstance(value, (int, float)):
        return "n:" + str(value)
    return "s:" + value.encode("utf-8").hex()


def bits(values):
    return "".join("1" if name in (values or []) else "0" for name in OPTIONS)


def protocol(case):
    raw, adj = case["raw_predictions"], case["adjusted_predictions"]
    fields = [
        case["text"].encode("utf-8").hex(),
        scalar(raw.get("intent")), scalar(raw.get("program_concept")),
        scalar(raw.get("temperature")), scalar(raw.get("temperature_source")),
        scalar(raw.get("temperature_constraint")), scalar(raw.get("spin_speed")),
        bits(raw.get("options")),
        scalar(adj.get("intent")), scalar(adj.get("program_concept")),
        scalar(adj.get("temperature")), scalar(adj.get("temperature_source")),
        scalar(adj.get("temperature_constraint")), scalar(adj.get("spin_speed")),
        bits(raw.get("disabled_options")), bits(adj.get("options")),
        bits(adj.get("disabled_options")),
        "1" if case["rule_trace"]["program_rule"]["matched"] else "0",
    ]
    return "|".join(fields)


class CandidateResolverParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("g++")
        if not compiler:
            raise unittest.SkipTest("g++ is required for the C++ parity runner")
        cls.tmp = tempfile.TemporaryDirectory(prefix="candidate-resolver-")
        cls.exe = Path(cls.tmp.name) / ("runner.exe" if os.name == "nt" else "runner")
        sources = [CORE / "output_decoder.cpp", CORE / "clause_aware_rule_processor.cpp",
                   CORE / "candidate_intent_resolver.cpp", HERE / "candidate_resolver_runner.cpp"]
        subprocess.run([compiler, "-std=c++11", "-O2", "-Wall", "-Wextra", "-Werror", "-pedantic",
                        *map(str, sources), "-o", str(cls.exe)], check=True, capture_output=True, text=True)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "tmp"):
            cls.tmp.cleanup()

    def test_python_golden_matches_cpp_intermediates(self):
        fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        lines = [protocol(case) for case in fixture["cases"]]
        run = subprocess.run([str(self.exe)], input="\n".join(lines) + "\n", check=True,
                             capture_output=True, text=True, encoding="utf-8")
        outputs = [json.loads(line) for line in run.stdout.splitlines()]
        self.assertEqual(len(outputs), len(fixture["cases"]))
        for case, actual in zip(fixture["cases"], outputs):
            with self.subTest(case=case["id"]):
                expected = case["expected"]
                self.assertEqual(actual["resolved_predictions"], expected["resolved_predictions"])
                self.assertEqual(actual["candidate_trace"], expected["candidate_trace"])


if __name__ == "__main__":
    unittest.main()
