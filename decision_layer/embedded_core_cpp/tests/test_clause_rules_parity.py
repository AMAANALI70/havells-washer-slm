import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
CORE = Path(__file__).resolve().parents[1]
FIXTURE = CORE / "tests/fixtures/clause_rules_golden.json"


def encode_value(value):
    if value is None: return "~"
    if isinstance(value, bool): return "b:" + ("1" if value else "0")
    if isinstance(value, (int, float)): return "n:" + str(value)
    return "s:" + value.encode("utf-8").hex()


def encode_case(case):
    raw = case["raw_predictions"]
    options_order = ["CHILD_LOCK", "DRUM_CLEAN", "EXTRA_RINSE", "PREWASH", "SOAK", "STAIN_REMOVAL", "STEAM"]
    options = "".join("1" if x in raw["options"] else "0" for x in options_order)
    disabled = "".join("1" if x in raw["disabled_options"] else "0" for x in options_order)
    fields = [case["text"].encode("utf-8").hex(), encode_value(raw["program_concept"]),
              encode_value(raw["temperature"]), encode_value(raw["temperature_source"]),
              encode_value(raw["temperature_constraint"]), encode_value(raw["spin_speed"]), options, disabled]
    return "|".join(fields)


class ClauseRulesParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler: raise unittest.SkipTest("g++ or clang++ is required")
        cls.temp = tempfile.TemporaryDirectory(prefix="exp3d6-clause-rules-")
        cls.binary = Path(cls.temp.name) / "clause_rules_runner.exe"
        subprocess.run([compiler, "-std=c++11", "-O2", "-Wall", "-Wextra", "-Werror", "-pedantic",
                        str(CORE / "output_decoder.cpp"), str(CORE / "clause_aware_rule_processor.cpp"),
                        str(CORE / "tests/clause_rules_runner.cpp"), "-o", str(cls.binary)],
                       check=True, capture_output=True, text=True)
        cls.fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_all_shared_python_cases_match_cpp_adjustments_and_trace(self):
        payload = "\n".join(encode_case(c) for c in self.fixture["cases"]) + "\n"
        completed = subprocess.run([str(self.binary)], input=payload, capture_output=True, text=True, encoding="utf-8", check=True)
        outputs = [json.loads(line) for line in completed.stdout.splitlines()]
        self.assertEqual(len(outputs), len(self.fixture["cases"]))
        for case, actual in zip(self.fixture["cases"], outputs):
            with self.subTest(case=case["id"]):
                self.assertEqual(actual["adjusted_predictions"], case["expected"]["adjusted_predictions"])
                self.assertEqual(actual["rule_trace"], case["expected"]["rule_trace"])

    def test_python_canonical_stage_matches_saved_fixture(self):
        import sys
        exp = ROOT / "SLM/experiments/experiment_3d_6_revision"
        sys.path.insert(0, str(exp))
        from inference_exp3d_6 import ClauseAwareRuleProcessor, DEFAULT_RULES_PATH, apply_clause_aware_rules
        processor = ClauseAwareRuleProcessor(DEFAULT_RULES_PATH)
        for case in self.fixture["cases"]:
            adjusted, trace = apply_clause_aware_rules(case["text"], case["raw_predictions"], processor)
            self.assertEqual(adjusted, case["expected"]["adjusted_predictions"], case["id"])
            self.assertEqual(trace, case["expected"]["rule_trace"], case["id"])


if __name__ == "__main__": unittest.main()
