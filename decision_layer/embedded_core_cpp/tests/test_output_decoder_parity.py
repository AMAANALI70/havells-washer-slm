import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
CORE = Path(__file__).resolve().parents[1]
FIXTURE = CORE / "tests/fixtures/output_decoder_golden.json"


class OutputDecoderParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            raise unittest.SkipTest("g++ or clang++ is required")
        cls.temp = tempfile.TemporaryDirectory(prefix="exp3d6-decoder-")
        cls.binary = Path(cls.temp.name) / "output_decoder_runner.exe"
        subprocess.run([compiler, "-std=c++11", "-O2", "-Wall", "-Wextra", "-Werror", "-pedantic",
                        str(CORE / "output_decoder.cpp"), str(CORE / "tests/output_decoder_runner.cpp"), "-o", str(cls.binary)],
                       check=True, capture_output=True, text=True)
        cls.fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def run_cpp(self, case, fault=None):
        payload = " ".join(str(v) for h in self.fixture["heads"] for v in case["logits"][h["name"]]) + "\n"
        args = [str(self.binary)] + ([fault] if fault else [])
        return subprocess.run(args, input=payload, capture_output=True, text=True, check=True).stdout.splitlines()

    def test_fixture_contract_has_all_31_heads(self):
        self.assertEqual(len(self.fixture["heads"]), 31)
        self.assertEqual(sum(h["width"] for h in self.fixture["heads"]), 189)

    def test_python_reference_matches_saved_python_generated_golden(self):
        import sys
        import torch
        sys.path.insert(0, str(ROOT / "SLM/experiments/experiment_3d_6_revision"))
        from evaluate_exp3d_6 import norm_scalar
        from output_decoder_reference import decode_output_tensors
        metadata = json.loads((ROOT / "SLM/experiments/experiment_3d_4/target_metadata.json").read_text(encoding="utf-8"))
        config = json.loads((ROOT / "SLM/experiments/experiment_3d_6_revision/config_exp3d_6.json").read_text(encoding="utf-8"))
        for case in self.fixture["cases"]:
            tensors = {name: torch.tensor([values], dtype=torch.float32) for name, values in case["logits"].items()}
            result = decode_output_tensors(tensors, metadata["scalar_vocab"], metadata["multilabel_vocab"], metadata["constraint_vocab"], config["decoding"]["options_thresholds"], config["decoding"]["disabled_options_threshold"], norm_scalar)
            self.assertEqual(result["raw_predictions"], case["expected"]["raw_predictions"])
            for name, expected in case["expected"]["intent_distribution"].items():
                self.assertAlmostEqual(result["intent_distribution"][name], expected, delta=1e-7)
            for name, expected in case["expected"]["per_head_confidences"].items():
                self.assertAlmostEqual(result["per_head_confidences"][name], expected, delta=1e-7)
        sample = self.fixture["cases"][0]["logits"]
        tensors = {name: torch.tensor([values], dtype=torch.float32) for name, values in sample.items()}
        with self.assertRaisesRegex(ValueError, "head set mismatch"):
            decode_output_tensors({k: v for k, v in tensors.items() if k != "intent"}, metadata["scalar_vocab"], metadata["multilabel_vocab"], metadata["constraint_vocab"], config["decoding"]["options_thresholds"], config["decoding"]["disabled_options_threshold"], norm_scalar)
        malformed = dict(tensors); malformed["intent"] = torch.zeros((1, 17), dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "Incompatible output intent"):
            decode_output_tensors(malformed, metadata["scalar_vocab"], metadata["multilabel_vocab"], metadata["constraint_vocab"], config["decoding"]["options_thresholds"], config["decoding"]["disabled_options_threshold"], norm_scalar)
        nonfinite = dict(tensors); nonfinite["intent"] = torch.full((1, 18), float("nan"), dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "Non-finite output intent"):
            decode_output_tensors(nonfinite, metadata["scalar_vocab"], metadata["multilabel_vocab"], metadata["constraint_vocab"], config["decoding"]["options_thresholds"], config["decoding"]["disabled_options_threshold"], norm_scalar)

    def test_all_python_golden_cases_match_cpp(self):
        for case in self.fixture["cases"]:
            with self.subTest(case=case["name"]):
                lines = self.run_cpp(case)
                self.assertEqual(lines[0], "OK")
                pos = 1
                for head in self.fixture["heads"]:
                    if head["kind"] == "scalar":
                        idx, conf, value_type, value_text = lines[pos].split(); pos += 1
                        expected_val = case["expected"]["raw_predictions"][head["name"]]
                        expected_idx = max(range(head["width"]), key=lambda i: case["logits"][head["name"]][i])
                        self.assertEqual(int(idx), expected_idx)
                        self.assertAlmostEqual(float(conf), case["expected"]["per_head_confidences"][head["name"]], delta=2e-6)
                        if expected_val is None: expected_type, expected_text = 0, "_"
                        elif isinstance(expected_val, bool): expected_type, expected_text = 3, str(expected_val).lower()
                        elif isinstance(expected_val, (int, float)): expected_type, expected_text = 2, str(expected_val)
                        else: expected_type, expected_text = 1, str(expected_val)
                        self.assertEqual(int(value_type), expected_type)
                        self.assertEqual(value_text, expected_text)
                    elif head["kind"] == "multi":
                        mask = lines[pos]; pos += 1
                        expected = case["expected"]["raw_predictions"][head["name"]]
                        self.assertEqual(mask, "".join("1" if label in expected else "0" for label in head["labels"]))
                    else:
                        idx, conf, value_type, value_text = lines[pos].split(); pos += 1
                        key = head["name"]
                        expected_idx = max(range(head["width"]), key=lambda i: case["logits"][key][i])
                        self.assertEqual(int(idx), expected_idx)
                        self.assertAlmostEqual(float(conf), case["expected"]["per_head_confidences"][key], delta=2e-6)
                        expected_val = case["expected"]["raw_predictions"]["constraints"].get(key.split("::", 1)[1])
                        if expected_val is None: expected_type, expected_text = 0, "_"
                        elif isinstance(expected_val, bool): expected_type, expected_text = 3, str(expected_val).lower()
                        elif isinstance(expected_val, (int, float)): expected_type, expected_text = 2, str(expected_val)
                        else: expected_type, expected_text = 1, str(expected_val)
                        self.assertEqual(int(value_type), expected_type)
                        self.assertEqual(value_text, expected_text)
                c = [float(v) for v in lines[pos].split()]
                self.assertEqual(len(c), 18)
                for label, actual in zip(self.fixture["heads"][0]["labels"], c):
                    self.assertAlmostEqual(actual, case["expected"]["intent_distribution"][label], delta=2e-6)

    def test_invalid_tensor_inputs_are_rejected(self):
        case = self.fixture["cases"][0]
        for fault, message in [("missing", "ERROR missing_head"), ("extra", "ERROR unexpected_head"), ("duplicate", "ERROR duplicate_head"), ("wrong_type", "ERROR wrong_type"), ("wrong_rank", "ERROR wrong_rank"), ("wrong_width", "ERROR wrong_shape"), ("nonfinite", "ERROR non_finite")]:
            with self.subTest(fault=fault):
                self.assertEqual(self.run_cpp(case, fault)[0], message)


if __name__ == "__main__":
    unittest.main()
