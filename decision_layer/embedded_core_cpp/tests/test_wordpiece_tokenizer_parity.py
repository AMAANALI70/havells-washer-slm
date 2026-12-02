from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from tokenizers import Tokenizer
from transformers import AutoTokenizer
import onnx
from onnx import TensorProto

ROOT = Path(__file__).resolve().parents[5]
CORE = Path(__file__).resolve().parents[1]
TOKENIZER_JSON = ROOT / "SLM/experiments/experiment_3d_4/tokenizer/tokenizer.json"
TOKENIZER_DIR = TOKENIZER_JSON.parent
GOLDEN = ROOT / "esp32_ai_studio/src/test/fixtures/tokenizer_parity_golden.json"
TENSOR_GOLDEN = ROOT / "esp32_ai_studio/src/test/fixtures/tensor_preparation_golden.json"
ONNX_BASELINE = Path(__file__).resolve().parents[2] / "washer_bert_mini_exp3d_6_fp32.onnx"


class TokenizerParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            raise unittest.SkipTest("A C++11 compiler (g++ or clang++) is required for native parity tests")
        cls.temp = tempfile.TemporaryDirectory(prefix="exp3d6-tokenizer-")
        build_dir = Path(cls.temp.name)
        cls.binary = build_dir / "tokenizer_parity_runner.exe"
        object_file = build_dir / "wordpiece_tokenizer.o"
        tensor_object_file = build_dir / "model_tensor_preparation.o"
        source = CORE / "tests/tokenizer_parity_runner.cpp"
        implementation = CORE / "wordpiece_tokenizer.cpp"
        tensor_implementation = CORE / "model_tensor_preparation.cpp"
        subprocess.run(
            [compiler, "-std=c++11", "-O2", "-Wall", "-Wextra", "-Werror", "-fno-exceptions", "-fno-rtti", "-c", str(implementation), "-o", str(object_file)],
            check=True,
            cwd=CORE,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [compiler, "-std=c++11", "-O2", "-Wall", "-Wextra", "-Werror", "-fno-exceptions", "-fno-rtti", "-c", str(tensor_implementation), "-o", str(tensor_object_file)],
            check=True,
            cwd=CORE,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [compiler, "-std=c++11", "-O2", "-Wall", "-Wextra", "-Werror", str(source), str(object_file), str(tensor_object_file), "-o", str(cls.binary)],
            check=True,
            cwd=CORE,
            capture_output=True,
            text=True,
        )

        tokenizer_data = json.loads(TOKENIZER_JSON.read_text(encoding="utf-8"))
        cls.tokenizer_json = tokenizer_data
        cls.vocab = tokenizer_data["model"]["vocab"]
        cls.golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
        cls.tensor_golden = json.loads(TENSOR_GOLDEN.read_text(encoding="utf-8"))
        cls.reference = Tokenizer.from_file(str(TOKENIZER_JSON))
        cls.reference.enable_truncation(max_length=96)
        cls.reference.enable_padding(length=96, pad_id=0, pad_token="[PAD]")
        cls.python_reference = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR), use_fast=True, local_files_only=True)

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "temp"):
            for attempt in range(10):
                try:
                    cls.temp.cleanup()
                    break
                except PermissionError:
                    if attempt == 9:
                        raise
                    time.sleep(0.1)

    def test_golden_is_from_exact_configured_tokenizer(self) -> None:
        self.assertEqual(self.golden["tokenizer_sha256"], "c3bbeac7c7669ec478d44bac871031a47b39935533558d252d5b7699e7d4d457")
        self.assertEqual(self.golden["max_sequence_length"], 96)
        self.assertEqual(self.golden["max_input_chars_per_word"], 100)
        self.assertEqual(self.golden["vocab_size"], 30522)
        self.assertEqual(self.golden["special_token_ids"], {"[PAD]": 0, "[UNK]": 100, "[CLS]": 101, "[SEP]": 102, "[MASK]": 103})
        self.assertEqual(self.golden["added_tokens"], self.tokenizer_json["added_tokens"])

    def test_frozen_onnx_input_signature_matches_tensor_fixture(self) -> None:
        model = onnx.load(str(ONNX_BASELINE), load_external_data=False)
        inputs = {value.name: value for value in model.graph.input}
        expected = self.tensor_golden["contract"]["inputs"]
        self.assertEqual(set(inputs), {item["name"] for item in expected})
        for contract in expected:
            value = inputs[contract["name"]]
            tensor_type = value.type.tensor_type
            self.assertEqual(tensor_type.elem_type, TensorProto.INT64)
            dims = tensor_type.shape.dim
            self.assertEqual(len(dims), 2)
            self.assertEqual(dims[1].dim_value, 96)
            self.assertIn(dims[0].dim_param or dims[0].dim_value, ("batch", 0, 1))

    def test_python_reference_matches_shared_golden(self) -> None:
        for case in self.golden["cases"]:
            with self.subTest(case=case["id"]):
                encoded = self.reference.encode(case["text"])
                self.assertEqual(encoded.ids, case["input_ids"])
                self.assertEqual(encoded.attention_mask, case["attention_mask"])
                self.assertEqual(sum(encoded.attention_mask), case["active_length"])
                self.assertEqual(encoded.ids[: case["active_length"]], case["active_token_ids"])
                python_encoded = self.python_reference(
                    [case["text"]], padding="max_length", truncation=True, max_length=96, return_tensors="np"
                )
                self.assertEqual(tuple(python_encoded["input_ids"].shape), (1, 96))
                self.assertEqual(tuple(python_encoded["attention_mask"].shape), (1, 96))
                self.assertEqual(str(python_encoded["input_ids"].dtype), "int64")
                self.assertEqual(str(python_encoded["attention_mask"].dtype), "int64")
                self.assertTrue(python_encoded["input_ids"].flags.c_contiguous)
                self.assertTrue(python_encoded["attention_mask"].flags.c_contiguous)
                self.assertEqual(python_encoded["input_ids"][0].tolist(), case["input_ids"])
                self.assertEqual(python_encoded["attention_mask"][0].tolist(), case["attention_mask"])

    def test_cpp_embedded_vocabulary_matches_all_30522_source_entries(self) -> None:
        requests = ["!" + token.encode("utf-8").hex() for token in self.vocab]
        run = subprocess.run(
            [str(self.binary)],
            input="\n".join(requests) + "\n",
            check=True,
            capture_output=True,
            text=True,
            encoding="ascii",
        )
        lines = run.stdout.splitlines()
        self.assertEqual(len(lines), len(self.vocab))
        for (token, expected_id), actual in zip(self.vocab.items(), lines):
            with self.subTest(token=token):
                self.assertEqual(int(actual), expected_id)

    def test_cpp_matches_all_ids_masks_and_lengths(self) -> None:
        inputs = "".join(case["text"].encode("utf-8").hex() + "\n" for case in self.golden["cases"])
        run = subprocess.run(
            [str(self.binary)],
            input=inputs,
            check=True,
            capture_output=True,
            text=True,
            encoding="ascii",
        )
        lines = run.stdout.splitlines()
        self.assertEqual(len(lines), len(self.golden["cases"]))
        for case, line in zip(self.golden["cases"], lines):
            with self.subTest(case=case["id"]):
                active, input_ids, mask, _ = line.split("|", 3)
                self.assertEqual([int(x) for x in active.split(",")], case["active_token_ids"])
                self.assertEqual([int(x) for x in input_ids.split(",")], case["input_ids"])
                self.assertEqual([int(x) for x in mask.split(",")], case["attention_mask"])
                self.assertEqual(sum(int(x) for x in mask.split(",")), case["active_length"])

    def test_cpp_streams_maximum_many_short_words_with_python_parity(self) -> None:
        text = "a " * 2048
        self.assertEqual(len(text.encode("utf-8")), 4096)
        encoded = self.reference.encode(text)
        active_length = sum(encoded.attention_mask)
        expected_active = encoded.ids[:active_length]

        normalized = self.reference.normalizer.normalize_str(text)
        all_basic_tokens = [
            token for token, _ in self.reference.pre_tokenizer.pre_tokenize_str(normalized)
        ]
        expected_basic_tokens = all_basic_tokens[:95]
        self.assertEqual(expected_basic_tokens, ["a"] * 95)

        run = subprocess.run(
            [str(self.binary)],
            input=text.encode("utf-8").hex() + "\n",
            check=True,
            capture_output=True,
            text=True,
            encoding="ascii",
        )
        active, input_ids, mask, basic_tokens_hex = run.stdout.strip().split("|", 3)
        actual_active = [int(x) for x in active.split(",")]
        actual_ids = [int(x) for x in input_ids.split(",")]
        actual_mask = [int(x) for x in mask.split(",")]
        actual_basic_tokens = [
            bytes.fromhex(token_hex).decode("utf-8")
            for token_hex in basic_tokens_hex.split(",")
            if token_hex
        ]

        self.assertEqual(actual_active, expected_active)
        self.assertEqual(actual_ids, encoded.ids)
        self.assertEqual(actual_mask, encoded.attention_mask)
        self.assertEqual(len(actual_active), active_length)
        self.assertEqual(actual_basic_tokens, expected_basic_tokens)

    def test_unicode_normalization_edge_cases_match_python(self) -> None:
        text_cases = [
            ("accented", "café déjà vu"),
            ("multiple_combining_marks", "a\u0315\u0300 e\u0301\u0327"),
            ("canonical_reordering_input", "a\u0315\u0300"),
            ("canonical_reordering_retained_marks", "a" + chr(0x1D16D) + chr(0x1D165)),
            ("hangul_precomposed", "각 한글"),
            ("hangul_jamo", "\u1100\u1161\u11a8"),
            ("cjk", "洗濯機"),
            ("greek_non_final_sigma", "ΟΣΑ"),
        ]
        for case_name, text in text_cases:
            with self.subTest(case=case_name):
                encoded = self.reference.encode(text)
                run = subprocess.run(
                    [str(self.binary)],
                    input=text.encode("utf-8").hex() + "\n",
                    check=True,
                    capture_output=True,
                    text=True,
                    encoding="ascii",
                )
                active, input_ids, mask, basic_tokens_hex = run.stdout.strip().split("|", 3)
                normalized = self.reference.normalizer.normalize_str(text)
                expected_basic_tokens = [
                    token for token, _ in self.reference.pre_tokenizer.pre_tokenize_str(normalized)
                ]
                actual_basic_tokens = [
                    bytes.fromhex(token_hex).decode("utf-8")
                    for token_hex in basic_tokens_hex.split(",")
                    if token_hex
                ]
                self.assertEqual([int(x) for x in active.split(",")],
                                 encoded.ids[:sum(encoded.attention_mask)])
                self.assertEqual([int(x) for x in input_ids.split(",")], encoded.ids)
                self.assertEqual([int(x) for x in mask.split(",")], encoded.attention_mask)
                self.assertEqual(actual_basic_tokens, expected_basic_tokens)

        # Preserve the C++ tokenizer's established contextual final-sigma
        # behavior. The pinned Hugging Face tokenizer normalizer maps Σ to σ
        # unconditionally, so this case is intentionally not a Python parity
        # assertion and does not change the Python fixture.
        sigma_text = "ΟΣ"
        run = subprocess.run(
            [str(self.binary)],
            input=sigma_text.encode("utf-8").hex() + "\n",
            check=True,
            capture_output=True,
            text=True,
            encoding="ascii",
        )
        active, input_ids, mask, _ = run.stdout.strip().split("|", 3)
        expected_active = [101, self.vocab["ο"], self.vocab["##ς"], 102]
        expected_ids = expected_active + [0] * (96 - len(expected_active))
        expected_mask = [1] * len(expected_active) + [0] * (96 - len(expected_active))
        self.assertEqual([int(x) for x in active.split(",")], expected_active)
        self.assertEqual([int(x) for x in input_ids.split(",")], expected_ids)
        self.assertEqual([int(x) for x in mask.split(",")], expected_mask)

        malformed_bytes = b"caf\xc3(\xe2\x82"
        replacement_text = malformed_bytes.decode("utf-8", errors="replace")
        encoded = self.reference.encode(replacement_text)
        run = subprocess.run(
            [str(self.binary)],
            input=malformed_bytes.hex() + "\n",
            check=True,
            capture_output=True,
            text=True,
            encoding="ascii",
        )
        active, input_ids, mask, _ = run.stdout.strip().split("|", 3)
        self.assertEqual([int(x) for x in active.split(",")],
                         encoded.ids[:sum(encoded.attention_mask)])
        self.assertEqual([int(x) for x in input_ids.split(",")], encoded.ids)
        self.assertEqual([int(x) for x in mask.split(",")], encoded.attention_mask)

    def test_utf8_decode_cleaning_fusion_edge_cases_match_python(self) -> None:
        def expected_basic_prefix(text: str) -> list[str]:
            normalized = self.reference.normalizer.normalize_str(text)
            tokens = [
                token for token, _ in self.reference.pre_tokenizer.pre_tokenize_str(normalized)
            ]
            consumed: list[str] = []
            active_piece_count = 1  # [CLS]
            for token in tokens:
                consumed.append(token)
                encoded_word = self.reference.encode(token, add_special_tokens=False)
                word_piece_count = sum(encoded_word.attention_mask)
                remaining = 95 - active_piece_count
                if word_piece_count > remaining:
                    break
                active_piece_count += word_piece_count
            return consumed

        def assert_parity(raw: bytes, oracle_text: str, case_name: str,
                          expected_basic: list[str] | None = None) -> None:
            with self.subTest(case=case_name):
                encoded = self.reference.encode(oracle_text)
                run = subprocess.run(
                    [str(self.binary)],
                    input=raw.hex() + "\n",
                    check=True,
                    capture_output=True,
                    text=True,
                    encoding="ascii",
                )
                active, input_ids, mask, basic_tokens_hex = run.stdout.strip().split("|", 3)
                actual_active = [int(x) for x in active.split(",")]
                actual_ids = [int(x) for x in input_ids.split(",")]
                actual_mask = [int(x) for x in mask.split(",")]
                actual_basic = [
                    bytes.fromhex(token_hex).decode("utf-8")
                    for token_hex in basic_tokens_hex.split(",")
                    if token_hex
                ]
                active_length = sum(encoded.attention_mask)
                self.assertEqual(actual_active, encoded.ids[:active_length])
                self.assertEqual(actual_ids, encoded.ids)
                self.assertEqual(actual_mask, encoded.attention_mask)
                self.assertEqual(actual_basic,
                                 expected_basic if expected_basic is not None
                                 else expected_basic_prefix(oracle_text))

        valid_widths = "Aé洗𠀀Z"
        assert_parity(valid_widths.encode("utf-8"), valid_widths, "valid_utf8_widths_1_to_4")

        malformed_inputs = [
            (b"\xC3(A", "invalid_lead_then_ascii"),
            (b"A\x80B", "stray_continuation"),
            (b"\xC0\xAF", "overlong_two_byte"),
            (b"\xE0\x80\x80", "overlong_three_byte"),
            (b"\xED\xA0\x80", "surrogate_sequence"),
            (b"\xF4\x90\x80\x80", "above_unicode_maximum"),
            (b"\xC2", "truncated_two_byte"),
            (b"\xE2\x82", "truncated_three_byte"),
            (b"\xF0\x9F\x92", "truncated_four_byte"),
        ]
        for raw, case_name in malformed_inputs:
            assert_parity(raw, raw.decode("utf-8", errors="replace"), case_name)

        controls_and_spaces = "\x00A\x01B\tC\nD\rE\u2003F"
        assert_parity(controls_and_spaces.encode("utf-8"), controls_and_spaces,
                      "nul_controls_and_whitespace")
        assert_parity(b"", "", "empty")
        all_removed = (b"\x00\x01" * 2048)
        assert_parity(all_removed, all_removed.decode("utf-8"), "all_removed_4096_bytes")

        added_text = "café[MASK]洗"
        assert_parity(added_text.encode("utf-8"), added_text, "added_token_boundaries",
                      ["cafe", "[MASK]", "洗"])

        every_special = "[PAD][UNK][CLS][SEP][MASK]"
        assert_parity(every_special.encode("utf-8"), every_special,
                      "every_added_token", ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"])
        adjacent_repeated = "before[MASK][MASK]between[SEP][SEP]after"
        assert_parity(adjacent_repeated.encode("utf-8"), adjacent_repeated,
                      "adjacent_repeated_added_tokens",
                      ["before", "[MASK]", "[MASK]", "between", "[SEP]", "[SEP]", "after"])
        unicode_adjacent = "洗[MASK]𠀀[SEP]洗"
        assert_parity(unicode_adjacent.encode("utf-8"), unicode_adjacent,
                      "supplementary_unicode_adjacent_to_added_tokens",
                      ["洗", "[MASK]", "𠀀", "[SEP]", "洗"])
        malformed_around_special = b"\xC3([MASK]\xE2\x82"
        assert_parity(malformed_around_special,
                      malformed_around_special.decode("utf-8", errors="replace"),
                      "malformed_utf8_around_added_token", ["(", "[MASK]"])
        embedded_nul = b"valid\x00text[MASK]after"
        assert_parity(embedded_nul, embedded_nul.decode("utf-8"),
                      "embedded_nul_followed_by_valid_text",
                      ["validtext", "[MASK]", "after"])

        maximum_cjk = "洗" * 1365 + "a"
        self.assertEqual(len(maximum_cjk.encode("utf-8")), 4096)
        assert_parity(maximum_cjk.encode("utf-8"), maximum_cjk, "maximum_cjk_4096_bytes")

        maximum_single_token = "x" * 4096
        assert_parity(maximum_single_token.encode("utf-8"), maximum_single_token,
                      "maximum_single_ordinary_token")

        truncation_added_tokens = "[MASK]" * 96 + "tail"
        assert_parity(truncation_added_tokens.encode("utf-8"), truncation_added_tokens,
                      "added_token_truncation_boundary", ["[MASK]"] * 95)

        too_long = b"a" * 4097
        run = subprocess.run(
            [str(self.binary)],
            input="@" + too_long.hex() + "\n",
            check=True,
            capture_output=True,
            text=True,
            encoding="ascii",
        )
        self.assertEqual(run.stdout.strip(), "ERROR|tokenizer_failed")

    def test_cpp_prepared_tensor_views_match_shared_contract_without_copying(self) -> None:
        cases_by_id = {case["id"]: case for case in self.golden["cases"]}
        tensor_cases = self.tensor_golden["cases"]
        self.assertEqual([case["id"] for case in tensor_cases], list(cases_by_id))
        inputs = "".join("@" + cases_by_id[case["source_case"]]["text"].encode("utf-8").hex() + "\n" for case in tensor_cases)
        run = subprocess.run(
            [str(self.binary)], input=inputs, check=True, capture_output=True, text=True, encoding="ascii"
        )
        lines = run.stdout.splitlines()
        self.assertEqual(len(lines), len(tensor_cases))
        for tensor_case, line in zip(tensor_cases, lines):
            source = cases_by_id[tensor_case["source_case"]]
            descriptors = line.split(";")
            self.assertEqual(len(descriptors), 2)
            for descriptor, name, values in zip(descriptors, ("input_ids", "attention_mask"), (source["input_ids"], source["attention_mask"])):
                with self.subTest(case=tensor_case["id"], tensor=name):
                    actual_name, dtype, rank, dims, strides, contiguous, aliased, actual_values = descriptor.split("|")
                    contract = next(item for item in self.tensor_golden["contract"]["inputs"] if item["name"] == name)
                    self.assertEqual(actual_name, name)
                    self.assertEqual(dtype, contract["dtype"].lower())
                    self.assertEqual(int(rank), len(contract["shape"]))
                    self.assertEqual([int(x) for x in dims.split(",")], contract["shape"])
                    self.assertEqual([int(x) for x in strides.split(",")], contract["strides"])
                    self.assertEqual(contiguous, "1")
                    self.assertEqual(aliased, "1")
                    self.assertEqual([int(x) for x in actual_values.split(",")], values)

    def test_python_wordpiece_character_limit(self) -> None:
        text = "q" * 101
        expected = self.reference.encode(text)
        self.assertEqual(expected.ids[:3], [101, 100, 102])
        run = subprocess.run(
            [str(self.binary)],
            input=text.encode("utf-8").hex() + "\n",
            check=True,
            capture_output=True,
            text=True,
            encoding="ascii",
        )
        active, _, _, _ = run.stdout.strip().split("|", 3)
        self.assertEqual([int(x) for x in active.split(",")], expected.ids[: expected.attention_mask.index(0)])

    def test_cpp_input_byte_capacity_is_explicit_and_not_truncated(self) -> None:
        maximum = " " * 4096
        result = subprocess.run(
            [str(self.binary)], input="@" + maximum.encode("utf-8").hex() + "\n",
            check=True, capture_output=True, text=True, encoding="utf-8",
        )
        self.assertTrue(result.stdout.startswith("input_ids|int64|2|1,96|"))
        too_long = " " * 4097
        result = subprocess.run(
            [str(self.binary)], input="@" + too_long.encode("utf-8").hex() + "\n",
            check=True, capture_output=True, text=True, encoding="utf-8",
        )
        self.assertEqual(result.stdout.strip(), "ERROR|tokenizer_failed")


if __name__ == "__main__":
    unittest.main()
