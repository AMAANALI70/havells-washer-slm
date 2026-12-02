#!/usr/bin/env python3
"""Create shared tokenizer goldens from the pinned Hugging Face tokenizer.json."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[5]
TOKENIZER_JSON = ROOT / "SLM/experiments/experiment_3d_4/tokenizer/tokenizer.json"
OUTPUT = ROOT / "esp32_ai_studio/src/test/fixtures/tokenizer_parity_golden.json"
TENSOR_OUTPUT = ROOT / "esp32_ai_studio/src/test/fixtures/tensor_preparation_golden.json"
MAX_LENGTH = 96

CASES = [
    ("ordinary_english", "Can you run a normal cotton wash at 40°C with a spin speed of 1000 RPM?"),
    ("accented_text", "Laver les vêtements café et élève."),
    ("cjk_ideographs", "你好洗衣机"),
    ("punctuation", "Stop—wait! Set temperature: 30°C; don't spin."),
    ("control_characters", "ab\x00cd\tEF\nG\x7fH\u200bI"),
    ("unknown_wordpieces", "qzxqzxqzxqzx pldjfvvq"),
    ("unsegmentable_unicode", "🫠"),
    ("compound_instruction", "Wash cotton at 40°C but don't use pre-wash; add an extra rinse."),
    ("empty_input", ""),
    ("truncation_padding_93", " ".join(["wash"] * 93)),
    ("truncation_exact_94", " ".join(["wash"] * 94)),
    ("truncation_over_95", " ".join(["wash"] * 95)),
    ("truncation_long_110", " ".join(["wash"] * 110)),
    ("word_limit_99", "q" * 99),
    ("word_limit_100", "q" * 100),
    ("word_limit_101", "q" * 101),
    ("literal_pad", "[PAD]"),
    ("literal_unk", "[UNK]"),
    ("literal_cls", "[CLS]"),
    ("literal_sep", "[SEP]"),
    ("literal_mask", "[MASK]"),
    ("added_token_case_sensitive", "[cls]"),
    ("embedded_special", "prefix[CLS]suffix"),
    ("repeated_specials", "[CLS][SEP][CLS][MASK][PAD][UNK]"),
    ("punctuation_specials", "([MASK]),[UNK]!"),
    ("unicode_adjacent_special", "café[SEP]你好"),
]


def main() -> None:
    raw = TOKENIZER_JSON.read_bytes()
    tokenizer_json = json.loads(raw)
    if tokenizer_json["model"]["type"] != "WordPiece" or tokenizer_json["pre_tokenizer"]["type"] != "BertPreTokenizer":
        raise ValueError("Unexpected tokenizer model or pre-tokenizer; review the C++ contract before regenerating goldens")
    tokenizer = Tokenizer.from_file(str(TOKENIZER_JSON))
    tokenizer.enable_truncation(max_length=MAX_LENGTH)
    tokenizer.enable_padding(length=MAX_LENGTH, pad_id=0, pad_token="[PAD]")
    cases = []
    for name, text in CASES:
        encoded = tokenizer.encode(text)
        mask = encoded.attention_mask
        cases.append({
            "id": name,
            "text": text,
            "input_ids": encoded.ids,
            "attention_mask": mask,
            "active_length": sum(mask),
            "active_token_ids": encoded.ids[:sum(mask)],
        })
    result = {
        "tokenizer_sha256": hashlib.sha256(raw).hexdigest(),
        "normalizer": tokenizer_json["normalizer"],
        "added_tokens": tokenizer_json["added_tokens"],
        "max_input_chars_per_word": tokenizer_json["model"]["max_input_chars_per_word"],
        "vocab_size": len(tokenizer_json["model"]["vocab"]),
        "special_token_ids": {token: tokenizer_json["model"]["vocab"][token] for token in ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]")},
        "max_sequence_length": MAX_LENGTH,
        "cases": cases,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tensor_contract = {
        "tokenizer_sha256": result["tokenizer_sha256"],
        "case_fixture": "tokenizer_parity_golden.json",
        "contract": {
            "inputs": [
                {"name": "input_ids", "dtype": "INT64", "shape": [1, 96], "layout": "row_major", "strides": [96, 1]},
                {"name": "attention_mask", "dtype": "INT64", "shape": [1, 96], "layout": "row_major", "strides": [96, 1]},
            ],
            "contiguous": True,
        },
        "cases": [{"id": case["id"], "source_case": case["id"]} for case in cases],
    }
    TENSOR_OUTPUT.write_text(json.dumps(tensor_contract, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT} ({len(cases)} cases) from {TOKENIZER_JSON}")
    print(f"Wrote {TENSOR_OUTPUT} (contract and {len(cases)} case references)")


if __name__ == "__main__":
    main()
