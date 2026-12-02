#!/usr/bin/env python3
"""Emit a sorted read-only C++ lookup table from the pinned tokenizer.json."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "SLM/experiments/experiment_3d_4/tokenizer/tokenizer.json"
OUTPUT = Path(__file__).resolve().parents[1] / "bert_mini_vocab.inc"


def main() -> None:
    source_bytes = SOURCE.read_bytes()
    tokenizer_json = json.loads(source_bytes)
    model = tokenizer_json["model"]
    vocab: dict[str, int] = model["vocab"]
    entries = sorted(((token.encode("utf-8"), token_id) for token, token_id in vocab.items()), key=lambda item: item[0])
    blob = bytearray()
    rows: list[str] = []
    for token_bytes, token_id in entries:
        offset = len(blob)
        blob.extend(token_bytes)
        rows.append(f"{{{offset}, {len(token_bytes)}, {token_id}}}")

    with OUTPUT.open("w", encoding="ascii", newline="\n") as out:
        out.write("// Generated from tokenizer.json; sorted by UTF-8 bytes for binary search.\n")
        out.write(f"static const char kBertTokenizerSha256[] = \"{hashlib.sha256(source_bytes).hexdigest()}\";\n")
        out.write(f"static const uint32_t kBertVocabSize = {len(entries)};\n")
        out.write("static const unsigned char kBertVocabBytes[] = {\n")
        for i in range(0, len(blob), 16):
            out.write("  " + ", ".join(f"0x{value:02X}" for value in blob[i : i + 16]) + ",\n")
        out.write("};\nstatic const VocabularyEntry kBertVocabEntries[] = {\n")
        for i in range(0, len(rows), 4):
            out.write("  " + ", ".join(rows[i : i + 4]) + ",\n")
        out.write("};\nstatic const AddedTokenEntry kBertAddedTokens[] = {\n")
        for added in tokenizer_json["added_tokens"]:
            content = json.dumps(added["content"], ensure_ascii=True)
            out.write(
                "  {" + content + f", {added['id']}, "
                + f"{str(added['single_word']).lower()}, {str(added['lstrip']).lower()}, "
                + f"{str(added['rstrip']).lower()}, {str(added['normalized']).lower()}, "
                + f"{str(added['special']).lower()}" + "},\n"
            )
        out.write("};\nstatic const uint32_t kBertAddedTokenCount = sizeof(kBertAddedTokens) / sizeof(kBertAddedTokens[0]);\n")
    print(f"Wrote {OUTPUT}: {len(entries)} entries, {len(blob)} UTF-8 bytes, SHA-256 {hashlib.sha256(source_bytes).hexdigest()}")


if __name__ == "__main__":
    main()
