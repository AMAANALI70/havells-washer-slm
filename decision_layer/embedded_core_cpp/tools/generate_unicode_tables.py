#!/usr/bin/env python3
"""Generate the pinned, dependency-free Unicode tables used by the C++ tokenizer.

The tables reflect Python's Unicode Character Database version reported by
unicodedata.unidata_version. Cased and Case_Ignorable ranges are derived from
Python's own Unicode casing behavior, including its contextual final-sigma rule.
This is a developer-time generator only; the C++ translation unit has no Python
runtime dependency.
"""
from __future__ import annotations

import argparse
import unicodedata
from pathlib import Path


MAX_CP = 0x110000


def ranges(values: list[bool]) -> list[tuple[int, int]]:
    result: list[tuple[int, int]] = []
    start = None
    for cp, yes in enumerate(values + [False]):
        if yes and start is None:
            start = cp
        elif not yes and start is not None:
            result.append((start, cp - 1))
            start = None
    return result


def emit_array(out, ctype: str, name: str, values: list[str]) -> None:
    out.write(f"static const {ctype} {name}[] = {{\n")
    for i in range(0, len(values), 6):
        out.write("  " + ", ".join(values[i : i + 6]) + ",\n")
    out.write("};\n\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[1] / "unicode_tables.inc")
    args = parser.parse_args()

    lower_entries: list[str] = []
    lower_data: list[str] = []
    decomp_entries: list[str] = []
    decomp_data: list[str] = []
    ccc_entries: list[str] = []
    controls = []
    marks = []
    whitespace = []
    punctuation = []
    cased = []
    case_ignorable = []

    for cp in range(MAX_CP):
        char = chr(cp)
        lower = char.lower()
        if lower != char:
            seq = [ord(c) for c in lower]
            lower_entries.append(f"{{0x{cp:X}, {len(lower_data)}, {len(seq)}}}")
            lower_data.extend(f"0x{x:X}" for x in seq)

        raw_decomp = unicodedata.decomposition(char)
        if raw_decomp and not raw_decomp.startswith("<") and not (0xAC00 <= cp <= 0xD7A3):
            seq = [int(x, 16) for x in raw_decomp.split()]
            decomp_entries.append(f"{{0x{cp:X}, {len(decomp_data)}, {len(seq)}}}")
            decomp_data.extend(f"0x{x:X}" for x in seq)

        ccc = unicodedata.combining(char)
        if ccc:
            ccc_entries.append(f"{{0x{cp:X}, {ccc}}}")

        category = unicodedata.category(char)
        is_cased = char.islower() or char.isupper() or char.istitle()
        controls.append(category in ("Cc", "Cf"))
        marks.append(category == "Mn")
        whitespace.append(char.isspace())
        punctuation.append(category.startswith("P"))
        cased.append(is_cased)
        # Unicode DerivedCoreProperties Case_Ignorable includes Mn, Me, Cf,
        # Lm and Sk, plus punctuation exceptions. Ask CPython's exact contextual
        # lowercase implementation about the remainder instead of approximating
        # with an ASCII or punctuation subset.
        ignorable_by_category = category in ("Mn", "Me", "Cf", "Lm", "Sk")
        ignorable_by_context = (not is_cased and ("A" + char + "Σ ").lower().endswith("ς "))
        case_ignorable.append(ignorable_by_category or ignorable_by_context)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="ascii", newline="\n") as out:
        out.write(f"// Generated from Unicode {unicodedata.unidata_version}; do not edit by hand.\n")
        emit_array(out, "LowerEntry", "kLowerEntries", lower_entries)
        emit_array(out, "uint32_t", "kLowerData", lower_data)
        emit_array(out, "DecompEntry", "kDecompEntries", decomp_entries)
        emit_array(out, "uint32_t", "kDecompData", decomp_data)
        emit_array(out, "CccEntry", "kCccEntries", ccc_entries)
        for name, vals in (("kControlRanges", controls), ("kMnRanges", marks), ("kWhitespaceRanges", whitespace), ("kPunctuationRanges", punctuation)):
            entries = [f"{{0x{lo:X}, 0x{hi:X}}}" for lo, hi in ranges(vals)]
            emit_array(out, "CodepointRange", name, entries)
        for name, vals in (("kCasedRanges", cased), ("kCaseIgnorableRanges", case_ignorable)):
            entries = [f"{{0x{lo:X}, 0x{hi:X}}}" for lo, hi in ranges(vals)]
            emit_array(out, "CodepointRange", name, entries)
        out.write(f"static const char kUnicodeDataVersion[] = \"{unicodedata.unidata_version}\";\n")
    print(f"Wrote {args.output} from Unicode {unicodedata.unidata_version}")


if __name__ == "__main__":
    main()
