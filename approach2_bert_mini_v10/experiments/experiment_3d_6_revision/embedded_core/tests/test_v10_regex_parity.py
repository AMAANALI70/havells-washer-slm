"""Pike-VM regex engine (v10_regex.cpp) vs Python `re` on every pattern the schema-10 gate and rules use.

Runs without the proprietary v10 dataset: the patterns come from the public v10_gate.py / v10_rules.py modules
(programme-name patterns are built by the gate's own helpers for a sample of catalogue-style IDs), the texts from the
committed golden fixture plus edge cases.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = HERE.parent
sys.path.insert(0, str(CORE.parents[1] / "experiment_v10_1_bert_mini"))
import v10_gate as vg  # noqa: E402
import v10_rules as vr  # noqa: E402

FIXTURE = HERE / "fixtures" / "v10_gate_golden.json"
INLINE = [(r"\b\d+\b", 0), (r"\b(?:one|1)\s+hour\b|\ban\s+hour\b", 0), (r"\b(?:two|2)\s+hours\b", 0),
          (r"\b(?:once|twice|thrice|single|double|triple|extra|one more)\b", re.I),
          (r"\bno[\s-]?spin|spin(?:ning)?\s+(?:off|disabled)|without\s+spin|omit\s+spin|skip\s+(?:the\s+)?spin", re.I),
          # engine features the gate patterns do not exercise directly
          (r"(a|ab)(c|bcd)", 0), (r"x{2,3}?y", re.I), (r"[^\W\d]+", 0), (r"(?=\d)\w+?(?<=5)", 0), (r"\Bon\b", 0),
          (r"colou?r{1,}", re.I), (r"a{,2}b", 0), (r"\d{2}", 0), (r"[\]a-c-]+", 0), (r"\Ahead|tail$", re.M * 0)]
SAMPLE_PROGRAMMES = ["QUICK", "RINSE_SPIN", "ECO_40_60", "ULTRA_PLUS", "DRUM_CLEAN", "STRONG", "STRONG_WASH",
                     "TWENTY_C", "MY_CYCLE", "COTTON", "WOOL", "SYNTHETIC_SARI"]
EXTRA_TEXTS = ["", " ", "stop", "Stop! now", "don't stop", "do  not\tstop", "STOP\n", "x\n", "ſtop", "quiK",
               "QUİCK cycle", "ı", "cottoné cycle", "40°C", "40 ° c", "४० degrees",
               "4² rpm", "no-spin", "spin   disabled", "Rinse & Spin", "rinse and spin", "eco 40-60", "eco_40/60",
               "Ultra+ load", "ultra plus", "abcd", "abc", "xxxy", "XXy", "five5", "on bon con", "colour colourrr",
               "aab ab b", "12345", "]a-c", "head tail", "the programme called Wool", "wash cycle is quick"]


def patterns():
    fake = types.SimpleNamespace(PROGRAMS=SAMPLE_PROGRAMMES, OPTIONS=["DRUM_CLEAN", "STEAM"])
    gate = vg.V10SafetyGate(fake)
    out = [(getattr(vg, n).pattern, getattr(vg, n).flags) for n in dir(vg)
           if isinstance(getattr(vg, n), re.Pattern)]
    out += [(vr.SELF_CORRECTION.pattern, vr.SELF_CORRECTION.flags)]
    out += [(p, re.I) for ps in vr.STAGE_PATTERNS.values() for p in ps]
    out += [(p, re.I) for p, _ in vr.DELAY_PATTERNS]
    out += [(vg._alias(w).pattern, re.I) for w in vg.PROGRAMME_ALIASES]
    out += [(r"\b" + w + r"\b", 0) for w in vg.NUMBER_WORDS]
    out += [(gate.prog_re[p].pattern, re.I) for p in SAMPLE_PROGRAMMES]
    out += [(gate.prog_ctx_re[p].pattern, re.I) for p in SAMPLE_PROGRAMMES]
    # _only_negated(): r"\b" + value + r"\b" + unit for integers, r"\b" + VALUE_WORDS[...] + r"\b" for words
    out += [(r"\b" + str(v) + r"\b" + r"\s*(?:°\s*c|°|degrees?|deg|c\b)", re.I) for v in (20, 60)]
    out += [(r"\b" + str(v) + r"\b" + r"\s*(?:rpm|revs)?", re.I) for v in (0, 1400)]
    out += [(r"\b" + w + r"\b", re.I) for w in getattr(vg, "VALUE_WORDS", {}).values()]
    return out + INLINE


def texts():
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    ts = {c["text"] for c in data["gate_cases"]} | {c["text"] for c in data["rules_cases"]}
    return sorted(ts | set(EXTRA_TEXTS))


def flags_code(flags):
    return (1 if flags & re.I else 0) | (2 if flags & re.A else 0)


def spans(rx, m):
    return ",".join(f"{a}:{b}" for a, b in (m.span(g) for g in range(rx.groups + 1)))


class RegexParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("g++")
        if not compiler:
            raise unittest.SkipTest("g++ is required for the C++ regex parity runner")
        cls.tmp = tempfile.TemporaryDirectory(prefix="v10-regex-")
        cls.exe = Path(cls.tmp.name) / ("regex.exe" if os.name == "nt" else "regex")
        sources = [CORE / "v10_tables.cpp", CORE / "v10_regex.cpp", HERE / "v10_regex_runner.cpp"]
        subprocess.run([compiler, "-std=c++11", "-O2", "-Wall", "-Wextra", "-Werror", "-pedantic",
                        *map(str, sources), "-o", str(cls.exe)], check=True, capture_output=True, text=True)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "tmp"):
            cls.tmp.cleanup()

    def test_engine_matches_python_re(self):
        lines, expected = [], []
        for pat, flags in patterns():
            rx = re.compile(pat, flags)
            for t in texts():
                starts = sorted({0, len(t) // 2})
                for mode in ("f", "s", "m"):
                    for start in (starts if mode != "f" else [0]):
                        if mode == "f":
                            res, pos = [], 0
                            while pos <= len(t):
                                m = rx.search(t, pos)
                                if not m:
                                    break
                                res.append(spans(rx, m))
                                pos = m.end() if m.end() > m.start() else m.end() + 1
                            exp = ";".join(res)
                        else:
                            m = (rx.search if mode == "s" else rx.match)(t, start)
                            exp = spans(rx, m) if m else ""
                        lines.append("|".join([pat.encode("utf-8").hex(), str(flags_code(flags)),
                                               t.encode("utf-8").hex(), str(start), mode]))
                        expected.append((pat, t, start, mode, exp))
        run = subprocess.run([str(self.exe)], input="\n".join(lines) + "\n", check=True, capture_output=True,
                             text=True, encoding="utf-8")
        got = run.stdout.split("\n")[:-1]
        self.assertEqual(len(got), len(expected))
        bad = [(e, g) for e, g in zip(expected, got) if e[4] != g]
        self.assertEqual(bad[:10], [], f"{len(bad)} of {len(expected)} regex results differ")


if __name__ == "__main__":
    unittest.main()
