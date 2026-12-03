"""Cross-check the Python schema-10 gate / rules / normalise golden fixture with the C++ port.

Fixture: tests/fixtures/v10_gate_golden.json (tools/generate_v10_gate_golden.py). Needs only g++; the proprietary
v10 dataset is not required to run this test. Every field of every decision must match exactly: status, action,
actuator permissions, the dispatched command, suppressed fields, unresolved markers and the reason strings.
"""
import json
import os
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = HERE.parent
FIXTURE = HERE / "fixtures" / "v10_gate_golden.json"
DEFAULTS_FIXTURE = HERE / "fixtures" / "v10_defaults_golden.json"   # tools/generate_v10_defaults.py
SOURCES = ["v10_tables.cpp", "v10_regex.cpp", "v10_command.cpp", "v10_safety_gate.cpp", "v10_defaults.cpp"]
DATA = json.loads(FIXTURE.read_text(encoding="utf-8"))
DEFAULTS_DATA = json.loads(DEFAULTS_FIXTURE.read_text(encoding="utf-8"))
DEFAULTS = DATA["defaults"]
FIELDS = list(DEFAULTS)
PROFILE_KEYS = ("temperatures", "spin_speeds", "max_minutes", "programmes", "options", "allow_device_default_start",
                "accept_restriction_caps", "max_reject_prob_for_motor", "min_intent_confidence")
MINUTE_FIELDS = ("wash_duration", "soak_duration", "dry_duration", "spin_duration", "delay_duration")


def expand(c):
    """Fixture command -> full command (or {"reject": true})."""
    if isinstance(c, dict) and "_v10" in c:
        return {**json.loads(json.dumps(DEFAULTS)), **c["_v10"]}
    return c


def hx(s):
    return s.encode("utf-8").hex()


def enc(v):
    if v is None:
        return "~"
    if isinstance(v, bool):
        return "b:" + ("1" if v else "0")
    if isinstance(v, int):
        return f"n:{v}"
    if isinstance(v, str):
        return "s:" + hx(v)
    if isinstance(v, list):
        return "l:" + ",".join(hx(x) if isinstance(x, str) else "x" for x in v)
    if isinstance(v, dict):
        return "d:" + ";".join(hx(k) + "=" + enc(x) for k, x in v.items())
    raise TypeError(v)


def enc_command(c):
    c = expand(c)
    if c == {"reject": True}:
        return ["R"]
    assert list(c) == FIELDS, "fixture commands carry all 40 fields"
    return [enc(c[f]) for f in FIELDS]


def fbits(x):
    """A float as the 16 hex digits of its IEEE-754 bits (exact; no decimal parsing in C++)."""
    return struct.pack(">d", float(x)).hex()


def enc_confidence(c):
    if not c:      # Python `if confidence`: None and {} skip stage 2b
        return "~"
    assert set(c) <= {"p_intent", "p_reject"}, c
    return "/".join("~" if c.get(k) is None else fbits(c[k]) for k in ("p_intent", "p_reject"))


def enc_profile(p):
    if not p:
        return "-"
    assert set(p) <= set(PROFILE_KEYS), p
    parts = []
    if "temperatures" in p:
        parts.append("T=" + "/".join(enc(v) for v in p["temperatures"]))
    if "spin_speeds" in p:
        parts.append("S=" + "/".join(enc(v) for v in p["spin_speeds"]))
    if "max_minutes" in p:
        assert all(k in MINUTE_FIELDS for k in p["max_minutes"])
        assert list(p["max_minutes"]) == [k for k in MINUTE_FIELDS if k in p["max_minutes"]], "C++ checks in this order"
        parts.append("M=" + "/".join(str(p["max_minutes"].get(k, "-")) for k in MINUTE_FIELDS))
    for key, tag in (("programmes", "P"), ("options", "O")):
        if p.get(key) is not None:
            parts.append(tag + "=" + "/".join(hx(x) for x in p[key]))
    if "allow_device_default_start" in p:
        parts.append("D=" + ("1" if p["allow_device_default_start"] else "0"))
    if "accept_restriction_caps" in p:
        parts.append("C=" + ("1" if p["accept_restriction_caps"] else "0"))
    for key, tag in (("max_reject_prob_for_motor", "R"), ("min_intent_confidence", "I")):
        if p.get(key) is not None:
            parts.append(tag + "=" + fbits(p[key]))
    return ";".join(parts) or "-"


def enc_allowed(allowed):
    parts = []
    for k, vals in allowed.items():
        if k == "program_concept":
            parts.append(k + "=" + "/".join(hx(v) for v in vals))
        else:
            parts.append(k + "=" + "/".join(str(v) for v in vals))
    return ";".join(parts)


class V10GateParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("g++")
        if not compiler:
            raise unittest.SkipTest("g++ is required for the C++ v10 gate parity runner")
        cls.tmp = tempfile.TemporaryDirectory(prefix="v10-gate-")
        cls.exe = Path(cls.tmp.name) / ("v10gate.exe" if os.name == "nt" else "v10gate")
        sources = [CORE / s for s in SOURCES] + [HERE / "v10_gate_runner.cpp"]
        subprocess.run([compiler, "-std=c++11", "-O2", "-Wall", "-Wextra", "-Werror", "-pedantic", "-fno-exceptions",
                        "-fno-rtti", *map(str, sources), "-o", str(cls.exe)], check=True, capture_output=True, text=True)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "tmp"):
            cls.tmp.cleanup()

    def run_lines(self, lines):
        run = subprocess.run([str(self.exe)], input="\n".join(lines) + "\n", check=True, capture_output=True,
                             text=True, encoding="utf-8")
        out = [json.loads(line) for line in run.stdout.splitlines()]
        self.assertEqual(len(out), len(lines))
        return out

    def test_gate_decisions_match_python(self):
        cases = DATA["gate_cases"]
        lines = ["|".join(["G", hx(c["text"]), "~" if c["device_state"] is None else hx(c["device_state"]),
                           enc_profile(c["profile"]), enc_confidence(c.get("confidence")),
                           *enc_command(c["command"])]) for c in cases]
        for case, actual in zip(cases, self.run_lines(lines)):
            expected = {**case["expected"], "dispatched_command": expand(case["expected"]["dispatched_command"])}
            with self.subTest(case=case["id"]):
                self.assertEqual(actual, expected)

    def test_device_defaults_match_python(self):
        cases = DEFAULTS_DATA["cases"]
        lines = ["|".join(["D", hx(c["text"]), "~" if c["device_state"] is None else hx(c["device_state"]),
                           enc_profile(c["profile"]), enc_confidence(c.get("confidence")),
                           *enc_command(c["command"])]) for c in cases]
        for case, actual in zip(cases, self.run_lines(lines)):
            exp = case["expected"]
            expected = {**exp, "dispatched_command": expand(exp["dispatched_command"]),
                        "device_command": None if exp["device_command"] is None else expand(exp["device_command"])}
            with self.subTest(case=case["id"]):
                self.assertEqual(actual, expected)
        self.assertGreaterEqual(sum(bool(c["expected"]["defaulted_fields"]) for c in cases), 250)

    def test_rules_match_python(self):
        cases = DATA["rules_cases"]
        lines = ["|".join(["R", hx(c["text"]), ",".join(c["enable"]), enc_allowed(c["allowed"]),
                           *enc_command(c["command"])]) for c in cases]
        for case, actual in zip(cases, self.run_lines(lines)):
            expected = {"command": expand(case["expected"]["command"]), "trace": case["expected"]["trace"]}
            with self.subTest(case=case["id"]):
                self.assertEqual(actual, expected)

    def test_normalise_matches_python(self):
        cases = DATA["normalise_cases"]
        lines = ["|".join(["N", *enc_command(c["command"])]) for c in cases]
        for case, actual in zip(cases, self.run_lines(lines)):
            with self.subTest(case=case["id"]):
                self.assertEqual(actual, {"command": expand(case["expected"])})

    def test_fixture_covers_unit_and_audit_suites(self):
        ids = [c["id"] for c in DATA["gate_cases"]]
        self.assertGreaterEqual(sum(i.startswith("unit_") for i in ids), 48)   # every check of the 20 unit tests
        self.assertGreaterEqual(sum("confidence" in c for c in DATA["gate_cases"]), 15)
        self.assertEqual(sum(i.startswith("audit_cases:") for i in ids), 2 * 28)
        self.assertEqual(sum(i.startswith("adversarial_cases_v2:") for i in ids), 2 * 44)


if __name__ == "__main__":
    unittest.main()
