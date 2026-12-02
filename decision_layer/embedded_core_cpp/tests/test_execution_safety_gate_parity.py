"""Cross-check canonical Python gate fixtures with the portable C++ core."""
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = HERE.parent
FIXTURE = HERE / "fixtures" / "execution_gate_golden.json"
SCALAR_NAMES = ["intent", "program_concept", "program_source", "load_type", "load_type_source",
                "soil_level", "soil_level_source", "stain_type", "stain_type_source", "temperature",
                "temperature_source", "temperature_constraint", "spin_speed", "spin_speed_source",
                "spin_speed_constraint", "water_level", "water_level_source", "wash_duration",
                "wash_duration_source", "soak", "soak_source", "soak_duration", "rinse_count",
                "dry", "dry_source", "dry_duration"]
OPTIONS = ["CHILD_LOCK", "DRUM_CLEAN", "EXTRA_RINSE", "PREWASH", "SOAK", "STAIN_REMOVAL", "STEAM"]
CONSTRAINTS = ["cleaning_priority", "fabric_care_priority", "time_priority"]


def encode(value):
    if value is None:
        return "~"
    if isinstance(value, bool):
        return "b:" + ("1" if value else "0")
    if isinstance(value, (int, float)):
        return "n:" + str(value)
    return "s:" + str(value).encode("utf-8").hex()


def bitset(values):
    return "".join("1" if value in (values or []) else "0" for value in OPTIONS)


def protocol(case):
    p = case["predictions"]
    fields = [case["text"].encode("utf-8").hex()]
    fields.extend(encode(p.get(name)) for name in SCALAR_NAMES)
    fields.extend([bitset(p.get("options")), bitset(p.get("disabled_options"))])
    constraints = p.get("constraints") or {}
    fields.extend(encode(constraints.get(name)) for name in CONSTRAINTS)
    fields.append(";".join(value.encode("utf-8").hex() for value in (p.get("unresolved_constraints") or [])))
    fields.extend(["0", case.get("cycle_state", "U"), "1" if p.get("can_motor") else "0",
                   "1" if p.get("can_heat") else "0", "1" if "mystery_actuator" in p else "0"])
    presence_names = SCALAR_NAMES + ["options", "disabled_options", "constraints", "unresolved_constraints",
                                     "can_motor", "can_heat", "mystery_actuator"]
    fields.append(",".join(name for name in presence_names if name in p))
    return "|".join(fields)


class ExecutionGateParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("g++")
        if not compiler:
            raise unittest.SkipTest("g++ is required for the C++ safety gate parity runner")
        cls.tmp = tempfile.TemporaryDirectory(prefix="execution-gate-")
        cls.exe = Path(cls.tmp.name) / ("gate.exe" if os.name == "nt" else "gate")
        sources = [CORE / "output_decoder.cpp", CORE / "execution_safety_gate.cpp",
                   HERE / "execution_gate_runner.cpp"]
        subprocess.run([compiler, "-std=c++11", "-O2", "-Wall", "-Wextra", "-Werror", "-pedantic",
                        *map(str, sources), "-o", str(cls.exe)], check=True, capture_output=True, text=True)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "tmp"):
            cls.tmp.cleanup()

    def test_python_golden_matches_cpp_gate_decisions(self):
        fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        run = subprocess.run([str(self.exe)], input="\n".join(protocol(c) for c in fixture["cases"]) + "\n",
                             check=True, capture_output=True, text=True, encoding="utf-8")
        outputs = [json.loads(line) for line in run.stdout.splitlines()]
        self.assertEqual(len(outputs), len(fixture["cases"]))
        for case, actual in zip(fixture["cases"], outputs):
            with self.subTest(case=case["id"]):
                expected = case.get("expected_stateful_cpp", case["expected"])
                for key in ("status", "action", "can_actuate_motor", "can_heat_water",
                            "dispatched_payload", "suppressed_fields", "unresolved_constraints", "reasons"):
                    if key in expected:
                        self.assertEqual(actual[key], expected[key], key)


if __name__ == "__main__":
    unittest.main()
