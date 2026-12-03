"""Unit tests for the device-defaults step (v10_defaults.py). Needs the v10 dataset folder for the contract:
    V10_ROOT=../../havells-v10-dataset-20261201 python -m pytest test_v10_defaults.py -q
"""
import copy
import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v10_schema as vs  # noqa: E402
from v10_defaults import apply_device_defaults, load_device_defaults  # noqa: E402
from v10_gate import V10SafetyGate  # noqa: E402

ROOT = os.environ.get("V10_ROOT", str(HERE.parents[1] / "havells-v10-dataset-20261201"))
c10 = vs.load_contract(ROOT)
DD = load_device_defaults(c10)
GATE = V10SafetyGate(c10, profile={"allow_device_default_start": True})


def cmd(intent, **kw):
    c = copy.deepcopy(c10.DEFAULTS)
    c.update(intent=intent, **kw)
    return vs.normalise_command(c10, c)


def run(text, c, gate=GATE, state=None):
    return apply_device_defaults(gate.evaluate(text, c, device_state=state), DD, gate.profile)


class DefaultsTests(unittest.TestCase):
    def test_table_is_valid(self):
        self.assertEqual(DD["default_programme"], "NORMAL")

    def test_bare_start_gets_default_programme_and_settings(self):
        d = run("wash my clothes", cmd("START_CYCLE"))
        self.assertEqual(d["status"], "ACCEPTED")
        dev = d["device_command"]
        self.assertEqual((dev["program_concept"], dev["program_source"]), ("NORMAL", "DEFAULT"))
        self.assertEqual(d["defaulted_fields"], {"program_concept": "NORMAL", "temperature": "COLD", "spin_speed": 1000,
                                                 "water_level": "AUTO", "wash_duration": 60, "rinse_count": 2})
        self.assertFalse(d["can_heat_water"])

    def test_bare_start_still_held_without_profile_switch(self):
        d = run("wash my clothes", cmd("START_CYCLE"), gate=V10SafetyGate(c10))
        self.assertEqual(d["status"], "HELD_FOR_CLARIFICATION")
        self.assertIsNone(d["device_command"])

    def test_user_values_are_kept(self):
        d = run("wash cotton at 40 degrees with 1200 rpm",
                cmd("START_CYCLE", program_concept="COTTON", temperature=40, spin_speed=1200))
        dev = d["device_command"]
        self.assertEqual((dev["temperature"], dev["temperature_source"]), (40, "USER"))
        self.assertEqual((dev["spin_speed"], dev["spin_speed_source"]), (1200, "USER"))
        self.assertNotIn("temperature", d["defaulted_fields"])
        self.assertEqual(d["defaulted_fields"], {"water_level": "AUTO", "wash_duration": 90, "rinse_count": 2})
        self.assertTrue(d["can_heat_water"])

    def test_warm_default_never_heats(self):
        d = run("start cotton", cmd("START_CYCLE", program_concept="COTTON"))
        self.assertEqual(d["device_command"]["temperature"], "COLD")
        self.assertFalse(d["can_heat_water"])
        self.assertIn("kept COLD", d["reasons"][-1])

    def test_user_named_heating_programme_gets_its_temperature(self):
        d = run("run the hot wash programme", cmd("START_CYCLE", program_concept="HOT_WASH"))
        self.assertTrue(d["can_heat_water"])
        self.assertEqual(d["device_command"]["temperature"], 60)

    def test_restricted_field_is_not_defaulted(self):
        c = cmd("START_CYCLE", program_concept="COTTON", spin_speed_constraint="NOT_HIGH", spin_speed=None)
        d = apply_device_defaults({"status": "ACCEPTED", "action": "EXECUTE_CYCLE", "can_actuate_motor": True,
                                   "can_heat_water": False, "dispatched_command": c, "reasons": []}, DD, GATE.profile)
        self.assertIsNone(d["device_command"]["spin_speed"])
        self.assertNotIn("spin_speed", d["defaulted_fields"])

    def test_no_defaults_programme(self):
        d = run("just run the spin programme", cmd("START_CYCLE", program_concept="SPIN"))
        self.assertEqual(d["defaulted_fields"], {})
        self.assertEqual(d["device_command"]["program_concept"], "SPIN")

    def test_profile_limits_respected(self):
        gate = V10SafetyGate(c10, profile={"allow_device_default_start": True,
                                           "spin_speeds": ["LOW", "MEDIUM", "HIGH", 0, 400, 600, 800]})
        d = run("start cotton", cmd("START_CYCLE", program_concept="COTTON"), gate=gate)
        self.assertNotIn("spin_speed", d["defaulted_fields"])

    def test_non_start_decisions_get_no_device_command(self):
        for text, c in (("stop the wash", cmd("STOP")), ("resume", cmd("RESUME")),
                        ("just select wool and leave it ready", cmd("SELECT_PROGRAM", program_concept="WOOL")),
                        ("turn on the lights", {"reject": True})):
            d = run(text, c, state="PAUSED" if c.get("intent") == "RESUME" else None)
            self.assertIsNone(d["device_command"], text)
            self.assertEqual(d["defaulted_fields"], {}, text)

    def test_gate_output_is_not_changed(self):
        c = cmd("START_CYCLE", program_concept="COTTON")
        before = GATE.evaluate("start cotton", c)
        after = apply_device_defaults(before, DD, GATE.profile)
        self.assertEqual(before["dispatched_command"], after["dispatched_command"])
        self.assertEqual(before["can_heat_water"], after["can_heat_water"])


if __name__ == "__main__":
    unittest.main()
