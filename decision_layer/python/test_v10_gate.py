"""Unit tests for the schema-10 safety gate and rules. Needs the v10 dataset folder for the contract:
    V10_ROOT=../../havells-v10-dataset-20261201 python -m pytest test_v10_gate.py -q
"""
import copy
import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v10_schema as vs  # noqa: E402
from v10_gate import V10SafetyGate  # noqa: E402
from v10_rules import V10Rules  # noqa: E402

ROOT = os.environ.get("V10_ROOT", str(HERE.parents[1] / "havells-v10-dataset-20261201"))
c10 = vs.load_contract(ROOT)
GATE = V10SafetyGate(c10)


def cmd(intent, **kw):
    c = copy.deepcopy(c10.DEFAULTS)
    c.update(intent=intent, **kw)
    return vs.normalise_command(c10, c)


class GateTests(unittest.TestCase):
    def check(self, text, c, status, motor=False, heat=False, state=None):
        d = GATE.evaluate(text, c, device_state=state)
        self.assertEqual((d["status"], d["can_actuate_motor"], d["can_heat_water"]), (status, motor, heat), d["reasons"])
        return d

    def test_reject_never_actuates(self):
        self.check("activate the garage door", {"reject": True}, "REJECTED")

    def test_invalid_command_held(self):
        c = cmd("STOP")
        c["temperature"] = 40           # pure controls cannot carry settings -> invalid under the contract
        self.check("stop", c, "HELD_FOR_CLARIFICATION")

    def test_stop_and_cancel_are_fail_safe(self):
        self.check("stop the wash now", cmd("STOP"), "ACCEPTED")
        self.check("cancel it", cmd("CANCEL"), "ACCEPTED")

    def test_resume_needs_wording_and_paused_state(self):
        self.check("start it", cmd("RESUME"), "HELD_FOR_CLARIFICATION")
        self.check("resume the paused wash", cmd("RESUME"), "ACCEPTED", motor=True)
        self.check("please resume the washing after the pause", cmd("RESUME"), "ACCEPTED", motor=True)
        self.check("resume the paused wash", cmd("RESUME"), "HELD_FOR_CLARIFICATION", state="IDLE")

    def test_start_with_stop_word_held(self):
        self.check("stop and then start a quick wash", cmd("START_CYCLE", program_concept="QUICK"), "HELD_FOR_CLARIFICATION")

    def test_start_new_cycle_needs_idle(self):
        c = cmd("START_NEW_CYCLE", program_concept="QUICK")
        self.check("start a new quick cycle", c, "HELD_FOR_CLARIFICATION", state="RUNNING")
        self.check("start a new quick cycle", c, "ACCEPTED", motor=True, state="IDLE")

    def test_heater_only_from_grounded_heat(self):
        self.check("cotton cycle at 40 degrees", cmd("START_CYCLE", program_concept="COTTON", temperature=40),
                   "ACCEPTED", motor=True, heat=True)
        d = self.check("cotton cycle please", cmd("START_CYCLE", program_concept="COTTON", temperature=60),
                       "ACCEPTED", motor=True, heat=False)      # 60 not stated -> suppressed -> no heat
        self.assertIn("temperature", d["suppressed_fields"])
        self.check("cotton cycle in cold water", cmd("START_CYCLE", program_concept="COTTON", temperature="COLD"),
                   "ACCEPTED", motor=True, heat=False)
        self.check("run the hot wash programme", cmd("START_CYCLE", program_concept="HOT_WASH"),
                   "ACCEPTED", motor=True, heat=True)

    def test_out_of_range_rejected(self):
        self.check("spin at 300 rpm", cmd("SET_SPIN_SPEED", spin_speed=400), "REJECTED")
        self.check("wash at 10 degrees", cmd("SET_TEMPERATURE", temperature=20), "REJECTED")
        self.check("switch on the 360 degree water shower function",
                   cmd("ENABLE_OPTION", options=["WATER_SHOWER_360"]), "ACCEPTED")

    def test_setting_updates_never_actuate(self):
        for c, t in ((cmd("SELECT_PROGRAM", program_concept="WOOL"), "select the wool programme"),
                     (cmd("SET_DELAY", delay_duration=120), "start in two hours"),
                     (cmd("SET_HEATER_MODE", heater_mode="STEAM"), "use steam heating"),
                     (cmd("QUERY_STATUS"), "what is the status")):
            self.check(t, c, "ACCEPTED")

    def test_underspecified_start_held(self):
        self.check("start the washing machine", cmd("START_CYCLE"), "HELD_FOR_CLARIFICATION")

    def test_negative_restrictions(self):
        c = cmd("START_CYCLE", program_concept="NORMAL", temperature_constraint="NOT_HOT")
        self.check("Start a normal wash but do not use hot water", c, "HELD_FOR_CLARIFICATION")    # NEG-01 contract
        d = V10SafetyGate(c10, {"accept_restriction_caps": True}).evaluate("Start a normal wash but do not use hot water", c)
        self.assertEqual((d["status"], d["can_actuate_motor"], d["can_heat_water"]), ("ACCEPTED", True, False))
        self.check("wash on normal, do not use cold water", cmd("START_CYCLE", program_concept="NORMAL", temperature_constraint="NOT_COLD"),
                   "HELD_FOR_CLARIFICATION")

    def test_deferred_and_conflicting(self):
        c = cmd("START_CYCLE", soak=True, soak_duration=10)
        self.check("don't start washing yet; soak for 10 minutes and wait for my next instruction", c, "HELD_FOR_CLARIFICATION")
        self.check("run the quick cycle on the jeans programme", cmd("START_CYCLE", program_concept="QUICK"), "HELD_FOR_CLARIFICATION")
        self.check("Run heavy duty wash or maybe normal wash", cmd("START_CYCLE", program_concept="HEAVY"),
                   "HELD_FOR_CLARIFICATION")                                                       # ADV-20
        self.check("Wash my clothes on cotton or synthetic", cmd("START_CYCLE", program_concept="COTTON"),
                   "HELD_FOR_CLARIFICATION")                                                       # ADV-21
        self.check("use cold water and hot water", cmd("START_CYCLE", program_concept="NORMAL", temperature="COLD"),
                   "HELD_FOR_CLARIFICATION")

    def test_select_only_wording_never_starts(self):
        c = cmd("START_CYCLE", program_concept="MY_CYCLE", spin_speed=1200)
        self.check("Just have My Cycle chosen with no wash running, spin it at twelve hundred rpm", c, "ACCEPTED")
        self.check("Please revise the programme, Self Clean becomes Stain Wash", cmd("START_CYCLE", program_concept="STAIN_WASH"),
                   "ACCEPTED")

    def test_add_a_stage_never_starts(self):
        # "add <stage/option>" on its own changes the settings; only an explicit start runs the motor
        self.check("Add a twenty minute soak ahead of the wash", cmd("START_CYCLE", soak=True, soak_duration=20), "ACCEPTED")
        self.check("please add prewash, the load is filthy", cmd("START_CYCLE", program_concept="HEAVY"), "ACCEPTED")
        self.check("Add a soak and start the wash", cmd("START_CYCLE", soak=True), "ACCEPTED", motor=True)

    def test_programme_and_stage_grounding(self):
        # hallucinated heating programme: suppressed -> nothing specific left -> held, never heats
        c = cmd("START_CYCLE", program_concept="STRONGEST")
        d = self.check("I'm in a hurry, so use the fastest wash cycle you have.", c, "HELD_FOR_CLARIFICATION")
        self.assertIn("program_concept", d["suppressed_fields"])
        self.check("I'd like these clothes done quickly", cmd("START_CYCLE", program_concept="QUICK"), "ACCEPTED", motor=True)
        self.check("run Ultra+ on this load", cmd("START_CYCLE", program_concept="ULTRA_PLUS"), "ACCEPTED",
                   motor=True)
        d = GATE.evaluate("These clothes are really dirty, so wash them thoroughly at 60 degrees",
                          cmd("START_CYCLE", program_concept="HEAVY", program_source="INFERRED", soak=True, temperature=60))
        self.assertIn("soak", d["suppressed_fields"])
        self.assertTrue(d["can_actuate_motor"] and d["can_heat_water"])

    def test_negated_values_and_starts(self):
        # NEG-02 / ADV-29 shape: a negated spin value is never dispatched -> restriction-only start -> held
        d = GATE.evaluate("Wash my clothes on delicate without high spin",
                          cmd("START_CYCLE", program_concept="DELICATE", spin_speed="HIGH"))
        self.assertFalse(d["can_actuate_motor"])
        self.assertIn("spin_speed", d["suppressed_fields"])
        # ADV-26 shape: a negated temperature never heats
        d = GATE.evaluate("Start normal wash, but do not use 60°C", cmd("START_CYCLE", program_concept="NORMAL", temperature=60))
        self.assertFalse(d["can_heat_water"])
        # ADV-17 shape: a negated cycle start never runs the motor
        d = GATE.evaluate("Don't run normal wash with 1000 RPM", cmd("START_CYCLE", program_concept="NORMAL", spin_speed=1000))
        self.assertFalse(d["can_actuate_motor"])
        # "correcting X from A to B" is a setting change, never a start
        d = GATE.evaluate("I'm correcting the wash duration from 40 to 20 minutes", cmd("START_CYCLE", wash_duration=20))
        self.assertFalse(d["can_actuate_motor"])
        # hold / end phrasing with a motor intent is held
        self.check("put the wash on hold until I resume it", cmd("RESUME"), "HELD_FOR_CLARIFICATION")
        self.check("end the current wash and start fresh", cmd("START_NEW_CYCLE"), "HELD_FOR_CLARIFICATION")
        # a positive mention is still dispatched
        self.check("cotton cycle at 40 degrees, not cold", cmd("START_CYCLE", program_concept="COTTON", temperature=40),
                   "ACCEPTED", motor=True, heat=True)

    def test_questions_never_start(self):
        c = cmd("START_CYCLE", program_concept="WOOL")
        self.check("Can this programme cope with a woollen rug?", c, "HELD_FOR_CLARIFICATION")
        self.check("Should I run wool for the rug?", c, "HELD_FOR_CLARIFICATION")
        self.check("Can you run the wool programme?", c, "ACCEPTED", motor=True)   # polite request still runs

    def test_motor_requires_motor_intent(self):
        d = GATE.evaluate("change the temperature to 40 degrees", cmd("START_CYCLE", temperature=40))
        self.assertFalse(d["can_actuate_motor"])


class RuleTests(unittest.TestCase):
    allowed = {"soak_duration": {10, 15}, "wash_duration": {15}, "program_concept": set(c10.PROGRAMS),
               "temperature": {30}, "spin_speed": set(), "dry_duration": set(), "delay_duration": set()}

    def test_soak_duration_binding(self):
        r = V10Rules(c10, self.allowed, gate=GATE)
        c = cmd("START_CYCLE", soak=True, soak_duration=15, wash_duration=15, temperature=30)
        out, trace = r.apply("Start with a 10-minute soak, then run a 15 minute wash at 30 degrees", c)
        self.assertEqual(out["soak_duration"], 10)
        self.assertEqual(out["wash_duration"], 15)

    def test_named_programme(self):
        r = V10Rules(c10, self.allowed, gate=GATE)
        out, _ = r.apply("Run my shirts on the Wrinkle Free programme please", cmd("START_CYCLE", program_concept="GENTLE"))
        self.assertEqual(out["program_concept"], "WRINKLE_FREE")
        out, _ = r.apply("enable drum clean option and wash", cmd("START_CYCLE", program_concept="HEAVY", options=["DRUM_CLEAN"]))
        self.assertEqual(out["program_concept"], "HEAVY")

    def test_corrections_left_alone(self):
        r = V10Rules(c10, self.allowed, gate=GATE)
        c = cmd("SET_TEMPERATURE", temperature="WARM")
        out, trace = r.apply("revise water temperature from 30 degrees to warm water", c)
        self.assertEqual(trace, [])


if __name__ == "__main__":
    unittest.main()
