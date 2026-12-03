"""Device defaults: fill the settings the user did not mention, after the safety gate has accepted a cycle start.

The gate itself still never adds a setting; this is a separate, later step that builds the command the washer
controller runs (`device_command`). Rules:

  * Only for an ACCEPTED EXECUTE_CYCLE of START_CYCLE / START_NEW_CYCLE (never RESUME, settings updates or queries).
  * A start with no programme gets `default_programme` (needs the gate profile `allow_device_default_start: True`,
    otherwise the gate holds such a start before this step runs).
  * Per-programme values come from device_defaults_v10.json; a wash programme missing from the table uses
    `fallback`; programmes in `no_defaults` (spin, rinse, drain, drum clean, ...) get no field defaults.
  * A field the user (or the model, after grounding) already set is never changed.
  * A field with a user restriction (temperature_constraint, spin_speed_constraint, water_level_constraint) is
    never defaulted.
  * A default never turns the heater on: when the gate did not authorise heating, a warm default becomes COLD.
  * A default outside the machine profile (temperatures, spin speeds, max wash minutes, programmes) is skipped.
  * Defaulted fields get the source "DEFAULT" in `device_command` and are listed in `defaulted_fields`.

    from v10_defaults import load_device_defaults, apply_device_defaults
    dd = load_device_defaults(c10)
    gate = V10SafetyGate(c10, profile={"allow_device_default_start": True})
    decision = apply_device_defaults(gate.evaluate(text, cmd), dd, gate.profile)
"""
import copy
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULTS_PATH = HERE / "device_defaults_v10.json"

START_INTENTS = ("START_CYCLE", "START_NEW_CYCLE")
DEFAULT_FIELDS = ("temperature", "spin_speed", "water_level", "wash_duration", "rinse_count")
CONSTRAINT_FIELD = {"temperature": "temperature_constraint", "spin_speed": "spin_speed_constraint",
                    "water_level": "water_level_constraint"}
SOURCE_FIELD = {"program_concept": "program_source", "temperature": "temperature_source",
                "spin_speed": "spin_speed_source", "water_level": "water_level_source",
                "wash_duration": "wash_duration_source"}
NO_HEAT = ("COLD", 20)
DEFAULT_SOURCE = "DEFAULT"


def load_device_defaults(c10=None, path=DEFAULTS_PATH):
    """Load the defaults table; with the contract module, check every programme and value is allowed."""
    dd = json.loads(Path(path).read_text(encoding="utf-8"))
    assert tuple(dd["fields"]) == DEFAULT_FIELDS, "fields must be " + ", ".join(DEFAULT_FIELDS)
    if c10 is not None:
        progs = set(c10.PROGRAMS)
        assert dd["default_programme"] in progs, dd["default_programme"]
        for p in list(dd["programmes"]) + dd["no_defaults"]:
            assert p in progs, f"unknown programme {p}"
        assert not set(dd["programmes"]) & set(dd["no_defaults"]), "a programme is both defaulted and excluded"
        for name, entry in [("fallback", dd["fallback"])] + list(dd["programmes"].items()):
            for f, v in entry.items():
                assert f in DEFAULT_FIELDS, f"{name}: unknown field {f}"
                allowed = c10.ALLOWED.get(f)
                if allowed is not None:
                    assert v in allowed and v is not None, f"{name}.{f} = {v!r} not allowed"
                else:
                    assert isinstance(v, int) and not isinstance(v, bool) and v > 0, f"{name}.{f} = {v!r}"
    return dd


def _in_profile(field, value, profile):
    if not profile:
        return True
    if field == "temperature":
        return value in profile.get("temperatures", [value])
    if field == "spin_speed":
        return value in profile.get("spin_speeds", [value])
    if field == "wash_duration":
        limit = (profile.get("max_minutes") or {}).get("wash_duration")
        return limit is None or value <= limit
    return True


def apply_device_defaults(decision, defaults, profile=None):
    """Return a copy of the gate decision with `device_command` (None when no cycle starts) and `defaulted_fields`."""
    d = copy.deepcopy(decision)
    d["device_command"] = None
    d["defaulted_fields"] = {}
    cmd = d.get("dispatched_command") or {}
    if not (d.get("status") == "ACCEPTED" and d.get("action") == "EXECUTE_CYCLE" and d.get("can_actuate_motor")
            and cmd.get("intent") in START_INTENTS):
        return d
    dev = copy.deepcopy(cmd)
    filled = {}
    prog = dev.get("program_concept")
    if prog is None:
        prog = defaults["default_programme"]
        allowed_progs = (profile or {}).get("programmes")
        if not allowed_progs or prog in allowed_progs:     # None / empty = every programme (as the gate)
            dev["program_concept"] = prog
            dev["program_source"] = DEFAULT_SOURCE
            filled["program_concept"] = prog
        else:
            prog = None
    if prog is None or prog in defaults["no_defaults"]:
        entry = {}
    else:
        entry = defaults["programmes"].get(prog, defaults["fallback"])
    kept_cold = False
    for f in DEFAULT_FIELDS:
        if f not in entry or dev.get(f) is not None:
            continue
        if f in CONSTRAINT_FIELD and dev.get(CONSTRAINT_FIELD[f]) is not None:
            continue
        v, cold = entry[f], False
        if f == "temperature" and v not in NO_HEAT and not d.get("can_heat_water"):
            v, cold = "COLD", True
        if not _in_profile(f, v, profile):
            continue
        kept_cold = kept_cold or cold
        dev[f] = v
        if f in SOURCE_FIELD:
            dev[SOURCE_FIELD[f]] = DEFAULT_SOURCE
        filled[f] = v
    d["device_command"] = dev
    d["defaulted_fields"] = filled
    if filled:
        d["reasons"].append("Device defaults filled: " + ", ".join(f"{k}={v}" for k, v in filled.items()) + ".")
    if kept_cold:
        d["reasons"].append("Programme default would heat; kept COLD because no heat was requested.")
    return d
