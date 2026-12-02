"""Deterministic text rules for schema-10 commands (successor of the v5 clause-aware rules).

Each rule only repairs a field the text states unambiguously; rules are switched on only if they improve
validation exact match (selection in eval_v10_model.py). Every change is recorded in a trace.

  R1 number binding   a number explicitly attached to a stage ("soak for 10 minutes", "dry 20 min", "40 degrees",
                      "800 rpm", "wash for 45 minutes", "start in 2 hours") overrides the model's value for that field
                      when exactly one such value is stated; a stage duration also switches its stage on.
  R2 named programme  exactly one catalogue programme named with programme wording ("the Wrinkle Free programme",
                      "programme ... Eco 40-60") overrides the model's programme (source USER).
"""
import copy
import re

NUM_WORDS = {"one": 1, "two": 2, "three": 3, "five": 5, "ten": 10, "fifteen": 15, "twenty": 20, "twenty five": 25,
             "thirty": 30, "forty": 40, "forty five": 45, "sixty": 60, "ninety": 90, "four hundred": 400,
             "six hundred": 600, "eight hundred": 800, "one thousand": 1000, "a thousand": 1000,
             "twelve hundred": 1200, "fourteen hundred": 1400, "fifteen hundred": 1500}
_NUM = r"(\d+|" + "|".join(sorted((re.escape(w) for w in NUM_WORDS), key=len, reverse=True)) + r")"
_MIN = r"[\s-]*(?:min(?:ute)?s?)\b"
_HOURS = r"[\s-]*(?:hours?|hrs?)\b"

STAGE_PATTERNS = {
    "soak_duration": [r"\bsoak(?:ing|ed)?\b[^.;,]{0,20}?\b(?:for\s+)?" + _NUM + _MIN, r"\b" + _NUM + _MIN + r"[\s-]+soak"],
    "dry_duration": [r"\bdry(?:ing)?\b[^.;,]{0,20}?\b(?:for\s+)?" + _NUM + _MIN, r"\b" + _NUM + _MIN + r"[\s-]+dry"],
    "wash_duration": [r"\bwash(?:ing)?\s+(?:for|duration\s+(?:of|to|at)?)\s+" + _NUM + _MIN,
                      r"\b" + _NUM + _MIN + r"[\s-]+wash"],
    "temperature": [r"\b" + _NUM + r"\s*(?:°\s*c|°|degrees?(?:\s*celsius)?)\b"],
    "spin_speed": [r"\b" + _NUM + r"\s*rpm\b"],
}
DELAY_PATTERNS = [(r"\b(?:delay(?:ed)?|start|begin|run)\b[^.;]{0,25}?\b(?:in|after|by)\s+" + _NUM + _MIN, 1),
                  (r"\b(?:delay(?:ed)?|start|begin|run)\b[^.;]{0,25}?\b(?:in|after|by)\s+" + _NUM + _HOURS, 60)]
SELF_CORRECTION = re.compile(r"\b(?:withdraw|revise|replac|instead|rather|actually|second\s+thought|"
                             r"from\s+[\w\s]{1,30}?\s+to\b|change\s+(?:it|that)\s+to)", re.I)
STAGE_OF = {"soak_duration": "soak", "dry_duration": "dry"}
SOURCE_OF = {"wash_duration": "wash_duration_source", "temperature": "temperature_source",
             "spin_speed": "spin_speed_source", "delay_duration": "delay_duration_source"}


def _val(tok):
    tok = tok.lower().replace("-", " ")
    return int(tok) if tok.isdigit() else NUM_WORDS.get(tok)


def _found(patterns, text, scale=1):
    vals = set()
    for p in patterns:
        for m in re.finditer(p, text, re.I):
            v = _val(m.group(1))
            if v is not None:
                vals.add(v * scale)
    return vals


class V10Rules:
    def __init__(self, c10, allowed_values, enable=("R1", "R2"), gate=None):
        """allowed_values: {field: set of values the model can output} (from the training spec)."""
        self.c10, self.allowed, self.enable = c10, allowed_values, set(enable)
        self.gate = gate   # V10SafetyGate, for its catalogue-name matcher

    def apply(self, text, cmd):
        if not isinstance(cmd, dict) or cmd.get("reject") or cmd.get("intent") in ("STOP", "CANCEL", "RESUME"):
            return cmd, []
        if SELF_CORRECTION.search(text):
            return cmd, []                 # corrections name both the old and the new value: leave to the model
        out, trace = copy.deepcopy(cmd), []
        if "R1" in self.enable:
            cands = {f: _found(p, text) for f, p in STAGE_PATTERNS.items()}
            delay = set()
            for p, scale in DELAY_PATTERNS:
                delay |= _found([p], text, scale)
            cands["delay_duration"] = delay
            for f, vals in cands.items():
                if len(vals) != 1:
                    continue
                v = next(iter(vals))
                if v not in self.allowed.get(f, ()) or out.get(f) == v:
                    continue
                stage = STAGE_OF.get(f)
                relevant = out.get(f) is not None or (stage and out.get(stage) is True) or \
                    out["intent"] in {"soak_duration": ("SET_SOAK",), "dry_duration": ("SET_DRY",),
                                      "wash_duration": ("SET_WASH_DURATION",), "temperature": ("SET_TEMPERATURE",),
                                      "spin_speed": ("SET_SPIN_SPEED",), "delay_duration": ("SET_DELAY",)}[f]
                if not relevant:
                    continue
                trace.append(("R1", f, out.get(f), v))
                out[f] = v
                if f in SOURCE_OF:
                    out[SOURCE_OF[f]] = "USER"
                if f in ("temperature", "spin_speed"):
                    out[f + "_constraint"] = None
                if stage:
                    out[stage] = True
                    out[stage + "_source"] = "USER"
        if "R2" in self.enable and self.gate is not None and out.get("intent") in (
                "START_CYCLE", "START_NEW_CYCLE", "SELECT_PROGRAM"):
            named = self.gate._named_programmes(text)
            if len(named) == 1:
                p = next(iter(named))
                if out.get("program_concept") != p and p in self.allowed.get("program_concept", ()):
                    trace.append(("R2", "program_concept", out.get("program_concept"), p))
                    out["program_concept"], out["program_source"] = p, "USER"
        return out, trace
