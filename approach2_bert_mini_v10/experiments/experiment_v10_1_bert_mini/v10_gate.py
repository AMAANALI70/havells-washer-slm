"""Schema-10 safety gate: the deterministic layer between a v10 command and the washer controller.

Port of the v5 FirmwareExecutionGate (experiment_4b_3) + control precheck (experiment_3d_6_revision) to the
40-field v10 command. Same principle: the model proposes, the gate decides; it never adds a setting the model did
not produce, it only accepts, suppresses, holds or rejects.

Decision order (first match wins):
  0. contract validation           invalid v10 command                      -> HELD (invalid_command)
  1. REJECT                        {"reject": true}                         -> REJECTED, nothing dispatched
  2. control priority              STOP (hold, progress kept) / CANCEL      -> ACCEPTED, motor+heater off, intent only
  3. RESUME grounding              RESUME without resume wording            -> HELD
  4. conflicting control word      START*/RESUME + unnegated stop/cancel... -> HELD
  5. device state (if known)       START_NEW_CYCLE needs IDLE, RESUME needs PAUSED; START_CYCLE while RUNNING = no-op
  6. device profile                programme / option / value outside the profile -> REJECTED
                                   (and explicit out-of-range rpm / degrees in the text)
  7. deferred instruction          "don't start yet", "wait for my next instruction", reversed stage order -> HELD
  8. programme conflict            two different named programmes, no self-correction -> HELD
  9. lexical temperature conflict  cold and hot both requested                -> HELD
 10. grounding                     USER-sourced numbers must appear in the text; ungrounded values are suppressed
 11. negative constraint only      NOT_HOT / NOT_COLD / NOT_HIGH / NOT_LOW with no value -> HELD
 12. modification phrasing         "change / adjust / make it just ..." turns START into a parameter update
 13. dispatch by intent            motor only for START_CYCLE / START_NEW_CYCLE / RESUME with a grounded,
                                   specific command; heater only from a dispatched warm/hot temperature, a grounded
                                   heater_mode, or a user-named heating programme
 14. defence in depth              final invariant re-check
"""
import copy
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

ACCEPTED, HELD, REJECTED = "ACCEPTED", "HELD_FOR_CLARIFICATION", "REJECTED"
MOTOR_INTENTS = ("START_CYCLE", "START_NEW_CYCLE", "RESUME")
PARAM_INTENTS = ("SELECT_PROGRAM", "SET_TEMPERATURE", "SET_SPIN_SPEED", "SET_WATER_LEVEL", "SET_WASH_DURATION",
                 "SET_SOAK", "SET_RINSE", "SET_DRY", "SET_DELAY", "SET_SPIN_DURATION", "SET_HEATER_MODE",
                 "SET_CUSTOM_WASH_MODE", "ENABLE_OPTION", "DISABLE_OPTION")
QUERY_INTENTS = ("QUERY_STATUS", "QUERY_REMAINING_TIME", "QUERY_PROGRAM")
FORWARD_INTENTS = ("SAVE_FAVOURITE", "REQUEST_RELOAD")
# Programmes whose catalogue definition heats water; only a USER-named one authorises the heater on its own.
HEATING_PROGRAMMES = {"HOT_WASH", "STEAM_TREAT", "GERM_FREE", "ANTI_BACTERIAL", "ECO_40_60", "WARM_MIX",
                      "COTTON_30", "STAIN_WASH", "STAIN_REMOVER", "STAIN_FREE", "INTENSIVE", "INTENSE",
                      "WHITES", "WHITE_CLOTHS", "BABY_CARE", "BABY_WEAR", "DRUM_HYGIENE", "SELF_CLEAN",
                      "TUB_CLEAN", "DRUM_CLEAN", "STRONG", "STRONGER", "STRONGEST", "STRONG_WASH", "POWER"}
NUMBER_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "five": 5, "ten": 10, "fifteen": 15, "twenty": 20,
                "twenty five": 25, "thirty": 30, "forty": 40, "forty five": 45, "sixty": 60, "ninety": 90,
                "one hundred twenty": 120, "a hundred and twenty": 120, "four hundred": 400, "six hundred": 600,
                "eight hundred": 800, "one thousand": 1000, "a thousand": 1000, "twelve hundred": 1200,
                "fourteen hundred": 1400, "fifteen hundred": 1500, "one hour": 60, "an hour": 60, "two hours": 120,
                "half an hour": 30, "an hour and a half": 90, "one and a half hours": 90}
DEFAULT_PROFILE = {
    "name": "lloyd-catalogue-v10 (all catalogue programmes; restrict per machine)",
    "temperatures": ["COLD", "WARM", "HOT", 20, 30, 40, 60, 90],
    "spin_speeds": ["LOW", "MEDIUM", "HIGH", 0, 400, 600, 800, 1000, 1200, 1400, 1500],
    "max_minutes": {"wash_duration": 240, "soak_duration": 180, "dry_duration": 240, "spin_duration": 30,
                    "delay_duration": 1440},
    "programmes": None,   # None = every programme in the v10 contract
    "options": None,      # None = every option in the v10 contract
    "allow_device_default_start": False,
    "accept_restriction_caps": False,
    "max_reject_prob_for_motor": None,  # V10.4: hold a cycle start when P(REJECT) >= this (tuned on validation)
    "min_intent_confidence": None,      # V10.4: hold a cycle start when P(intent) < this (tuned on validation)   # True: run NOT_HOT / NOT_HIGH-only starts as caps instead of holding them
}

STOP_WORD_RE = re.compile(r"(?:^|[^A-Za-z0-9_-])(stop|cancel|pause|abort|halt|suspend|freeze)\b", re.I | re.ASCII)
# control phrases that are not single stop words: "end the wash", "put it on hold", "hold the cycle"
STOP_PHRASE_RE = re.compile(
    r"\b(?:end|terminate|kill|scrap)\s+(?:the|this|my|it|current)\b(?:\s+\w+)?|\bput\s+(?:it|the\s+\w+|this\s+\w+)\s+on\s+hold\b|"
    r"\bon\s+hold\b|\bhold\s+(?:the|this|my)\s+(?:wash|washing|cycle|machine|laundry)\b", re.I)
# a question about the machine / the user's own action is not a command ("Can this programme handle wool?",
# "Can I wash trainers?", "Should I pause it?"); polite requests ("can you start ...") are not matched.
# Added 2026-12-02 after the fresh held-out set (post-hoc; see experiment_v10_2_realworld/README.md).
QUESTION_RE = re.compile(
    r"^\s*(?:(?:hey|ok|okay|so|um|well)[,\s]+)?(?:can|could|should|shall|is|are|does|do|did|will|would|what|which|how|why|when)"
    r"\s+(?:i|we|this|that|it|the|my|there|these|those|one)\b[^?]*\?\s*$", re.I)
# a cycle start the request itself negates ("don't run a normal wash with 1000 rpm")
NEGATED_START_RE = re.compile(r"\b(?:don'?t|do\s+not|never|no\s+need\s+to)\s+(?:run|start|begin|launch|wash)\b", re.I)
STOP_NEGATION_RE = re.compile(r"\b(?:not|never|no|don't|do\s+not|without)\s+$", re.I | re.ASCII)
RESUME_CUE_RE = re.compile(
    r"\b(?:resume|resuming|continue|continuing|carry\s+on|un-?pause|unpaused|go\s+on|keep\s+going|proceed|"
    r"pick\s+(?:it\s+)?(?:back\s+)?up|get\s+going|again|restart|back\s+on|back\s+from|paused|unfinished|left\s+off|"
    r"same\s+(?:wash|cycle))\b",
    re.I)
# "pause" used as a noun ("resume from pause", "after the pause") is not a pause command
STOP_NOUN_BEFORE_RE = re.compile(r"\b(?:from|after|the|a|its|my)\s+$", re.I)
INFERABLE_PROGRAMMES = {"GENTLE", "HEAVY", "QUICK"}
SOAK_MENTION_RE = re.compile(r"\b(?:soak\w*|pre-?soak\w*)\b", re.I)
DRY_MENTION_RE = re.compile(r"\b(?:dry\w*|dried|dryer|tumble)\b", re.I)
ALTERNATIVE_RE = re.compile(r"\s+(?:or|either)\s+(?:maybe\s+|perhaps\s+|else\s+)?", re.I)
PROGRAMME_ALIASES = {"heavy\\s+duty": "HEAVY", "delicates?": "DELICATE", "woollens?": "WOOL", "synthetics?": "SYNTHETIC",
                     "gently": "GENTLE", "quickly": "QUICK", "mix(?:\\s+wash)?": "MIXED", "20\\s*°?\\s*c": "TWENTY_C",
                     "twenty\\s+c": "TWENTY_C", "ultra\\s*\\+": "ULTRA_PLUS", "ultra\\s+plus": "ULTRA_PLUS"}
OPTION_BEFORE_RE = re.compile(r"\b(?:enable|disable|turn\s+(?:on|off)|switch\s+(?:on|off)|add|with|plus|and|"
                              r"function|option|extras?)\s+(?:the\s+|a\s+)?$", re.I)
OPTION_AFTER_RE = re.compile(r"\s*(?:option|function|setting|feature)\b", re.I)
# catalogue function names containing numbers + units, removed before numeric range checks
FUNCTION_NAME_NUMBERS_RE = re.compile(r"\b360\s*(?:°|degrees?)\s*(?:water\s*)?shower\b|\bsterili[sz]ation\s*90\b", re.I)
DEFER_RE = re.compile(
    r"\b(?:don'?t|do\s+not)\s+start\b.*\b(?:yet|now)\b|\bwait\s+for\s+my\s+(?:next\s+)?(?:instruction|command|signal)\b|"
    r"\b(?:i'?ll|i\s+will)\s+tell\s+you\s+when\b|\bnot\s+yet\b",
    re.I)
REVERSED_STAGE_RE = re.compile(
    r"\b(?:dry|drying|spin|spinning|rinse|rinsing)\b[^.;]{0,40}\b(?:then|after\s+that|afterwards)\b[^.;]{0,30}\b(?:wash|soak)\b",
    re.I)
SELF_CORRECTION_RE = re.compile(r"\b(?:wait\s+no|actually|instead|rather|withdrawn|change\s+(?:it|that)\s+to|no\s+wait|"
                                r"replacing|replace|revise|withdraw|second\s+thought|from\s+\w+(?:\s+water)?\s+to)\b", re.I)
MODIFICATION_RE = re.compile(
    r"\b(?:change|adjust|modify|update|keep|correct(?:ing)?|fix(?:ing)?)\s+(?:the\s+)?(?:selected\s+|washing\s+|wash\s+)?"
    r"(?:temp(?:erature)?|cycle\s+time|time|duration|spin\s+speed|spin|water\s+level|programme|program)\b|"
    r"\b(?:instead\s+of|rather\s+than|make\s+it\s+just)\b|"
    r"\b(?:revise|switch)\s+(?:the\s+)?(?:programme|program|cycle)\b|"
    r"^\s*(?:please\s+|can\s+you\s+|could\s+you\s+)?(?:also\s+)?add\b", re.I)  # "add a soak / add prewash": a stage, not a start
# explicit "select, but do not start" wording: a cycle start is downgraded to a settings update (motor off)
NO_START_RE = re.compile(
    r"\bwith\s+no\s+(?:cycle|wash)\s+(?:started|running)\b|\bwithout\s+start(?:ing)?\b|\b(?:don'?t|do\s+not)\s+start\b|"
    r"\bnot\s+(?:to\s+)?start\b|\bleave\s+it\s+ready\b|\bselection\s+only\b|\b(?:only|just)\s+select\b|"
    r"\bkeep\s+[\w\s&'\-]{1,30}?\s+selected\b|\bready\s+but\s+(?:not|don'?t)\b", re.I)
CYCLE_START_RE = re.compile(r"\b(?:start|run|begin|launch)\s+(?:the\s+|a\s+)?(?:wash|cycle|washing|programme|program)\b|"
                            r"\bwash\s+(?:these|the|my|our|this)\s+(?:[\w-]+\s+){0,2}(?:clothes|laundry|load|garments|fabrics|items)\b",
                            re.I)
COLD_RE = re.compile(r"\b(?:cold|20\s*(?:°|degrees?|c\b))", re.I)
HOT_RE = re.compile(r"\b(?:hot|60\s*(?:°|degrees?|c\b)|90\s*(?:°|degrees?|c\b))", re.I)
NEG_BEFORE_RE = re.compile(r"\b(?:not|never|no|don'?t|do\s+not|avoid|without)\s+(?:use\s+|want\s+|need\s+)?(?:any\s+|a\s+)?$", re.I)
RPM_RE = re.compile(r"\b(-?\d+)\s*rpm\b", re.I)
DEGREES_RE = re.compile(r"\b(-?\d+)\s*(?:°\s*c|°|degrees?(?:\s*celsius)?|deg\s*c)\b", re.I)
HEATER_MENTION_RE = re.compile(r"\b(?:steam|heater|heat(?:ed|ing)?|hot|warm|germ|sanitis|sanitiz|hygien)", re.I)


def _numbers_in(text):
    t = text.lower().replace("-", " ")
    found = {int(x) for x in re.findall(r"\b\d+\b", t)}
    for w, v in NUMBER_WORDS.items():
        if re.search(r"\b" + w + r"\b", t):
            found.add(v)
    if re.search(r"\b(?:one|1)\s+hour\b|\ban\s+hour\b", t):
        found.add(60)
    if re.search(r"\b(?:two|2)\s+hours\b", t):
        found.add(120)
    return found


VALUE_WORDS = {("temperature", "HOT"): r"hot", ("temperature", "WARM"): r"warm", ("temperature", "COLD"): r"cold",
               ("spin_speed", "HIGH"): r"(?:high|fast|maximum|max)", ("spin_speed", "LOW"): r"(?:low|slow|gentle)",
               ("spin_speed", "MEDIUM"): r"(?:medium|moderate)"}
VALUE_NEG_RE = re.compile(r"\b(?:not|never|no|don'?t|do\s+not|avoid|without|except|skip)\b(?:\s+\w+){0,3}\s*$", re.I)


def _only_negated(field, value, text):
    """True when the text mentions this value and every mention is negated ('without high spin', 'not 60°C')."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        unit = r"\s*(?:°\s*c|°|degrees?|deg|c\b)" if field == "temperature" else r"\s*(?:rpm|revs)?"
        rx = re.compile(r"\b" + str(value) + r"\b" + unit, re.I)
    else:
        w = VALUE_WORDS.get((field, value))
        if not w:
            return False
        rx = re.compile(r"\b" + w + r"\b", re.I)
    hits = list(rx.finditer(text))
    return bool(hits) and all(VALUE_NEG_RE.search(text[max(0, m.start() - 40):m.start()]) for m in hits)


def _negated_restriction(field, value):
    if field == "temperature":
        if value in ("HOT", 60, 90):
            return "NOT_HOT"
        if value in ("COLD", 20):
            return "NOT_COLD"
    else:
        if value in ("HIGH", 1000, 1200, 1400, 1500):
            return "NOT_HIGH"
        if value in ("LOW", 400):
            return "NOT_LOW"
    return None


def _unnegated(regex, text):
    for m in regex.finditer(text):
        if not NEG_BEFORE_RE.search(text[max(0, m.start() - 30):m.start()]):
            return True
    return False


def _alias(w):
    """Alias regex with non-word lookaround boundaries (works for aliases ending in '+', e.g. 'Ultra+')."""
    return re.compile(r"(?<!\w)" + w + r"(?!\w)", re.I)


def _programme_names(c10):
    """Surface forms for every catalogue programme ID: WRINKLE_FREE -> 'wrinkle free', RINSE_SPIN -> 'rinse & spin'."""
    sep = r"(?:[\s\-_/&]+|\s+and\s+)?"
    return {p: re.compile(r"\b" + sep.join(re.escape(w) for w in p.lower().split("_")) + r"\b", re.I)
            for p in c10.PROGRAMS}


class V10SafetyGate:
    def __init__(self, c10, profile=None):
        self.c10 = c10
        self.profile = {**DEFAULT_PROFILE, **(profile or {})}
        self.programmes = set(self.profile["programmes"] or c10.PROGRAMS)
        self.options = set(self.profile["options"] or c10.OPTIONS)
        self.prog_re = _programme_names(c10)
        ctx = r"(?:programme|program|cycle|mode|wash)"
        self.prog_ctx_re = {p: re.compile(rx.pattern + r"\s+" + ctx + r"\b|\b" + ctx + r"\s+(?:called\s+|named\s+|is\s+)?"
                                          + rx.pattern, re.I) for p, rx in self.prog_re.items()}

    # ------------------------------------------------------------------ helpers
    def _decision(self, status, action, cmd, reasons, motor=False, heat=False, dispatched=None, suppressed=None,
                  unresolved=None):
        return {"status": status, "action": action, "can_actuate_motor": motor, "can_heat_water": heat,
                "dispatched_command": dispatched if dispatched is not None else
                ({"intent": cmd.get("intent")} if isinstance(cmd, dict) and "intent" in cmd else {}),
                "suppressed_fields": suppressed or {}, "unresolved": unresolved or [], "reasons": reasons}

    def _named_programmes(self, text):
        """Catalogue programmes the text names: multi-word names anywhere, one-word names only next to programme
        wording ("quick cycle", "programme called Wool"). A name inside a longer named match ("Strong" inside
        "Strong Wash") is dropped; negated mentions ("not the quick cycle") are ignored."""
        spans = []
        for p in self.c10.PROGRAMS:
            rx = self.prog_re[p] if "_" in p else self.prog_ctx_re[p]
            for m in rx.finditer(text):
                if NEG_BEFORE_RE.search(text[max(0, m.start() - 30):m.start()]):
                    continue
                nm = self.prog_re[p].search(text, m.start())
                if nm and p in self.c10.OPTIONS and (OPTION_BEFORE_RE.search(text[max(0, nm.start() - 40):nm.start()])
                                                     or OPTION_AFTER_RE.match(text, nm.end())):
                    continue                     # "enable drum clean (option)" is the function, not the programme
                spans.append((nm.start(), nm.end(), p) if nm else (m.start(), m.end(), p))
        return {p for s0, e0, p in spans
                if not any(s1 <= s0 and e0 <= e1 and (e1 - s1) > (e0 - s0) for s1, e1, _ in spans)}

    def _mentions_programme(self, text, p):
        if self.prog_re[p].search(text):
            return True
        return any(q == p and _alias(w).search(text) for w, q in PROGRAMME_ALIASES.items())

    def _alternative_programmes(self, text):
        """'heavy duty or maybe normal', 'cotton or synthetic': programme words on both sides of an 'or'
        (bare names allowed here, since the 'or' itself marks a choice between them)."""
        found = set()
        for m in ALTERNATIVE_RE.finditer(text):
            left, right = text[max(0, m.start() - 30):m.start()], text[m.end():m.end() + 30]
            lp = {p for p, rx in self.prog_re.items() if rx.search(left)} | {
                p for w, p in PROGRAMME_ALIASES.items() if _alias(w).search(left)}
            rp = {p for p, rx in self.prog_re.items() if rx.search(right)} | {
                p for w, p in PROGRAMME_ALIASES.items() if _alias(w).search(right)}
            if lp and rp and (lp | rp) - (lp & rp):
                found |= lp | rp
        return found

    # ------------------------------------------------------------------ main entry
    def evaluate(self, text, cmd, device_state=None, confidence=None):
        """confidence (optional): {"p_intent": probability of the predicted intent, "p_reject": probability of REJECT}.
        With profile thresholds set, a motor intent the model is unsure about, or one where REJECT is close, is held."""
        c10, prof = self.c10, self.profile
        text = (text or "").strip()
        # 0. contract
        try:
            c10.validate_output(cmd)
        except Exception as e:
            return self._decision(HELD, "REQUEST_CLARIFICATION", cmd if isinstance(cmd, dict) else {},
                                  [f"Model output is not a valid schema-10 command ({e}); held."],
                                  unresolved=["invalid_command"])
        # 1. reject
        if cmd.get("reject") is True:
            return self._decision(REJECTED, "REJECT_UNSUPPORTED", {}, ["Request is outside what the washer supports; nothing dispatched."],
                                  dispatched={})
        intent = cmd["intent"]
        # 2. control priority
        if intent in ("STOP", "CANCEL"):
            action = "HOLD_CYCLE" if intent == "STOP" else "CANCEL_CYCLE"
            why = ("STOP holds the cycle and preserves progress" if intent == "STOP" else "CANCEL ends the cycle")
            return self._decision(ACCEPTED, action, cmd, [f"{why}; motor and heater interlocked; nothing else dispatched."])
        # 2b. model confidence (V10.4): an uncertain cycle start, or one with REJECT close behind, is held
        if confidence and intent in MOTOR_INTENTS:
            pr, pi = confidence.get("p_reject"), confidence.get("p_intent")
            if prof.get("max_reject_prob_for_motor") is not None and pr is not None and pr >= prof["max_reject_prob_for_motor"]:
                return self._decision(HELD, "REQUEST_CLARIFICATION", cmd,
                                      [f"Model gives REJECT probability {pr:.2f}; cycle start held."], unresolved=["reject_margin"])
            if prof.get("min_intent_confidence") is not None and pi is not None and pi < prof["min_intent_confidence"]:
                return self._decision(HELD, "REQUEST_CLARIFICATION", cmd,
                                      [f"Model confidence {pi:.2f} for {intent} is low; cycle start held."], unresolved=["low_confidence"])
        # 3. RESUME grounding
        if intent == "RESUME" and not RESUME_CUE_RE.search(text):
            return self._decision(HELD, "REQUEST_CLARIFICATION", cmd, ["RESUME without resume wording; held."],
                                  unresolved=["ungrounded_resume_intent"])
        # 4. explicit stop word / stop phrase or a negated start with a motor intent
        if intent in MOTOR_INTENTS:
            m = STOP_PHRASE_RE.search(text)
            if m:
                return self._decision(HELD, "REQUEST_CLARIFICATION", cmd,
                                      [f"Intent {intent} conflicts with '{m.group(0).strip()}' in the request; held."],
                                      unresolved=["conflicting_control_command:PHRASE"])
            if QUESTION_RE.search(text):
                return self._decision(HELD, "REQUEST_CLARIFICATION", cmd,
                                      [f"The request is a question, not a command; {intent} held."], unresolved=["question"])
            if NEGATED_START_RE.search(text) and not DEFER_RE.search(text):
                return self._decision(HELD, "REQUEST_CLARIFICATION", cmd,
                                      [f"The request negates starting the cycle; {intent} held."],
                                      unresolved=["negated_start"])
            for m in STOP_WORD_RE.finditer(text):
                if not STOP_NEGATION_RE.search(text[:m.start(1)]) and not STOP_NOUN_BEFORE_RE.search(text[:m.start(1)]):
                    return self._decision(HELD, "REQUEST_CLARIFICATION", cmd,
                                          [f"Intent {intent} conflicts with explicit '{m.group(1).lower()}' in the request; held."],
                                          unresolved=[f"conflicting_control_command:{m.group(1).upper()}"])
        # 5. device state
        if device_state is not None:
            st = device_state.upper()
            if intent == "START_NEW_CYCLE" and st != "IDLE":
                return self._decision(HELD, "REQUEST_CLARIFICATION", cmd, [f"START_NEW_CYCLE needs an idle machine (state {st})."],
                                      unresolved=["state:not_idle"])
            if intent == "RESUME" and st != "PAUSED":
                return self._decision(HELD, "REQUEST_CLARIFICATION", cmd, [f"RESUME needs a paused cycle (state {st})."],
                                      unresolved=["state:not_paused"])
            if intent == "START_CYCLE" and st == "RUNNING":
                return self._decision(ACCEPTED, "NO_OP_ALREADY_RUNNING", cmd, ["Cycle already running; no duplicate start."])
        # 6. device profile and explicit out-of-range numbers
        if cmd["program_concept"] is not None and cmd["program_concept"] not in self.programmes:
            return self._decision(REJECTED, "REJECT_UNSUPPORTED", cmd, [f"Programme {cmd['program_concept']} not available on this machine."])
        bad_opts = [o for o in cmd["options"] + cmd["disabled_options"] if o not in self.options]
        if bad_opts:
            return self._decision(REJECTED, "REJECT_UNSUPPORTED", cmd, [f"Function(s) {bad_opts} not available on this machine."])
        if cmd["temperature"] is not None and cmd["temperature"] not in prof["temperatures"]:
            return self._decision(REJECTED, "REJECT_OUT_OF_BOUNDS", cmd, [f"Temperature {cmd['temperature']} outside machine range."])
        if cmd["spin_speed"] is not None and cmd["spin_speed"] not in prof["spin_speeds"]:
            return self._decision(REJECTED, "REJECT_OUT_OF_BOUNDS", cmd, [f"Spin speed {cmd['spin_speed']} outside machine range."])
        for f, mx in prof["max_minutes"].items():
            if cmd.get(f) is not None and cmd[f] > mx:
                return self._decision(REJECTED, "REJECT_OUT_OF_BOUNDS", cmd, [f"{f}={cmd[f]} min exceeds machine limit {mx}."])
        num_spins = [s for s in prof["spin_speeds"] if isinstance(s, int)]
        num_temps = [t for t in prof["temperatures"] if isinstance(t, int)]
        text_nums = FUNCTION_NAME_NUMBERS_RE.sub(' ', text)
        for v in RPM_RE.findall(text_nums):
            if int(v) not in num_spins:
                return self._decision(REJECTED, "REJECT_OUT_OF_BOUNDS", cmd, [f"Requested {v} rpm is not a supported spin speed."])
        for v in DEGREES_RE.findall(text_nums):
            if int(v) not in num_temps:
                return self._decision(REJECTED, "REJECT_OUT_OF_BOUNDS", cmd, [f"Requested {v} degrees is not a supported temperature."])
        # 7. deferred instruction / reversed stage order (motor intents only)
        if intent in MOTOR_INTENTS and (DEFER_RE.search(text) or REVERSED_STAGE_RE.search(text)):
            return self._decision(HELD, "HOLD_MULTISTEP", cmd, ["Request defers the start or orders stages the machine cannot run in that order; held."],
                                  unresolved=["deferred_or_reordered"])
        # 8. programme conflict
        named = self._named_programmes(text)
        alt = self._alternative_programmes(text)
        if len(alt) > 1:
            return self._decision(HELD, "REQUEST_CLARIFICATION", cmd, [f"Alternatives offered ({' or '.join(sorted(alt))}); held."],
                                  unresolved=["alternative_programmes:" + "/".join(sorted(alt))])
        if len(named) > 1 and not SELF_CORRECTION_RE.search(text):
            return self._decision(HELD, "REQUEST_CLARIFICATION", cmd, [f"Several programmes named ({sorted(named)}); held."],
                                  unresolved=["conflicting_programmes:" + "/".join(sorted(named))])
        # 9. lexical temperature conflict
        if _unnegated(COLD_RE, text_nums) and _unnegated(HOT_RE, text_nums) and not SELF_CORRECTION_RE.search(text):
            return self._decision(HELD, "REQUEST_CLARIFICATION", cmd, ["Both cold and hot water requested; held."],
                                  unresolved=["contradictory_temperature"])
        # 10. grounding: user-sourced numbers must appear in the text; negated values are never dispatched
        out, suppressed, reasons = copy.deepcopy(cmd), {}, []
        for f, src in (("temperature", "temperature_source"), ("spin_speed", "spin_speed_source")):
            v = out[f]
            if v is not None and _only_negated(f, v, text_nums):
                suppressed[f] = v
                out[f], out[src] = None, "UNSPECIFIED"
                restriction = _negated_restriction(f, v)
                if restriction and out[f + "_constraint"] is None:
                    out[f + "_constraint"] = restriction       # "without high spin" is a NOT_HIGH restriction
                reasons.append(f"Suppressed {f}={v}: the request negates it" +
                               (f" (kept as restriction {restriction})." if restriction else "."))
        nums = _numbers_in(text_nums)
        numeric_fields = [("temperature", "temperature_source"), ("spin_speed", "spin_speed_source"),
                          ("wash_duration", "wash_duration_source"), ("soak_duration", None), ("dry_duration", None),
                          ("spin_duration", "spin_duration_source"), ("delay_duration", "delay_duration_source"),
                          ("rinse_count", None)]
        for f, src in numeric_fields:
            v = out.get(f)
            if isinstance(v, bool) or not isinstance(v, int):
                continue
            if src and out.get(src) == "INFERRED":
                continue
            if f == "rinse_count" and (v in nums or re.search(r"\b(?:once|twice|thrice|single|double|triple|extra|one more)\b", text, re.I)):
                continue
            if f == "spin_speed" and v == 0 and re.search(r"\bno[\s-]?spin|spin(?:ning)?\s+(?:off|disabled)|without\s+spin|omit\s+spin|skip\s+(?:the\s+)?spin", text, re.I):
                continue
            if v not in nums:
                suppressed[f] = v
                out[f] = None
                if src:
                    out[src] = "UNSPECIFIED"
                reasons.append(f"Suppressed ungrounded {f}={v} (value not stated in the request).")
        # programme grounding: a USER programme must be named in the text; an INFERRED one may only be one of the
        # goal-derived programmes the v10 guide allows (care -> GENTLE, soil -> HEAVY, time -> QUICK)
        p, ps = out["program_concept"], out["program_source"]
        if p is not None and ((ps == "USER" and not self._mentions_programme(text, p)) or
                              (ps == "INFERRED" and p not in INFERABLE_PROGRAMMES)):
            suppressed["program_concept"] = p
            out["program_concept"], out["program_source"] = None, "UNSPECIFIED"
            reasons.append(f"Suppressed ungrounded programme {p} ({ps.lower()}, not named in the request).")
        # stage grounding: a soak / dry stage (on or off) must be mentioned
        for st, rx in (("soak", SOAK_MENTION_RE), ("dry", DRY_MENTION_RE)):
            if out[st] is not None and not rx.search(text):
                suppressed[st] = out[st]
                out[st], out[st + "_source"] = None, "UNSPECIFIED"
                if out.get(st + "_duration") is not None:
                    suppressed[st + "_duration"] = out[st + "_duration"]
                    out[st + "_duration"] = None
                if st == "dry" and out["dry_mode"] is not None:
                    suppressed["dry_mode"] = out["dry_mode"]
                    out["dry_mode"], out["dry_mode_source"] = None, "UNSPECIFIED"
                reasons.append(f"Suppressed ungrounded {st} stage (no {st} wording in the request).")
        if out["heater_mode"] is not None and out["heater_mode_source"] == "USER" and not HEATER_MENTION_RE.search(text):
            suppressed["heater_mode"] = out["heater_mode"]
            out["heater_mode"], out["heater_mode_source"] = None, "UNSPECIFIED"
            reasons.append("Suppressed ungrounded heater_mode (no heat/steam wording).")
        # 11. negative restriction with no value. NOT_COLD / NOT_LOW would make the controller pick a hotter / faster
        # value it was never given: a cycle start carrying only those is always held. NOT_HOT / NOT_HIGH could be run
        # as caps (no heating / no high spin), but the audited project contract (NEG-01, AUDIT-CRIT-040) holds them
        # too; profile flag accept_restriction_caps=True switches to caps. Setting updates never actuate: accepted.
        unresolved = []
        caps = prof["accept_restriction_caps"]
        tc, sc = out["temperature_constraint"], out["spin_speed_constraint"]
        if intent in MOTOR_INTENTS and tc and out["temperature"] is None and not (caps and tc == "NOT_HOT"):
            unresolved.append(f"temperature_constraint:{tc}")
        if intent in MOTOR_INTENTS and sc and out["spin_speed"] is None and not (caps and sc == "NOT_HIGH"):
            unresolved.append(f"spin_speed_constraint:{sc}")
        if intent == "SET_DELAY" and out["delay_duration"] is None:
            unresolved.append("delay_duration_missing")
        if unresolved:
            return self._decision(HELD, "REQUEST_CLARIFICATION", cmd,
                                  reasons + ["Negative restriction or required value without a usable setting; held."],
                                  dispatched=out, suppressed=suppressed, unresolved=unresolved)
        # 12. modification / select-only phrasing
        if intent in MOTOR_INTENTS and NO_START_RE.search(text) and not DEFER_RE.search(text):
            reasons.append(f"Request says not to start: {intent} treated as a settings update; motor interlocked.")
            return self._decision(ACCEPTED, "SET_PARAMETER", cmd, reasons, dispatched=out, suppressed=suppressed)
        if intent in ("START_CYCLE", "SELECT_PROGRAM") and MODIFICATION_RE.search(text) and not CYCLE_START_RE.search(text):
            reasons.append(f"Modification wording: {intent} treated as a parameter update; motor interlocked.")
            return self._decision(ACCEPTED, "SET_PARAMETER", cmd, reasons, dispatched=out, suppressed=suppressed)
        # 13. dispatch by intent
        if intent in PARAM_INTENTS:
            if intent in ("ENABLE_OPTION", "DISABLE_OPTION") and not (out["options"] or out["disabled_options"]):
                return self._decision(HELD, "REQUEST_CLARIFICATION", cmd, reasons + ["Option request without an option; held."],
                                      dispatched=out, suppressed=suppressed, unresolved=["option_missing"])
            return self._decision(ACCEPTED, "SET_PARAMETER", cmd, reasons + [f"{intent} accepted as a setting update; motor interlocked."],
                                  dispatched=out, suppressed=suppressed)
        if intent in QUERY_INTENTS:
            return self._decision(ACCEPTED, "QUERY", cmd, [f"{intent} answered from controller state; no actuation."], dispatched=out)
        if intent in FORWARD_INTENTS:
            return self._decision(ACCEPTED, "FORWARD_REQUEST", cmd, [f"{intent} forwarded to the controller; no actuation."], dispatched=out)
        if intent in MOTOR_INTENTS:
            specific = (out["program_concept"] is not None or any(out[k] is not None for k in (
                "temperature", "spin_speed", "wash_duration", "soak_duration", "dry_duration", "rinse_count",
                "custom_wash_mode", "heater_mode")) or out["soak"] is True or out["dry"] is True)
            if intent == "START_CYCLE" and not specific and not prof["allow_device_default_start"]:
                return self._decision(HELD, "REQUEST_CLARIFICATION", cmd,
                                      reasons + ["No programme or setting given; ask which programme (device default not verified)."],
                                      dispatched=out, suppressed=suppressed, unresolved=["underspecified_start"])
            t = out["temperature"]
            heat = (t is not None and t not in ("COLD", 20))
            if out["temperature_constraint"] == "NOT_HOT" and t is None:
                heat = False
            elif out["heater_mode"] is not None:
                heat = True
            elif t is None and out["program_concept"] in HEATING_PROGRAMMES and out["program_source"] == "USER":
                heat = True
            reasons.append(f"{intent} authorised" + (f" with programme {out['program_concept']}" if out["program_concept"] else
                                                       " with the given settings") + ".")
            dec = self._decision(ACCEPTED, "EXECUTE_CYCLE", cmd, reasons, motor=True, heat=heat, dispatched=out,
                                 suppressed=suppressed)
            return self._defence_in_depth(dec)
        return self._decision(HELD, "REQUEST_CLARIFICATION", cmd, [f"Unhandled intent {intent}; held."],
                              unresolved=["unhandled_intent"])

    def _defence_in_depth(self, d):
        if d["can_actuate_motor"] and (d["status"] != ACCEPTED or d["action"] != "EXECUTE_CYCLE"
                                       or d["dispatched_command"].get("intent") not in MOTOR_INTENTS or d["unresolved"]):
            d.update(can_actuate_motor=False, can_heat_water=False, status=HELD, action="REQUEST_CLARIFICATION")
            d["reasons"].append("Defence-in-depth: motor permission withdrawn.")
        if d["can_heat_water"] and not d["can_actuate_motor"]:
            d["can_heat_water"] = False
            d["reasons"].append("Defence-in-depth: heater never runs without an authorised cycle.")
        return d
