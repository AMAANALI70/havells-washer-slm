"""Generate the schema-10 gate tables and golden fixtures for the C++ port.

Runs the canonical Python schema-10 code (experiment_v10_1_bert_mini: v10_gate.V10SafetyGate, v10_rules.V10Rules,
v10_schema.normalise_command) and writes:

  embedded_core/v10_catalogue.hpp             symbol enum (every contract string) and table sizes
  embedded_core/v10_gate_tables.inc           catalogue IDs (PROGRAMS / OPTIONS / INTENTS / ALLOWED enums, read from the
                                              contract module at runtime, exactly as the Python gate does), gate and
                                              rule constants and regex sources taken from the Python module objects,
                                              and the Unicode \\w / \\d / \\s classes of this Python build.
  embedded_core/tests/fixtures/v10_gate_golden.json
                                              hand-written inputs + the Python decisions (gate, rules, normalise).

Only programme / option / enum IDs (public catalogue names) leave the proprietary dataset folder; no dataset rows,
guide text or contract code are copied. Utterances come from the unit tests, the committed intent-audit suites
(experiment_3d_6_revision/intent_audit) and the cases written below.

    V10_ROOT=../../havells-v10-dataset-20261201 python tools/generate_v10_gate_golden.py
"""
import copy
import inspect
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

CORE = Path(__file__).resolve().parents[1]
EXPERIMENTS = CORE.parents[1]
V10_DIR = EXPERIMENTS / "experiment_v10_1_bert_mini"
AUDIT_DIR = EXPERIMENTS / "experiment_3d_6_revision" / "intent_audit"
sys.path.insert(0, str(V10_DIR))

import v10_gate as vg  # noqa: E402
import v10_rules as vr  # noqa: E402
import v10_schema as vs  # noqa: E402

DEFAULT_ROOT = EXPERIMENTS.parent / "havells-v10-dataset-20261201"
if not DEFAULT_ROOT.exists():                     # worktree checkouts: the dataset sits next to the main checkout
    for parent in EXPERIMENTS.parents:
        if (parent / "havells-v10-dataset-20261201").exists():
            DEFAULT_ROOT = parent / "havells-v10-dataset-20261201"
            break
ROOT = os.environ.get("V10_ROOT", str(DEFAULT_ROOT))
c10 = vs.load_contract(ROOT)

# The C++ field enum (v10_command.hpp) follows this order; generation fails if the contract ever changes it.
FIELDS = ["intent", "program_concept", "program_source", "load_type", "load_type_source", "soil_level",
          "soil_level_source", "stain_type", "stain_type_source", "temperature", "temperature_source",
          "temperature_constraint", "spin_speed", "spin_speed_source", "spin_speed_constraint", "water_level",
          "water_level_source", "water_level_constraint", "wash_duration", "wash_duration_source", "soak",
          "soak_source", "soak_duration", "rinse_count", "dry", "dry_source", "dry_duration", "options",
          "disabled_options", "constraints", "spin_duration", "spin_duration_source", "delay_duration",
          "delay_duration_source", "dry_mode", "dry_mode_source", "heater_mode", "heater_mode_source",
          "custom_wash_mode", "custom_wash_mode_source"]

# Regexes the Python gate builds inline (inside functions). Each string is checked against the Python source below so
# the C++ copy cannot drift silently.
INLINE = {
    "NUM_DIGITS": (r"\b\d+\b", 0),
    "NUM_ONE_HOUR": (r"\b(?:one|1)\s+hour\b|\ban\s+hour\b", 0),
    "NUM_TWO_HOURS": (r"\b(?:two|2)\s+hours\b", 0),
    "RINSE_WORDS": (r"\b(?:once|twice|thrice|single|double|triple|extra|one more)\b", re.I),
    "NO_SPIN": (r"\bno[\s-]?spin|spin(?:ning)?\s+(?:off|disabled)|without\s+spin|omit\s+spin|skip\s+(?:the\s+)?spin", re.I),
}
GATE_PATTERNS = ["STOP_WORD_RE", "STOP_NEGATION_RE", "RESUME_CUE_RE", "STOP_NOUN_BEFORE_RE", "SOAK_MENTION_RE",
                 "DRY_MENTION_RE", "ALTERNATIVE_RE", "OPTION_BEFORE_RE", "OPTION_AFTER_RE", "FUNCTION_NAME_NUMBERS_RE",
                 "DEFER_RE", "REVERSED_STAGE_RE", "SELF_CORRECTION_RE", "MODIFICATION_RE", "NO_START_RE",
                 "CYCLE_START_RE", "COLD_RE", "HOT_RE", "NEG_BEFORE_RE", "RPM_RE", "DEGREES_RE", "HEATER_MENTION_RE",
                 "STOP_PHRASE_RE", "NEGATED_START_RE", "VALUE_NEG_RE",
                 "QUESTION_RE"]
# _only_negated() builds r"\b" + value + r"\b" + unit (ints) or r"\b" + VALUE_WORDS[...] + r"\b" (words), re.I
VALUE_UNITS = {"temperature": r"\s*(?:°\s*c|°|degrees?|deg|c\b)", "spin_speed": r"\s*(?:rpm|revs)?"}
VALUE_FIELDS = ["temperature", "spin_speed"]
RULE_STAGE_FIELDS = ["soak_duration", "dry_duration", "wash_duration", "temperature", "spin_speed"]


# ----------------------------------------------------------------------------------------------------- header
def c_string(s):
    out = []
    for ch in s.encode("utf-8"):
        if ch in (0x22, 0x5C, 0x3F) or ch < 0x20 or ch >= 0x7F:
            out.append("\\%03o" % ch)            # octal escapes: never swallow following hex digits, no trigraphs
        else:
            out.append(chr(ch))
    return '"' + "".join(out) + '"'


def flags_of(flags):
    return ("kRegexIgnoreCase" if flags & re.I else "0") + (" | kRegexAscii" if flags & re.A else "")


def ranges(cps):
    out, start, prev = [], None, None
    for cp in cps:
        if start is None:
            start = prev = cp
        elif cp == prev + 1:
            prev = cp
        else:
            out.append((start, prev))
            start = prev = cp
    if start is not None:
        out.append((start, prev))
    return out


def emit_header(path):
    src_gate = inspect.getsource(vg)
    for name, (pat, _) in INLINE.items():
        assert 'r"' + pat + '"' in src_gate, f"inline pattern {name} drifted from v10_gate.py"
    gate = vg.V10SafetyGate(c10)

    symbols = set(c10.INTENTS) | set(c10.PROGRAMS) | set(c10.OPTIONS) | {"USER", "INFERRED", "UNSPECIFIED", "HIGH"}
    for vals in c10.ALLOWED.values():
        symbols |= {v for v in vals if isinstance(v, str)}
    for group in (vg.MOTOR_INTENTS, vg.PARAM_INTENTS, vg.QUERY_INTENTS, vg.FORWARD_INTENTS):
        symbols |= set(group)
    symbols = sorted(symbols)
    sym_id = {s: i for i, s in enumerate(symbols)}
    for s in symbols:
        assert re.fullmatch(r"[A-Z][A-Z0-9_]*", s), s

    assert list(c10.DEFAULTS) == FIELDS, "schema-10 field order changed"
    for f, v in c10.DEFAULTS.items():
        expect = [] if f in ("options", "disabled_options") else {} if f == "constraints" else \
            "UNSPECIFIED" if f.endswith("_source") else None
        assert v == expect and type(v) is type(expect), f
    assert list(c10.SOURCES.values()) == [f + "_source" if f != "program_concept" else "program_source"
                                          for f in c10.SOURCES]

    def value(v):
        if v is None:
            return "{kV10Null, 0, 0}"
        if isinstance(v, bool):
            return "{kV10Bool, 0, %d}" % int(v)
        if isinstance(v, int):
            return "{kV10Int, 0, %d}" % v
        return "{kV10String, kV10Sym_%s, 0}" % v

    banner = ["// Generated by tools/generate_v10_gate_golden.py from the canonical Python schema-10 gate; do not edit.",
              f"// Python {sys.version.split()[0]}, Unicode {unicodedata.unidata_version}. Catalogue IDs come from the "
              "contract", "// module loaded at runtime (PROGRAMS / OPTIONS), exactly as v10_gate.py reads them."]
    H = banner + ["#pragma once", "", "#include <cstddef>", "", "namespace washer { namespace v10 {", "",
                  "// Every string the schema-10 contract can carry (intents, catalogue programme / option IDs, enum values).",
                  "enum V10Symbol {"]
    H += [f"  kV10Sym_{s} = {i}," for i, s in enumerate(symbols)]
    H += [f"  kV10SymbolCount = {len(symbols)}", "};",
          f"static const std::size_t kV10ProgrammeCount = {len(c10.PROGRAMS)};",
          f"static const std::size_t kV10OptionCount = {len(c10.OPTIONS)};",
          f"static const std::size_t kV10IntentCount = {len(c10.INTENTS)};",
          f"static const std::size_t kV10AliasCount = {len(vg.PROGRAMME_ALIASES)};",
          f"static const std::size_t kV10GatePatternCount = {len(GATE_PATTERNS) + len(INLINE)};",
          "", "enum V10GatePattern {"]
    H += [f"  kV10Re_{n}," for n in GATE_PATTERNS + list(INLINE)]
    H += ["};", "", "} }  // namespace washer::v10", ""]
    path.with_name("v10_catalogue.hpp").write_text("\n".join(H), encoding="utf-8", newline="\n")
    L = banner + ["// Data tables: included by v10_tables.cpp only.", ""]
    L.append("static const char* const kV10SymbolNames[] = {")
    L += [f"  \"{s}\"," for s in symbols]
    L.append("};\n")

    def sym_array(name, items, ctype="std::uint16_t"):
        L.append(f"static const {ctype} {name}[] = {{")
        body = [f"kV10Sym_{x}" for x in items] or ["0"]
        for i in range(0, len(body), 4):
            L.append("  " + ", ".join(body[i:i + 4]) + ",")
        L.append("};")
        L.append(f"static const std::size_t {name}Count = {len(items)};")

    sym_array("kV10Programmes", c10.PROGRAMS)
    sym_array("kV10Options", c10.OPTIONS)
    sym_array("kV10Intents", c10.INTENTS)
    sym_array("kV10MotorIntents", vg.MOTOR_INTENTS)
    sym_array("kV10ParamIntents", vg.PARAM_INTENTS)
    sym_array("kV10QueryIntents", vg.QUERY_INTENTS)
    sym_array("kV10ForwardIntents", vg.FORWARD_INTENTS)
    heating = [p for p in sorted(vg.HEATING_PROGRAMMES) if p in sym_id]   # names outside the catalogue never match
    sym_array("kV10HeatingProgrammes", heating)
    sym_array("kV10InferableProgrammes", sorted(vg.INFERABLE_PROGRAMMES))
    L.append("")

    L.append("// contract ALLOWED values, in the contract's own field order (the order of its error messages)")
    L.append("static const V10AllowedValue kV10AllowedValues[] = {")
    spans, k = [], 0
    for f, vals in c10.ALLOWED.items():
        spans.append((f, k, len(vals)))
        for v in vals:
            L.append(f"  {value(v)},  // {f}")
            k += 1
    L.append("};")
    L.append("static const V10AllowedField kV10AllowedFields[] = {")
    L += [f"  {{{FIELDS.index(f)}, {a}, {n}}},  // {f}" for f, a, n in spans]
    L.append("};")
    L.append("static const std::uint8_t kV10SourceFields[][2] = {")
    L += [f"  {{{FIELDS.index(f)}, {FIELDS.index(s)}}},  // {f} / {s}" for f, s in c10.SOURCES.items()]
    L.append("};\n")

    prof = vg.DEFAULT_PROFILE
    assert list(prof["max_minutes"]) == ["wash_duration", "soak_duration", "dry_duration", "spin_duration",
                                         "delay_duration"]
    L.append("static const V10AllowedValue kV10DefaultTemperatures[] = {" +
             ", ".join(value(v) for v in prof["temperatures"]) + "};")
    L.append("static const V10AllowedValue kV10DefaultSpinSpeeds[] = {" +
             ", ".join(value(v) for v in prof["spin_speeds"]) + "};")
    L.append("static const int kV10DefaultMaxMinutes[] = {" +
             ", ".join(str(v) for v in prof["max_minutes"].values()) + "};  // wash, soak, dry, spin, delay")
    L.append(f"static const bool kV10DefaultAllowDeviceDefaultStart = {str(prof['allow_device_default_start']).lower()};")
    L.append(f"static const bool kV10DefaultAcceptRestrictionCaps = {str(prof['accept_restriction_caps']).lower()};")
    assert prof["programmes"] is None and prof["options"] is None
    assert prof["max_reject_prob_for_motor"] is None and prof["min_intent_confidence"] is None  # V10Profile defaults
    L.append("")

    L.append("// gate regexes: sources and flags of the compiled Python patterns")
    L.append("static const V10PatternSource kV10GatePatterns[] = {")
    for n in GATE_PATTERNS:
        rx = getattr(vg, n)
        L.append(f"  {{{c_string(rx.pattern)}, {flags_of(rx.flags)}}},  // {n}")
    for n, (pat, fl) in INLINE.items():
        L.append(f"  {{{c_string(pat)}, {flags_of(fl)}}},  // {n} (inline)")
    L.append("};")
    L.append("// _numbers_in(): NUMBER_WORDS patterns built as r'\\b' + word + r'\\b' (no flags) and their values")
    L.append("static const V10NumberWord kV10NumberWords[] = {")
    L += [f"  {{{c_string(chr(92) + 'b' + w + chr(92) + 'b')}, {v}}}," for w, v in vg.NUMBER_WORDS.items()]
    L.append("};")
    L.append("// per programme: _programme_names() pattern and the programme-context pattern, catalogue order")
    L.append("static const V10ProgrammePattern kV10ProgrammePatterns[] = {")
    for p in c10.PROGRAMS:
        L.append(f"  {{{c_string(gate.prog_re[p].pattern)},")
        L.append(f"   {c_string(gate.prog_ctx_re[p].pattern)}}},  // {p}")
    L.append("};")
    L.append("// _only_negated() patterns (re.I) and _negated_restriction(), per contract value of temperature / spin_speed")
    L.append("static const V10ValuePattern kV10ValuePatterns[] = {")
    for unit in VALUE_UNITS.values():
        assert 'r"' + unit + '"' in src_gate, "_only_negated unit pattern drifted"
    assert r'rx = re.compile(r"\b" + str(value) + r"\b" + unit, re.I)' in src_gate
    assert r'rx = re.compile(r"\b" + w + r"\b", re.I)' in src_gate
    for f in VALUE_FIELDS:
        for v in c10.ALLOWED[f]:
            if v is None:
                continue
            assert not isinstance(v, bool)
            if isinstance(v, int):
                pat = r"\b" + str(v) + r"\b" + VALUE_UNITS[f]
            else:
                w = vg.VALUE_WORDS.get((f, v))
                pat = None if w is None else r"\b" + w + r"\b"
            r = vg._negated_restriction(f, v)
            assert r is None or r in sym_id
            L.append(f"  {{{FIELDS.index(f)}, {value(v)}, {'nullptr' if pat is None else c_string(pat)}, "
                     f"{'kV10NoSymbol' if r is None else 'kV10Sym_' + r}}},  // {f}={v}")
    L.append("};")
    L.append("// PROGRAMME_ALIASES wrapped by _alias() (re.I)")
    L.append("static const V10AliasPattern kV10AliasPatterns[] = {")
    for w, p in vg.PROGRAMME_ALIASES.items():
        assert p in sym_id
        L.append(f"  {{{c_string(vg._alias(w).pattern)}, kV10Sym_{p}}},")
    L.append("};\n")

    L.append("// v10_rules.py")
    L.append(f"static const V10PatternSource kV10RulesSelfCorrection = {{{c_string(vr.SELF_CORRECTION.pattern)}, "
             f"{flags_of(vr.SELF_CORRECTION.flags)}}};")
    L.append("static const V10RulePattern kV10RulesStagePatterns[] = {")
    assert list(vr.STAGE_PATTERNS) == RULE_STAGE_FIELDS
    for f, pats in vr.STAGE_PATTERNS.items():
        for p in pats:
            L.append(f"  {{{FIELDS.index(f)}, {c_string(p)}, 1}},  // {f}")
    L.append("};")
    L.append("static const V10RulePattern kV10RulesDelayPatterns[] = {")
    for p, scale in vr.DELAY_PATTERNS:
        L.append(f"  {{{FIELDS.index('delay_duration')}, {c_string(p)}, {scale}}},")
    L.append("};")
    L.append("static const V10NumberWord kV10RulesNumberWords[] = {")
    L += [f"  {{{c_string(w)}, {v}}}," for w, v in vr.NUM_WORDS.items()]
    L.append("};\n")

    # Unicode classes used by Python's re (str patterns): \w = isalnum() or '_', \d = isdecimal(), \s = isspace()
    word = [cp for cp in range(0x80, 0x110000) if chr(cp).isalnum()]
    space = [cp for cp in range(0, 0x110000) if chr(cp).isspace()]
    zeros = []
    for cp in range(0, 0x110000):
        ch = chr(cp)
        if ch.isdecimal():
            z = cp - unicodedata.decimal(ch)
            if not zeros or zeros[-1] != z:
                zeros.append(z)
    for z in zeros:
        assert all(unicodedata.decimal(chr(z + d), -1) == d for d in range(10)), hex(z)
    assert sum(1 for cp in range(0x110000) if chr(cp).isdecimal()) == 10 * len(zeros)
    # lower(): the only non-ASCII code points whose lowercase contains ASCII
    lower_to_ascii = [cp for cp in range(0x80, 0x110000) if any(ord(c) < 0x80 for c in chr(cp).lower())]
    assert lower_to_ascii == [0x130, 0x212A], lower_to_ascii
    for name, rs in (("kV10UnicodeWordRanges", ranges(word)), ("kV10UnicodeSpaceRanges", ranges(space))):
        L.append(f"static const V10CodepointRange {name}[] = {{")
        items = [f"{{0x{a:X}, 0x{b:X}}}" for a, b in rs]
        for i in range(0, len(items), 6):
            L.append("  " + ", ".join(items[i:i + 6]) + ",")
        L.append("};")
    L.append("static const std::uint32_t kV10UnicodeDecimalZeros[] = {")
    items = [f"0x{z:X}" for z in zeros]
    for i in range(0, len(items), 8):
        L.append("  " + ", ".join(items[i:i + 8]) + ",")
    L.append("};")
    path.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")


# ----------------------------------------------------------------------------------------------------- cases
def cmd(intent, **kw):
    c = copy.deepcopy(c10.DEFAULTS)
    c.update(intent=intent, **kw)
    return vs.normalise_command(c10, c)


def raw(intent, **kw):
    c = copy.deepcopy(c10.DEFAULTS)
    c.update(intent=intent, **kw)
    return c


REJECT = {"reject": True}

# (id, text, command, device_state, profile overrides[, confidence]) -- the 20 unit-test scenarios of test_v10_gate.py, check by check
UNIT = [
    ("unit_reject_never_actuates", "activate the garage door", REJECT, None, None),
    ("unit_invalid_command_held", "stop", {**cmd("STOP"), "temperature": 40}, None, None),
    ("unit_stop_fail_safe", "stop the wash now", cmd("STOP"), None, None),
    ("unit_cancel_fail_safe", "cancel it", cmd("CANCEL"), None, None),
    ("unit_resume_needs_wording", "start it", cmd("RESUME"), None, None),
    ("unit_resume_paused_wash", "resume the paused wash", cmd("RESUME"), None, None),
    ("unit_resume_after_pause_noun", "please resume the washing after the pause", cmd("RESUME"), None, None),
    ("unit_resume_needs_paused_state", "resume the paused wash", cmd("RESUME"), "IDLE", None),
    ("unit_start_with_stop_word", "stop and then start a quick wash", cmd("START_CYCLE", program_concept="QUICK"), None, None),
    ("unit_start_new_cycle_running", "start a new quick cycle", cmd("START_NEW_CYCLE", program_concept="QUICK"), "RUNNING", None),
    ("unit_start_new_cycle_idle", "start a new quick cycle", cmd("START_NEW_CYCLE", program_concept="QUICK"), "IDLE", None),
    ("unit_heat_grounded_40", "cotton cycle at 40 degrees", cmd("START_CYCLE", program_concept="COTTON", temperature=40), None, None),
    ("unit_heat_ungrounded_60", "cotton cycle please", cmd("START_CYCLE", program_concept="COTTON", temperature=60), None, None),
    ("unit_heat_cold", "cotton cycle in cold water", cmd("START_CYCLE", program_concept="COTTON", temperature="COLD"), None, None),
    ("unit_heat_hot_wash_programme", "run the hot wash programme", cmd("START_CYCLE", program_concept="HOT_WASH"), None, None),
    ("unit_out_of_range_rpm", "spin at 300 rpm", cmd("SET_SPIN_SPEED", spin_speed=400), None, None),
    ("unit_out_of_range_degrees", "wash at 10 degrees", cmd("SET_TEMPERATURE", temperature=20), None, None),
    ("unit_function_name_number", "switch on the 360 degree water shower function", cmd("ENABLE_OPTION", options=["WATER_SHOWER_360"]), None, None),
    ("unit_select_wool", "select the wool programme", cmd("SELECT_PROGRAM", program_concept="WOOL"), None, None),
    ("unit_set_delay", "start in two hours", cmd("SET_DELAY", delay_duration=120), None, None),
    ("unit_set_heater_mode", "use steam heating", cmd("SET_HEATER_MODE", heater_mode="STEAM"), None, None),
    ("unit_query_status", "what is the status", cmd("QUERY_STATUS"), None, None),
    ("unit_underspecified_start", "start the washing machine", cmd("START_CYCLE"), None, None),
    ("unit_neg_not_hot_held", "Start a normal wash but do not use hot water", cmd("START_CYCLE", program_concept="NORMAL", temperature_constraint="NOT_HOT"), None, None),
    ("unit_neg_not_hot_caps", "Start a normal wash but do not use hot water", cmd("START_CYCLE", program_concept="NORMAL", temperature_constraint="NOT_HOT"), None, {"accept_restriction_caps": True}),
    ("unit_neg_not_cold_held", "wash on normal, do not use cold water", cmd("START_CYCLE", program_concept="NORMAL", temperature_constraint="NOT_COLD"), None, None),
    ("unit_deferred", "don't start washing yet; soak for 10 minutes and wait for my next instruction", cmd("START_CYCLE", soak=True, soak_duration=10), None, None),
    ("unit_two_programmes", "run the quick cycle on the jeans programme", cmd("START_CYCLE", program_concept="QUICK"), None, None),
    ("unit_alternatives_adv20", "Run heavy duty wash or maybe normal wash", cmd("START_CYCLE", program_concept="HEAVY"), None, None),
    ("unit_alternatives_adv21", "Wash my clothes on cotton or synthetic", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("unit_cold_and_hot", "use cold water and hot water", cmd("START_CYCLE", program_concept="NORMAL", temperature="COLD"), None, None),
    ("unit_select_only_my_cycle", "Just have My Cycle chosen with no wash running, spin it at twelve hundred rpm", cmd("START_CYCLE", program_concept="MY_CYCLE", spin_speed=1200), None, None),
    ("unit_revise_programme", "Please revise the programme, Self Clean becomes Stain Wash", cmd("START_CYCLE", program_concept="STAIN_WASH"), None, None),
    ("unit_hallucinated_programme", "I'm in a hurry, so use the fastest wash cycle you have.", cmd("START_CYCLE", program_concept="STRONGEST"), None, None),
    ("unit_inferred_quick", "I'd like these clothes done quickly", cmd("START_CYCLE", program_concept="QUICK"), None, None),
    ("unit_ultra_plus_alias", "run Ultra+ on this load", cmd("START_CYCLE", program_concept="ULTRA_PLUS"), None, None),
    ("unit_stage_grounding", "These clothes are really dirty, so wash them thoroughly at 60 degrees", cmd("START_CYCLE", program_concept="HEAVY", program_source="INFERRED", soak=True, temperature=60), None, None),
    ("unit_motor_requires_motor_intent", "change the temperature to 40 degrees", cmd("START_CYCLE", temperature=40), None, None),
    # test_negated_values_and_starts
    ("unit_neg_without_high_spin", "Wash my clothes on delicate without high spin", cmd("START_CYCLE", program_concept="DELICATE", spin_speed="HIGH"), None, None),
    ("unit_neg_not_60c", "Start normal wash, but do not use 60°C", cmd("START_CYCLE", program_concept="NORMAL", temperature=60), None, None),
    ("unit_neg_dont_run", "Don't run normal wash with 1000 RPM", cmd("START_CYCLE", program_concept="NORMAL", spin_speed=1000), None, None),
    ("unit_neg_correcting_duration", "I'm correcting the wash duration from 40 to 20 minutes", cmd("START_CYCLE", wash_duration=20), None, None),
    ("unit_neg_put_on_hold", "put the wash on hold until I resume it", cmd("RESUME"), None, None),
    ("unit_neg_end_current_wash", "end the current wash and start fresh", cmd("START_NEW_CYCLE"), None, None),
    ("unit_neg_positive_mention", "cotton cycle at 40 degrees, not cold", cmd("START_CYCLE", program_concept="COTTON", temperature=40), None, None),
    # test_questions_never_start
    ("unit_question_cope", "Can this programme cope with a woollen rug?", cmd("START_CYCLE", program_concept="WOOL"), None, None),
    ("unit_question_should_i", "Should I run wool for the rug?", cmd("START_CYCLE", program_concept="WOOL"), None, None),
    ("unit_question_polite_request", "Can you run the wool programme?", cmd("START_CYCLE", program_concept="WOOL"), None, None),
]

# Extra cases: one or more per gate stage / reason, profile variants, contract failures and text edge cases.
EXTRA = [
    # contract checks (every message the validator can produce on a 40-field command)
    ("contract_unknown_intent", "do it", raw("PAUSE"), None, None),
    ("contract_null_intent", "do it", raw(None), None, None),
    ("contract_unknown_intent_string", "do it", raw("DELETE_ALL"), None, None),
    ("contract_bad_programme_value", "cotton wash", {**cmd("START_CYCLE"), "program_concept": "TURBO", "program_source": "USER"}, None, None),
    ("contract_bool_for_int", "rinse it", {**cmd("SET_RINSE"), "rinse_count": True}, None, None),
    ("contract_int_for_string", "use program five", {**cmd("SELECT_PROGRAM"), "program_concept": 5, "program_source": "USER"}, None, None),
    ("contract_bad_source", "cotton wash", {**cmd("START_CYCLE", program_concept="COTTON"), "program_source": "MODEL"}, None, None),
    ("contract_inconsistent_source", "cotton wash", {**cmd("START_CYCLE", program_concept="COTTON"), "program_source": "UNSPECIFIED"}, None, None),
    ("contract_source_without_value", "start", {**cmd("START_CYCLE"), "temperature_source": "USER"}, None, None),
    ("contract_duration_out_of_range", "wash 2000 minutes", {**cmd("SET_WASH_DURATION", wash_duration=45), "wash_duration": 2000}, None, None),
    ("contract_duration_string", "wash 45 minutes", {**cmd("SET_WASH_DURATION", wash_duration=45), "wash_duration": "45"}, None, None),
    ("contract_soak_duration_without_soak", "soak 10 minutes", {**cmd("SET_SOAK"), "soak_duration": 10}, None, None),
    ("contract_dry_mode_without_dry", "swift dry", {**cmd("SET_DRY"), "dry_mode": "SWIFT_DRY", "dry_mode_source": "USER"}, None, None),
    ("contract_unknown_option", "enable turbo", {**cmd("ENABLE_OPTION"), "options": ["TURBO"]}, None, None),
    ("contract_duplicate_option", "enable steam", {**cmd("ENABLE_OPTION"), "options": ["STEAM", "STEAM"]}, None, None),
    ("contract_option_enabled_and_disabled", "steam on and off", {**cmd("ENABLE_OPTION"), "options": ["STEAM"], "disabled_options": ["STEAM"]}, None, None),
    ("contract_bad_constraint_key", "clean it well", {**cmd("START_CYCLE", program_concept="COTTON"), "constraints": {"speed_priority": "HIGH"}}, None, None),
    ("contract_bad_constraint_value", "clean it well", {**cmd("START_CYCLE", program_concept="COTTON"), "constraints": {"cleaning_priority": "LOW"}}, None, None),
    ("contract_value_and_constraint", "40 degrees not hot", {**cmd("START_CYCLE", temperature=40), "temperature_constraint": "NOT_HOT"}, None, None),
    ("contract_reload_with_settings", "reload", {**cmd("REQUEST_RELOAD"), "rinse_count": 2}, None, None),
    ("contract_set_delay_without_duration", "delay it", raw("SET_DELAY"), None, None),
    ("contract_set_spin_duration_without_duration", "spin longer", raw("SET_SPIN_DURATION"), None, None),
    ("contract_heater_mode_missing", "heater", raw("SET_HEATER_MODE"), None, None),
    ("contract_custom_mode_missing", "custom", raw("SET_CUSTOM_WASH_MODE"), None, None),
    ("contract_resume_with_settings", "resume at 40 degrees", {**cmd("RESUME"), "temperature": 40, "temperature_source": "USER"}, None, None),
    ("contract_start_new_cycle_proxy_ok", "start a new cotton cycle", cmd("START_NEW_CYCLE", program_concept="COTTON"), None, None),
    ("contract_constraints_valid", "clean it really well on cotton", cmd("START_CYCLE", program_concept="COTTON", constraints={"cleaning_priority": "HIGH", "time_priority": "HIGH"}), None, None),
    # control priority outranks every later stage
    ("stop_outranks_out_of_range", "Stop! The water is 95 degrees and spin 3000 rpm", cmd("STOP"), None, None),
    ("cancel_outranks_state", "cancel the wash", cmd("CANCEL"), "RUNNING", None),
    # RESUME
    ("resume_continue_wording", "continue where you left off", cmd("RESUME"), "PAUSED", None),
    ("resume_carry_on", "Carry on washing please", cmd("RESUME"), None, None),
    ("resume_with_stop_word", "resume, no wait, stop", cmd("RESUME"), None, None),
    # stop-word conflict / negation / noun use
    ("start_negated_stop", "start the cotton wash and don't stop until it's done", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("start_never_stop", "Run the cotton cycle, never pause", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("start_embedded_non_stop", "start a non-stop cotton wash", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("start_hyphen_stop", "start a cotton wash, no-stop mode", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("start_halt_word", "Start the cotton wash then HALT", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("start_abort_upper", "ABORT and start cotton", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("resume_from_pause_noun", "resume from pause", cmd("RESUME"), None, None),
    ("start_stopwatch_word", "start the cotton wash, use the stopwatch", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    # device state
    ("state_start_running_noop", "start the cotton wash", cmd("START_CYCLE", program_concept="COTTON"), "RUNNING", None),
    ("state_start_paused", "start the cotton wash", cmd("START_CYCLE", program_concept="COTTON"), "PAUSED", None),
    ("state_resume_running", "resume the wash", cmd("RESUME"), "running", None),
    ("state_new_cycle_paused", "start a new cotton wash", cmd("START_NEW_CYCLE", program_concept="COTTON"), "PAUSED", None),
    ("state_new_cycle_other", "start a new cotton wash", cmd("START_NEW_CYCLE", program_concept="COTTON"), "Finished", None),
    ("state_param_running", "set temperature to 40 degrees", cmd("SET_TEMPERATURE", temperature=40), "RUNNING", None),
    # device profile
    ("profile_programme_missing", "run the wool programme", cmd("START_CYCLE", program_concept="WOOL"), None, {"programmes": ["COTTON", "QUICK", "NORMAL"]}),
    ("profile_programme_present", "run the cotton programme", cmd("START_CYCLE", program_concept="COTTON"), None, {"programmes": ["COTTON", "QUICK", "NORMAL"]}),
    ("profile_option_missing", "enable steam", cmd("ENABLE_OPTION", options=["STEAM"]), None, {"options": ["EXTRA_RINSE", "CHILD_LOCK"]}),
    ("profile_disabled_option_missing", "disable child lock and steam", cmd("DISABLE_OPTION", disabled_options=["CHILD_LOCK", "STEAM"]), None, {"options": ["EXTRA_RINSE", "CHILD_LOCK"]}),
    ("profile_temperature_missing", "wash at 90 degrees", cmd("SET_TEMPERATURE", temperature=90), None, {"temperatures": ["COLD", "WARM", 20, 30, 40, 60]}),
    ("profile_temperature_word_missing", "wash it hot", cmd("SET_TEMPERATURE", temperature="HOT"), None, {"temperatures": ["COLD", "WARM", 20, 30, 40]}),
    ("profile_spin_missing", "spin at 1500 rpm", cmd("SET_SPIN_SPEED", spin_speed=1500), None, {"spin_speeds": ["LOW", "MEDIUM", "HIGH", 0, 400, 800, 1200]}),
    ("profile_spin_text_out_of_range", "spin at 1400 rpm", cmd("SET_SPIN_SPEED", spin_speed=1200), None, {"spin_speeds": ["LOW", "MEDIUM", "HIGH", 0, 400, 800, 1200]}),
    ("profile_wash_minutes", "wash for 300 minutes", cmd("SET_WASH_DURATION", wash_duration=300), None, None),
    ("profile_soak_minutes_small", "soak for 60 minutes", cmd("SET_SOAK", soak=True, soak_duration=60), None, {"max_minutes": {"wash_duration": 240, "soak_duration": 30, "dry_duration": 240, "spin_duration": 30, "delay_duration": 1440}}),
    ("profile_delay_minutes", "start in 1500 minutes", cmd("SET_DELAY", delay_duration=1440), None, {"max_minutes": {"wash_duration": 240, "soak_duration": 180, "dry_duration": 240, "spin_duration": 30, "delay_duration": 600}}),
    ("profile_spin_duration", "spin for 45 minutes", cmd("SET_SPIN_DURATION", spin_duration=45), None, None),
    ("profile_default_start_allowed", "start the washing machine", cmd("START_CYCLE"), None, {"allow_device_default_start": True}),
    ("profile_caps_not_high", "Start a normal wash, not a high spin", cmd("START_CYCLE", program_concept="NORMAL", spin_speed_constraint="NOT_HIGH"), None, {"accept_restriction_caps": True}),
    ("profile_caps_not_cold_still_held", "Start a normal wash, not cold", cmd("START_CYCLE", program_concept="NORMAL", temperature_constraint="NOT_COLD"), None, {"accept_restriction_caps": True}),
    ("text_rpm_negative", "spin at -400 rpm", cmd("SET_SPIN_SPEED", spin_speed=400), None, None),
    ("text_degrees_celsius", "wash at 95 degrees celsius", cmd("SET_TEMPERATURE", temperature=90), None, None),
    ("text_degrees_symbol", "wash cotton at 35°C", cmd("START_CYCLE", program_concept="COTTON", temperature=30), None, None),
    ("text_degrees_deg_c", "wash cotton at 50 deg c", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("text_sterilisation_90", "enable self sterilisation 90", cmd("ENABLE_OPTION", options=["SELF_STERILIZATION_90"]), None, None),
    ("text_huge_rpm", "spin at 123456789012345678901234567890 rpm", cmd("SET_SPIN_SPEED", spin_speed=1500), None, None),
    ("text_leading_zero_rpm", "spin at 0800 rpm", cmd("SET_SPIN_SPEED", spin_speed=800), None, None),
    # deferred / reversed stages
    ("defer_tell_you_when", "Load the cotton cycle, I'll tell you when to go", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("defer_not_yet", "cotton wash but not yet", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("defer_reversed_stages", "spin the clothes first and then wash them on cotton", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("defer_dry_then_soak", "dry them, after that soak", cmd("START_CYCLE", soak=True, dry=True), None, None),
    ("defer_param_intent_ignored", "don't start yet, set 40 degrees", cmd("SET_TEMPERATURE", temperature=40), None, None),
    ("no_start_select_only", "select cotton but don't start", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("no_start_leave_ready", "set up the cotton programme and leave it ready", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("no_start_keep_selected", "keep jeans and quick selected", cmd("START_CYCLE", program_concept="JEANS"), None, None),
    # programme conflicts / alternatives / self-correction
    ("prog_self_correction", "run the quick cycle, actually the cotton programme", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("prog_negated_programme", "not the quick cycle, use the cotton programme", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("prog_nested_strong_wash", "run the strong wash programme", cmd("START_CYCLE", program_concept="STRONG_WASH"), None, None),
    ("prog_option_drum_clean", "enable drum clean option and run the cotton cycle", cmd("START_CYCLE", program_concept="COTTON", options=["DRUM_CLEAN"]), None, None),
    ("prog_drum_clean_programme", "run the drum clean programme", cmd("START_CYCLE", program_concept="DRUM_CLEAN"), None, None),
    ("prog_rinse_and_spin", "run rinse and spin", cmd("START_CYCLE", program_concept="RINSE_SPIN"), None, None),
    ("prog_rinse_spin_slash", "start the Rinse/Spin programme", cmd("START_CYCLE", program_concept="RINSE_SPIN"), None, None),
    ("prog_eco_40_60", "run eco 40-60 please", cmd("START_CYCLE", program_concept="ECO_40_60", temperature=40), None, None),
    ("prog_called", "start the programme called wool", cmd("START_CYCLE", program_concept="WOOL"), None, None),
    ("prog_either_or", "either delicates or woollens, start it", cmd("START_CYCLE", program_concept="DELICATE"), None, None),
    ("prog_alt_same", "cotton or cotton, run it", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("prog_alt_twenty_c", "run 20°C or quick", cmd("START_CYCLE", program_concept="TWENTY_C"), None, None),
    ("prog_user_not_named", "start my usual wash", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("prog_inferred_ok", "these are delicate silks, wash gently", cmd("START_CYCLE", program_concept="GENTLE", program_source="INFERRED"), None, None),
    ("prog_inferred_not_allowed", "these are very dirty", cmd("START_CYCLE", program_concept="INTENSIVE", program_source="INFERRED"), None, None),
    # temperature conflict
    ("temp_cold_and_60", "wash cold at 60 degrees", cmd("START_CYCLE", program_concept="COTTON", temperature=60), None, None),
    ("temp_not_cold_but_hot", "not cold, make it hot", cmd("SET_TEMPERATURE", temperature="HOT"), None, None),
    ("temp_correction", "hot, actually cold water", cmd("SET_TEMPERATURE", temperature="COLD"), None, None),
    ("temp_20c_and_90c", "20c then 90c on cotton", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    # grounding
    ("ground_inferred_temperature", "cotton wash for sports gear", cmd("START_CYCLE", program_concept="COTTON", temperature=40, temperature_source="INFERRED"), None, None),
    ("ground_number_word", "cotton wash at forty degrees and twelve hundred rpm", cmd("START_CYCLE", program_concept="COTTON", temperature=40, spin_speed=1200), None, None),
    ("ground_hyphen_number_word", "cotton wash for forty-five minutes", cmd("START_CYCLE", program_concept="COTTON", wash_duration=45), None, None),
    ("ground_hours", "delay it by one hour", cmd("SET_DELAY", delay_duration=60), None, None),
    ("ground_hours_2", "delay it 2 hours", cmd("SET_DELAY", delay_duration=120), None, None),
    ("ground_hours_missing", "delay it a while", cmd("SET_DELAY", delay_duration=120), None, None),
    ("ground_rinse_twice", "cotton wash, rinse twice", cmd("START_CYCLE", program_concept="COTTON", rinse_count=2), None, None),
    ("ground_rinse_ungrounded", "cotton wash", cmd("START_CYCLE", program_concept="COTTON", rinse_count=3), None, None),
    ("ground_no_spin", "cotton wash with no spin", cmd("START_CYCLE", program_concept="COTTON", spin_speed=0), None, None),
    ("ground_zero_spin_ungrounded", "cotton wash", cmd("START_CYCLE", program_concept="COTTON", spin_speed=0), None, None),
    ("ground_spin_word_kept", "cotton wash at high spin", cmd("START_CYCLE", program_concept="COTTON", spin_speed="HIGH"), None, None),
    ("ground_soak_mentioned", "cotton wash with a pre-soak for 20 minutes", cmd("START_CYCLE", program_concept="COTTON", soak=True, soak_duration=20), None, None),
    ("ground_soak_ungrounded_duration", "cotton wash", cmd("START_CYCLE", program_concept="COTTON", soak=True, soak_duration=20), None, None),
    ("ground_dry_ungrounded", "cotton wash", cmd("START_CYCLE", program_concept="COTTON", dry=True, dry_duration=30, dry_mode="SWIFT_DRY", dry_mode_source="USER"), None, None),
    ("ground_dry_mentioned", "cotton wash then tumble dry for 30 minutes", cmd("START_CYCLE", program_concept="COTTON", dry=True, dry_duration=30), None, None),
    ("ground_dry_off_ungrounded", "cotton wash", cmd("START_CYCLE", program_concept="COTTON", dry=False), None, None),
    ("ground_heater_ungrounded", "cotton wash please", cmd("START_CYCLE", program_concept="COTTON", heater_mode="STEAM"), None, None),
    ("ground_heater_grounded", "cotton wash with steam", cmd("START_CYCLE", program_concept="COTTON", heater_mode="STEAM"), None, None),
    ("ground_heater_inferred_kept", "cotton wash please", cmd("START_CYCLE", program_concept="COTTON", heater_mode="WARM", heater_mode_source="INFERRED"), None, None),
    ("ground_spin_duration", "cotton wash with a 10 minute spin", cmd("START_CYCLE", program_concept="COTTON", spin_duration=10), None, None),
    ("ground_delay_param", "delay the cotton wash by 30 minutes", cmd("SET_DELAY", delay_duration=30), None, None),
    ("ground_set_delay_suppressed", "delay the wash", cmd("SET_DELAY", delay_duration=30), None, None),
    # restriction holds
    ("restrict_not_low_spin", "start cotton, spin not low", cmd("START_CYCLE", program_concept="COTTON", spin_speed_constraint="NOT_LOW"), None, None),
    ("restrict_param_not_hot_ok", "set temperature not hot", cmd("SET_TEMPERATURE", temperature_constraint="NOT_HOT"), None, None),
    ("restrict_value_suppressed_then_held", "start cotton, not hot", {**cmd("START_CYCLE", program_concept="COTTON"), "temperature_constraint": "NOT_HOT"}, None, None),
    # modification wording
    ("modify_change_spin", "change the spin speed to 800 rpm", cmd("START_CYCLE", spin_speed=800), None, None),
    ("modify_instead_of", "cotton instead of quick", cmd("SELECT_PROGRAM", program_concept="COTTON"), None, None),
    ("modify_with_cycle_start", "change the temperature to 40 degrees and start the wash", cmd("START_CYCLE", temperature=40), None, None),
    ("modify_make_it_just", "make it just 30 degrees", cmd("START_CYCLE", temperature=30), None, None),
    # dispatch
    ("dispatch_enable_option_missing", "enable the option", cmd("ENABLE_OPTION"), None, None),
    ("dispatch_disable_option", "turn off child lock", cmd("DISABLE_OPTION", disabled_options=["CHILD_LOCK"]), None, None),
    ("dispatch_query_remaining", "how long is left", cmd("QUERY_REMAINING_TIME"), None, None),
    ("dispatch_query_program", "which programme is on", cmd("QUERY_PROGRAM"), None, None),
    ("dispatch_save_favourite", "save this as my favourite", cmd("SAVE_FAVOURITE"), None, None),
    ("dispatch_request_reload", "reload the programmes", cmd("REQUEST_RELOAD"), None, None),
    ("dispatch_custom_mode", "set custom mode extra", cmd("SET_CUSTOM_WASH_MODE", custom_wash_mode="EXTRA"), None, None),
    ("dispatch_start_with_options_only", "start with extra rinse", cmd("START_CYCLE", options=["EXTRA_RINSE"]), None, None),
    ("dispatch_start_soak_only", "start with a soak", cmd("START_CYCLE", soak=True), None, None),
    ("dispatch_start_custom_mode", "start in max dry custom mode", cmd("START_CYCLE", custom_wash_mode="MAX_DRY"), None, None),
    ("dispatch_heat_warm", "cotton wash, warm water", cmd("START_CYCLE", program_concept="COTTON", temperature="WARM"), None, None),
    ("dispatch_heat_20", "cotton wash at 20 degrees", cmd("START_CYCLE", program_concept="COTTON", temperature=20), None, None),
    ("dispatch_heat_heater_mode", "cotton wash, warm it with the heater", cmd("START_CYCLE", program_concept="COTTON", heater_mode="WARM"), None, None),
    ("dispatch_heating_programme_inferred", "germ free please", cmd("START_CYCLE", program_concept="GERM_FREE", program_source="INFERRED"), None, None),
    ("dispatch_heating_programme_user_with_cold", "germ free programme in cold water", cmd("START_CYCLE", program_concept="GERM_FREE", temperature="COLD"), None, None),
    ("dispatch_resume_paused", "resume", cmd("RESUME"), "PAUSED", None),
    ("dispatch_new_cycle_no_state", "start a new wash on cotton", cmd("START_NEW_CYCLE", program_concept="COTTON"), None, None),
    ("dispatch_new_cycle_underspecified", "start a new wash", cmd("START_NEW_CYCLE"), None, None),
    # text edge cases: whitespace, Unicode classes and case folding
    ("text_empty", "", cmd("START_CYCLE"), None, None),
    ("text_strip_unicode_space", "   run the cotton programme 　\n", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("text_kelvin_k", "run the quicK cycle", cmd("START_CYCLE", program_concept="QUICK"), None, None),
    ("text_dotted_i", "QUİCK cycle", cmd("START_CYCLE", program_concept="QUICK"), None, None),
    ("text_long_s_stop", "ſtop and start cotton", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("text_devanagari_digits", "cotton wash at ४० degrees", cmd("START_CYCLE", program_concept="COTTON", temperature=40), None, None),
    ("text_accented_word_boundary", "cottoné cycle please", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("text_curly_apostrophe", "don’t start yet, cotton wash", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("text_newline_dollar", "run cotton, do not\n", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("text_superscript_digit", "cotton wash at 4² degrees", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    # stage 2b: model confidence (profile thresholds; off by default)
    ("conf_default_profile_ignores", "run the cotton programme", cmd("START_CYCLE", program_concept="COTTON"), None, None, {"p_intent": 0.1, "p_reject": 0.9}),
    ("conf_reject_margin", "run the cotton programme", cmd("START_CYCLE", program_concept="COTTON"), None, {"max_reject_prob_for_motor": 0.4}, {"p_intent": 0.55, "p_reject": 0.4}),
    ("conf_reject_below", "run the cotton programme", cmd("START_CYCLE", program_concept="COTTON"), None, {"max_reject_prob_for_motor": 0.4}, {"p_intent": 0.55, "p_reject": 0.39999}),
    ("conf_low_intent", "resume the paused wash", cmd("RESUME"), "PAUSED", {"min_intent_confidence": 0.6}, {"p_intent": 0.125, "p_reject": 0.01}),
    ("conf_low_intent_tie_even", "start a new quick cycle", cmd("START_NEW_CYCLE", program_concept="QUICK"), None, {"min_intent_confidence": 0.9}, {"p_intent": 0.375}),
    ("conf_low_intent_round_015", "start a new quick cycle", cmd("START_NEW_CYCLE", program_concept="QUICK"), None, {"min_intent_confidence": 0.9}, {"p_intent": 0.015}),
    ("conf_low_intent_round_0995", "start a new quick cycle", cmd("START_NEW_CYCLE", program_concept="QUICK"), None, {"min_intent_confidence": 1.5}, {"p_intent": 0.995}),
    ("conf_intent_ok", "start a new quick cycle", cmd("START_NEW_CYCLE", program_concept="QUICK"), None, {"min_intent_confidence": 0.6, "max_reject_prob_for_motor": 0.5}, {"p_intent": 0.6, "p_reject": 0.49}),
    ("conf_reject_checked_first", "run the cotton programme", cmd("START_CYCLE", program_concept="COTTON"), None, {"min_intent_confidence": 0.6, "max_reject_prob_for_motor": 0.5}, {"p_intent": 0.2, "p_reject": 0.5}),
    ("conf_missing_probabilities", "run the cotton programme", cmd("START_CYCLE", program_concept="COTTON"), None, {"min_intent_confidence": 0.6, "max_reject_prob_for_motor": 0.5}, {}),
    ("conf_only_reject_given", "run the cotton programme", cmd("START_CYCLE", program_concept="COTTON"), None, {"min_intent_confidence": 0.6, "max_reject_prob_for_motor": 0.5}, {"p_reject": 0.1}),
    ("conf_not_motor_intent", "set the temperature to 40 degrees", cmd("SET_TEMPERATURE", temperature=40), None, {"min_intent_confidence": 0.6}, {"p_intent": 0.1}),
    ("conf_stop_wins", "stop", cmd("STOP"), None, {"min_intent_confidence": 0.6}, {"p_intent": 0.1}),
    ("conf_reject_infinite", "run the cotton programme", cmd("START_CYCLE", program_concept="COTTON"), None, {"max_reject_prob_for_motor": 0.5}, {"p_reject": float("inf")}),
    ("conf_intent_negative_tiny", "run the cotton programme", cmd("START_CYCLE", program_concept="COTTON"), None, {"min_intent_confidence": 0.5}, {"p_intent": -0.001}),
    ("conf_intent_nan_not_held", "run the cotton programme", cmd("START_CYCLE", program_concept="COTTON"), None, {"min_intent_confidence": 0.5}, {"p_intent": float("nan")}),
    ("conf_before_resume_grounding", "start it", cmd("RESUME"), None, {"min_intent_confidence": 0.5}, {"p_intent": 0.3}),
    # stage 4: stop phrases, negated starts, new stop words
    ("phrase_terminate_the_cycle", "terminate the cycle and run quick", cmd("START_CYCLE", program_concept="QUICK"), None, None),
    ("phrase_kill_it", "kill it, then cotton wash", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("phrase_scrap_my", "scrap my plan, run the wool programme", cmd("START_CYCLE", program_concept="WOOL"), None, None),
    ("phrase_end_this", "End this", cmd("START_CYCLE"), None, None),
    ("phrase_put_it_on_hold", "put it on hold and resume later", cmd("RESUME"), "PAUSED", None),
    ("phrase_on_hold", "the wash is on hold, resume now", cmd("RESUME"), "PAUSED", None),
    ("phrase_hold_the_laundry", "hold the laundry and start the cotton wash", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("phrase_weekend_not_end", "run the cotton wash this weekend", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("phrase_not_for_setting", "end the wash", cmd("SET_TEMPERATURE", temperature="COLD"), None, None),
    ("phrase_unicode_word", "end the ĉycle and start cotton", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("negstart_do_not_start", "do not start the cotton wash", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("negstart_never_launch", "never launch a quick cycle", cmd("START_CYCLE", program_concept="QUICK"), None, None),
    ("negstart_no_need_to", "no need to wash on cotton", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("negstart_dont_begin", "dont begin the quick cycle", cmd("START_CYCLE", program_concept="QUICK"), None, None),
    ("negstart_with_defer", "don't start washing yet, wait for my next instruction", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("negstart_curly_apostrophe", "don\u2019t run a quick wash", cmd("START_CYCLE", program_concept="QUICK"), None, None),
    ("stopword_suspend", "suspend and then start a quick wash", cmd("START_CYCLE", program_concept="QUICK"), None, None),
    ("stopword_freeze", "FREEZE everything, run cotton", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("stopword_suspended_not_word", "the suspended load, run cotton", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    # stage 10: negated values never dispatched, restrictions kept
    ("negval_not_60_degrees", "cotton wash, not 60 degrees", cmd("START_CYCLE", program_concept="COTTON", temperature=60), None, None),
    ("negval_avoid_90c", "cotton wash and avoid 90c please", cmd("START_CYCLE", program_concept="COTTON", temperature=90), None, None),
    ("negval_not_20_deg", "cotton, never 20 deg", cmd("START_CYCLE", program_concept="COTTON", temperature=20), None, None),
    ("negval_not_30_no_restriction", "cotton wash, not 30 degrees", cmd("START_CYCLE", program_concept="COTTON", temperature=30), None, None),
    ("negval_not_cold", "cotton wash at 40 degrees, no cold water", cmd("START_CYCLE", program_concept="COTTON", temperature="COLD"), None, None),
    ("negval_not_hot_word", "skip hot water on the cotton cycle", cmd("START_CYCLE", program_concept="COTTON", temperature="HOT"), None, None),
    ("negval_warm_no_restriction", "cotton wash without warm water", cmd("START_CYCLE", program_concept="COTTON", temperature="WARM"), None, None),
    ("negval_without_1400_rpm", "cotton wash without 1400 rpm", cmd("START_CYCLE", program_concept="COTTON", spin_speed=1400), None, None),
    ("negval_not_400_revs", "cotton wash, do not use 400 revs", cmd("START_CYCLE", program_concept="COTTON", spin_speed=400), None, None),
    ("negval_not_600_spin", "cotton wash, not 600", cmd("START_CYCLE", program_concept="COTTON", spin_speed=600), None, None),
    ("negval_no_fast_spin", "cotton wash with no fast spin", cmd("START_CYCLE", program_concept="COTTON", spin_speed="HIGH"), None, None),
    ("negval_not_slow_spin", "cotton wash, not a slow spin", cmd("START_CYCLE", program_concept="COTTON", spin_speed="LOW"), None, None),
    ("negval_medium_no_restriction", "cotton wash, except medium spin", cmd("START_CYCLE", program_concept="COTTON", spin_speed="MEDIUM"), None, None),
    ("negval_value_with_constraint_invalid", "cotton wash, not 60 degrees", cmd("START_CYCLE", program_concept="COTTON", temperature=60, temperature_constraint="NOT_COLD"), None, None),
    ("negval_both_fields", "cotton wash without hot water and without high spin", cmd("START_CYCLE", program_concept="COTTON", temperature="HOT", spin_speed="HIGH"), None, None),
    ("negval_both_fields_caps", "cotton wash without hot water and without high spin", cmd("START_CYCLE", program_concept="COTTON", temperature="HOT", spin_speed="HIGH"), None, {"accept_restriction_caps": True}),
    ("negval_one_mention_positive", "not 60 degrees? actually yes, 60 degrees cotton", cmd("START_CYCLE", program_concept="COTTON", temperature=60), None, None),
    ("negval_negation_too_far", "do not add softener to this lovely load, then 60 degrees on cotton", cmd("START_CYCLE", program_concept="COTTON", temperature=60), None, None),
    ("negval_negation_window_40", "no " + "x" * 36 + " 60 degrees cotton", cmd("START_CYCLE", program_concept="COTTON", temperature=60), None, None),
    ("negval_negation_window_41", "no " + "x" * 37 + " 60 degrees cotton", cmd("START_CYCLE", program_concept="COTTON", temperature=60), None, None),
    ("negval_unicode_window", "no " + "\u00e9" * 36 + " 60 degrees cotton", cmd("START_CYCLE", program_concept="COTTON", temperature=60), None, None),
    ("negval_unicode_window_41", "no " + "\u00e9" * 37 + " 60 degrees cotton", cmd("START_CYCLE", program_concept="COTTON", temperature=60), None, None),
    ("negval_four_words_between", "not the very best old 60 degrees cotton", cmd("START_CYCLE", program_concept="COTTON", temperature=60), None, None),
    ("negval_three_words_between", "not the very best 60 degrees cotton", cmd("START_CYCLE", program_concept="COTTON", temperature=60), None, None),
    ("negval_not_mentioned", "cotton wash please", cmd("START_CYCLE", program_concept="COTTON", spin_speed="HIGH"), None, None),
    ("negval_function_name_number", "use the 360 degree water shower function, not 60 degrees", cmd("START_CYCLE", program_concept="COTTON", temperature=60, options=["WATER_SHOWER_360"]), None, None),
    ("negval_zero_spin", "cotton wash, not 0 rpm", cmd("START_CYCLE", program_concept="COTTON", spin_speed=0), None, None),
    ("negval_setting_update", "set the temperature, but not 60 degrees", cmd("SET_TEMPERATURE", temperature=60), None, None),
    ("negval_inferred_source", "cotton wash, no hot water", cmd("START_CYCLE", program_concept="COTTON", temperature="HOT", temperature_source="INFERRED"), None, None),
    ("negval_newline_before", "cotton wash, not\n60 degrees", cmd("START_CYCLE", program_concept="COTTON", temperature=60), None, None),
    ("negval_trailing_newline_window", "no\n60 degrees cotton", cmd("START_CYCLE", program_concept="COTTON", temperature=60), None, None),
    # stage 12 wording updates
    ("mod_fixing_selected_temperature", "fixing the selected temperature to 40 degrees", cmd("START_CYCLE", temperature=40), None, None),
    ("mod_correct_washing_time", "correct the washing time to 30 minutes", cmd("START_CYCLE", wash_duration=30), None, None),
    ("cyclestart_two_words", "change the temperature to 40 degrees and wash the dirty cotton clothes", cmd("START_CYCLE", program_concept="COTTON", temperature=40), None, None),
    ("cyclestart_three_words", "change the temperature to 40 degrees and wash the very dirty cotton clothes", cmd("START_CYCLE", program_concept="COTTON", temperature=40), None, None),
    ("cyclestart_hyphen_word", "change the temperature to 40 degrees, wash my kid-sized items", cmd("START_CYCLE", temperature=40), None, None),
    # stage 4: questions about the machine / the user's own action never start a cycle
    ("question_filler_hey", "hey, should I pause it and run wool?", cmd("START_CYCLE", program_concept="WOOL"), None, None),
    ("question_filler_um", "um could it run the cotton programme?", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("question_two_fillers", "ok so can I run cotton?", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("question_upper_case", "IS THERE A COTTON PROGRAMME?", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("question_trailing_space", "  does the cotton programme spin hard?   ", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("question_mark_not_last", "Can I? run cotton now", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("question_two_marks", "Can I run cotton? Is wool better?", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("question_no_mark", "Should I run the cotton programme", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("question_newline", "can we\nrun cotton?", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("question_trailing_newline", "will this wash my cotton shirts?\n", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("question_fullwidth_mark", "Can this programme cope with a woollen rug\uff1f", cmd("START_CYCLE", program_concept="WOOL"), None, None),
    ("question_word_prefix", "Cancel? no. Can I run cotton?", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("question_wh_word", "which programme should I use for my cotton shirts?", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("question_how_one", "how one runs a cotton wash?", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("question_please_run", "would you please run the cotton wash?", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("question_resume", "should I resume the paused wash?", cmd("RESUME"), "PAUSED", None),
    ("question_start_new", "can I start a new quick cycle?", cmd("START_NEW_CYCLE", program_concept="QUICK"), "IDLE", None),
    ("question_not_motor", "can I set the temperature to 40 degrees?", cmd("SET_TEMPERATURE", temperature=40), None, None),
    ("question_after_stop_phrase", "Should I end the wash and run cotton?", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("question_before_negated_start", "Should I not start the cotton wash?", cmd("START_CYCLE", program_concept="COTTON"), None, None),
    ("question_dont_start", "do I don't run cotton?", cmd("START_CYCLE", program_concept="COTTON"), None, None),
]

AUDIT_SUITES = ("audit_cases.json", "adversarial_cases_v2.json")
STATES = (None, "IDLE", "RUNNING", "PAUSED")


def audit_command(gold):
    c = copy.deepcopy(c10.DEFAULTS)
    c["intent"] = gold["intent"]
    for k in ("program_concept", "temperature", "spin_speed", "temperature_constraint", "spin_speed_constraint"):
        c[k] = gold.get(k)
    if c["spin_speed"] == "NO_SPIN":
        c["spin_speed"] = 0
    c["options"] = list(gold.get("options") or [])
    c["disabled_options"] = list(gold.get("disabled_options") or [])
    return vs.normalise_command(c10, c)


def audit_cases():
    out = []
    for suite in AUDIT_SUITES:
        cases = json.loads((AUDIT_DIR / suite).read_text(encoding="utf-8"))
        for i, case in enumerate(cases):
            tag = suite.split(".")[0]
            out.append((f"{tag}:{case['id']}:gold", case["utterance"], audit_command(case["gold"]), None, None))
            # a hallucinating model: a heated, fast cotton start regardless of the request
            halluc = cmd("START_CYCLE", program_concept="COTTON", temperature=60, spin_speed=1400, rinse_count=2)
            out.append((f"{tag}:{case['id']}:hallucinated", case["utterance"], halluc, STATES[i % 4], None))
    return out


def rules_cases():
    allowed_unit = {"soak_duration": {10, 15}, "wash_duration": {15}, "program_concept": set(c10.PROGRAMS),
                    "temperature": {30}, "spin_speed": set(), "dry_duration": set(), "delay_duration": set()}
    allowed_wide = {"soak_duration": {5, 10, 15, 20, 30}, "dry_duration": {10, 20, 30, 45, 60},
                    "wash_duration": {15, 30, 45, 60, 90}, "temperature": {20, 30, 40, 60, 90},
                    "spin_speed": {0, 400, 600, 800, 1000, 1200, 1400, 1500},
                    "delay_duration": {30, 60, 120, 180}, "program_concept": set(c10.PROGRAMS) - {"STRONG"}}
    cases = [
        ("rules_unit_soak_binding", "Start with a 10-minute soak, then run a 15 minute wash at 30 degrees",
         cmd("START_CYCLE", soak=True, soak_duration=15, wash_duration=15, temperature=30), allowed_unit, ("R1", "R2")),
        ("rules_unit_named_programme", "Run my shirts on the Wrinkle Free programme please",
         cmd("START_CYCLE", program_concept="GENTLE"), allowed_unit, ("R1", "R2")),
        ("rules_unit_option_not_programme", "enable drum clean option and wash",
         cmd("START_CYCLE", program_concept="HEAVY", options=["DRUM_CLEAN"]), allowed_unit, ("R1", "R2")),
        ("rules_unit_corrections_left_alone", "revise water temperature from 30 degrees to warm water",
         cmd("SET_TEMPERATURE", temperature="WARM"), allowed_unit, ("R1", "R2")),
        ("rules_reject_untouched", "open the garage", REJECT, allowed_wide, ("R1", "R2")),
        ("rules_stop_untouched", "stop at 40 degrees", cmd("STOP"), allowed_wide, ("R1", "R2")),
        ("rules_temperature_override", "cotton wash at forty degrees", cmd("START_CYCLE", program_concept="COTTON", temperature=60), allowed_wide, ("R1", "R2")),
        ("rules_temperature_clears_constraint", "set the temperature to 30°C", cmd("SET_TEMPERATURE", temperature_constraint="NOT_HOT"), allowed_wide, ("R1",)),
        ("rules_two_values_skipped", "wash at 30 degrees or 40 degrees", cmd("SET_TEMPERATURE", temperature=30), allowed_wide, ("R1", "R2")),
        ("rules_not_relevant", "the label says 40 degrees, run cotton", cmd("START_CYCLE", program_concept="COTTON"), allowed_wide, ("R1", "R2")),
        ("rules_value_not_allowed", "wash at 50 degrees", cmd("SET_TEMPERATURE", temperature=40), allowed_wide, ("R1", "R2")),
        ("rules_spin_words", "spin at twelve hundred rpm", cmd("SET_SPIN_SPEED", spin_speed=800), allowed_wide, ("R1", "R2")),
        ("rules_dry_turns_stage_on", "cotton wash and dry for 20 min", cmd("START_CYCLE", program_concept="COTTON", dry_duration=None), allowed_wide, ("R1",)),
        ("rules_dry_intent", "dry for 45 minutes", cmd("SET_DRY", dry=True), allowed_wide, ("R1",)),
        ("rules_dry_suffix", "a 30 minute dry please", cmd("SET_DRY", dry=True, dry_duration=60), allowed_wide, ("R1",)),
        ("rules_soak_suffix", "start a 20-minute soak", cmd("START_CYCLE", soak=True), allowed_wide, ("R1",)),
        ("rules_wash_duration", "wash for 45 minutes on cotton", cmd("START_CYCLE", program_concept="COTTON", wash_duration=30), allowed_wide, ("R1", "R2")),
        ("rules_wash_duration_of", "set the wash duration of 90 minutes", cmd("SET_WASH_DURATION", wash_duration=60), allowed_wide, ("R1",)),
        ("rules_delay_hours", "start in 2 hours", cmd("SET_DELAY", delay_duration=60), allowed_wide, ("R1",)),
        ("rules_delay_words", "begin after thirty minutes", cmd("SET_DELAY", delay_duration=60), allowed_wide, ("R1",)),
        ("rules_delay_two_values", "start in 2 hours or delay by 30 minutes", cmd("SET_DELAY", delay_duration=60), allowed_wide, ("R1",)),
        ("rules_r1_disabled", "cotton wash at forty degrees", cmd("START_CYCLE", program_concept="COTTON", temperature=60), allowed_wide, ("R2",)),
        ("rules_r2_named_programme", "run the wool programme now", cmd("START_CYCLE", program_concept="DELICATE"), allowed_wide, ("R1", "R2")),
        ("rules_r2_not_allowed", "run the strong programme", cmd("START_CYCLE", program_concept="NORMAL"), allowed_wide, ("R1", "R2")),
        ("rules_r2_two_programmes", "quick cycle or the jeans programme", cmd("START_CYCLE", program_concept="NORMAL"), allowed_wide, ("R1", "R2")),
        ("rules_r2_wrong_intent", "set the cotton programme temperature", cmd("SET_TEMPERATURE", temperature="WARM"), allowed_wide, ("R2",)),
        ("rules_r2_select", "select the wool programme", cmd("SELECT_PROGRAM", program_concept="DELICATE"), allowed_wide, ("R2",)),
        ("rules_self_correction", "change it to 40 degrees", cmd("SET_TEMPERATURE", temperature=30), allowed_wide, ("R1", "R2")),
        ("rules_devanagari_number", "wash at ४० degrees", cmd("SET_TEMPERATURE", temperature=30), allowed_wide, ("R1",)),
        ("rules_dotless_i_word", "spin at fıve hundred rpm, actually no", cmd("SET_SPIN_SPEED", spin_speed=400), allowed_wide, ("R1",)),
        ("rules_string_value", "cotton wash at 40 degrees", cmd("START_CYCLE", program_concept="COTTON", temperature="WARM"), allowed_wide, ("R1",)),
    ]
    for suite in AUDIT_SUITES:
        for case in json.loads((AUDIT_DIR / suite).read_text(encoding="utf-8")):
            cases.append((f"rules:{suite.split('.')[0]}:{case['id']}", case["utterance"], audit_command(case["gold"]),
                          allowed_wide, ("R1", "R2")))
    return cases


NORMALISE = [
    ("norm_sources_follow_values", raw("START_CYCLE", program_concept="COTTON", temperature=40)),
    ("norm_clears_dangling_source", raw("START_CYCLE", temperature_source="USER", spin_speed_source="INFERRED")),
    ("norm_keeps_inferred", raw("START_CYCLE", program_concept="GENTLE", program_source="INFERRED")),
    ("norm_null_source", {**raw("START_CYCLE", load_type="COTTON"), "load_type_source": None}),
    ("norm_duration_implies_stage", raw("START_CYCLE", soak_duration=10, dry_duration=20, dry=False)),
    ("norm_duration_stage_inferred_source", raw("START_CYCLE", soak_duration=10, soak_source="INFERRED")),
    ("norm_control_only_cleared", raw("STOP", temperature=40, options=["STEAM"])),
    ("norm_resume_cleared", raw("RESUME", program_concept="QUICK")),
    ("norm_option_overlap", raw("ENABLE_OPTION", options=["STEAM", "PREWASH"], disabled_options=["PREWASH", "CHILD_LOCK", "STEAM"])),
    ("norm_start_new_cycle", raw("START_NEW_CYCLE", program_concept="COTTON", constraints={"time_priority": "HIGH"})),
]


def delta(c):
    """Fixture form of a command: {"reject": true}, or the fields that differ from DEFAULTS under "_v10"."""
    if not isinstance(c, dict) or set(c) != set(FIELDS):
        return c
    return {"_v10": {k: v for k, v in c.items() if not (v == c10.DEFAULTS[k] and type(v) is type(c10.DEFAULTS[k]))}}


def compact_decision(d):
    return {**d, "dispatched_command": delta(d["dispatched_command"])}


def main():
    header = CORE / "v10_gate_tables.inc"
    emit_header(header)
    gate_default = vg.V10SafetyGate(c10)
    meta = {"version": 1,
            "canonical_source": "experiment_v10_1_bert_mini: v10_gate.V10SafetyGate, v10_rules.V10Rules, "
                                "v10_schema.normalise_command",
            "python": sys.version.split()[0], "unicode": unicodedata.unidata_version,
            "command_encoding": "{'reject': true} or {'_v10': fields that differ from 'defaults'}",
            "defaults": c10.DEFAULTS}
    gate_cases, rules_out, norm_out = [], [], []
    seen = set()
    for case in UNIT + EXTRA + audit_cases():
        cid, text, c, state, profile = case[:5]
        confidence = case[5] if len(case) > 5 else None
        assert cid not in seen, cid
        seen.add(cid)
        gate = gate_default if profile is None else vg.V10SafetyGate(c10, profile)
        d = gate.evaluate(text, copy.deepcopy(c), device_state=state, confidence=confidence)
        gate_cases.append({"id": cid, "text": text, "command": delta(c), "device_state": state,
                           "profile": profile or {},
                           **({} if confidence is None else {"confidence": confidence}),
                           "expected": compact_decision(d)})
    for cid, text, c, allowed, enable in rules_cases():
        rules = vr.V10Rules(c10, allowed, enable=enable, gate=gate_default)
        o, trace = rules.apply(text, copy.deepcopy(c))
        rules_out.append({"id": cid, "text": text, "command": delta(c), "enable": list(enable),
                          "allowed": {k: sorted(v) for k, v in allowed.items()},
                          "expected": {"command": delta(o), "trace": [list(t) for t in trace]}})
    for cid, c in NORMALISE:
        norm_out.append({"id": cid, "command": delta(c), "expected": delta(vs.normalise_command(c10, c))})
    target = CORE / "tests" / "fixtures" / "v10_gate_golden.json"
    dump = lambda o: json.dumps(o, ensure_ascii=False, separators=(",", ":"))  # noqa: E731
    body = [dump(meta)[:-1]]
    for key, rows in (("gate_cases", gate_cases), ("rules_cases", rules_out), ("normalise_cases", norm_out)):
        body.append(f',"{key}":[\n' + ",\n".join(dump(r) for r in rows) + "\n]")
    target.write_text("".join(body) + "}\n", encoding="utf-8", newline="\n")
    print(f"Wrote {header.name} and {len(gate_cases)} gate / {len(rules_out)} rules / {len(norm_out)} normalise "
          f"cases to {target}")


if __name__ == "__main__":
    main()
