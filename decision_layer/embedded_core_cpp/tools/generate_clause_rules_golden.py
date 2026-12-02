"""Generate shared clause-rule fixtures using the production Python rule stage."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
EXP = ROOT / "SLM/experiments/experiment_3d_6_revision"
sys.path.insert(0, str(EXP))
from inference_exp3d_6 import ClauseAwareRuleProcessor, DEFAULT_RULES_PATH, apply_clause_aware_rules

CASES = [
    ("affirmative_program", "Please run a quick wash."),
    ("negated_program", "Do not use a quick wash."),
    ("negation_resets_at_clause", "Do not choose a quick wash; run a drain cycle."),
    ("compound_program_temperature", "Use a gentle cycle, and set 40°C."),
    ("contradictory_programs_first_wins", "Quick wash, but use a drain cycle."),
    ("negated_number_then_positive_number", "Do not use 40°C; set 60°C."),
    ("negated_cold_positive_warm", "Don't use cold water; use warm water."),
    ("temperature_ceiling", "Never let the temperature go above 40°C."),
    ("temperature_and_spin_passthrough", "Set spin speed to 800 RPM and wash at 40°C."),
    ("punctuation_clause_boundary", "Avoid quick wash! Choose a drain-only program."),
    ("accented_and_cjk_context", "　Café delicates—wash gently; 温水? quick wash. "),
    ("option_conflict_passthrough", "Enable prewash, but do not use prewash; quick cycle."),
    ("repeated_option_mentions_passthrough", "Use prewash and no extra rinse, but enable extra rinse."),
    ("no_applicable_rules", "The fabric is clean, café-ready."),
    # 2026-12-01: an option verb before a program-that-is-also-an-option makes it an option mention.
    ("option_tub_clean_not_program", "Make it cotton wash. Add tub clean."),
    ("turn_on_drum_clean_not_program", "Turn on drum clean for this wash."),
    ("program_tub_clean", "Keep it on tub clean."),
    # 2026-12-01: a cleared temperature keeps provenance UNSPECIFIED (was None).
    ("negated_only_temperature_source_unspecified", "Don't use hot water."),
]

def main():
    processor = ClauseAwareRuleProcessor(DEFAULT_RULES_PATH)
    cases = []
    for case_id, text in CASES:
        raw = {
            "program_concept": "COTTON", "temperature": 30,
            "temperature_source": "USER", "temperature_constraint": None,
            "spin_speed": 600, "options": ["PREWASH"], "disabled_options": ["EXTRA_RINSE"],
        }
        adjusted, trace = apply_clause_aware_rules(text, raw, processor)
        cases.append({"id": case_id, "text": text, "raw_predictions": raw,
                      "expected": {"adjusted_predictions": adjusted, "rule_trace": trace}})
    output = {"version": 1, "canonical_source": "inference_exp3d_6.apply_clause_aware_rules + pinned program_rules_candidate_exp4b_3.json", "cases": cases}
    target = EXP / "embedded_core/tests/fixtures/clause_rules_golden.json"
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(cases)} Python-reference cases to {target}")

if __name__ == "__main__":
    main()
