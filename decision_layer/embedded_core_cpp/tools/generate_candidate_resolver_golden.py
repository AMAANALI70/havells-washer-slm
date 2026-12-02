"""Generate candidate resolver parity fixtures from the production Python pipeline stages."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
EXP = ROOT / "SLM/experiments/experiment_3d_6_revision"
sys.path.insert(0, str(EXP))
from inference_exp3d_6 import ClauseAwareRuleProcessor, DEFAULT_RULES_PATH, apply_clause_aware_rules
from intent_audit.candidate_intent_resolver import CandidateIntentResolver

CASES = [
    ("single_program_start", "Run the cotton cycle.", {"program_concept": "COTTON"}),
    ("pure_program_selection", "Select the quick wash program.", {"intent": "START_CYCLE", "program_concept": "QUICK"}),
    ("competing_programs", "Run a quick wash and a gentle cycle.", {"program_concept": "QUICK"}),
    ("program_self_correction", "Run a quick wash, actually run a drain cycle.", {"program_concept": "QUICK"}),
    ("compound_parameters_options", "Wash my jeans at 40°C with extra rinse.", {"program_concept": "JEANS", "options": ["EXTRA_RINSE"], "temperature": 30}),
    ("ungrounded_program_prediction", "Run a cotton cycle.", {"program_concept": "WOOL"}),
    ("affirmative_and_negated_options_grounding", "Enable prewash but do not use extra rinse.", {"intent": "ENABLE_OPTION", "options": ["EXTRA_RINSE", "PREWASH"], "disabled_options": ["SOAK"]}),
    ("ungrounded_options_removed", "Run the normal cycle.", {"program_concept": "NORMAL", "options": ["PREWASH", "STEAM"], "disabled_options": ["EXTRA_RINSE"]}),
    ("contradictory_temperatures", "Set wash temperature to 30°C and 40°C.", {"intent": "SET_TEMPERATURE", "temperature": 30}),
    ("negative_cold_positive_numeric", "Do not use cold water; set 40°C.", {"intent": "SET_TEMPERATURE", "temperature": None}),
    ("all_temperature_mentions_negated", "Do not use 60°C.", {"intent": "SET_TEMPERATURE", "temperature": 60}),
    ("qualitative_temperature_conflict", "Use cold water and hot water.", {"intent": "SET_TEMPERATURE", "temperature": "COLD"}),
    ("conjoined_shared_unit_temperatures", "Set temperature between 30 and 40 degrees.", {"intent": "SET_TEMPERATURE", "temperature": 30}),
    ("temperature_self_correction", "Set 30°C, actually set 40°C.", {"intent": "SET_TEMPERATURE", "temperature": 30}),
    ("implicit_wash_imperative", "Please wash it.", {"program_concept": None}),
    ("no_valid_cycle_candidate", "It feels warm today.", {"intent": "QUERY_STATUS", "program_concept": None, "temperature": None}),
    ("parameter_intent_protection", "Set the wash temperature to 40°C.", {"intent": "START_CYCLE", "program_concept": None, "temperature": 30}),
    ("option_toggle_without_start", "Please enable child lock.", {"intent": "START_CYCLE", "program_concept": None, "options": ["CHILD_LOCK"]}),
    ("negated_start_stops", "Do not run the normal wash.", {"intent": "START_CYCLE", "program_concept": "NORMAL"}),
    ("cancel_in_negated_start_context", "Cancel, do not start the wash.", {"intent": "START_CYCLE", "program_concept": None}),
    ("self_corrected_temperature_conflict", "Use 20°C, instead set 60°C.", {"intent": "SET_TEMPERATURE", "temperature": 20}),
    ("grounded_option_also_disabled", "Use extra rinse but do not use extra rinse.", {"options": ["EXTRA_RINSE"], "disabled_options": ["EXTRA_RINSE"]}),
    ("conflicting_spin_speeds_preserved", "Set spin speed to 800, then 1200 rpm.", {"spin_speed": 800}),
    ("temperature_range_boundary_values", "Use 20 to 90 degrees.", {"intent": "SET_TEMPERATURE", "temperature": 20}),
    ("unicode_adjacent_to_grounded_option", "Lave à 40°C 😊 with extra rinse.", {"options": ["EXTRA_RINSE"]}),
    ("unicode_whitespace_prefix", "\u00a0Please enable child lock.", {"intent": "START_CYCLE", "options": ["CHILD_LOCK"]}),
    # 2026-12-01 resolver accuracy fixes (phrase-level programs, option vocabulary, Rule B, alternatives).
    ("phrase_program_mild_cycle", "Run the wash. Choose mild cycle.", {"program_concept": "GENTLE"}),
    ("phrase_program_spin_dry", "Start a wash. Keep it on spin dry.", {"program_concept": "DRY"}),
    ("setting_words_are_not_programs", "Start a wash. Keep spin at fast spin. Use normal water level. Dry for 20 minutes.", {"program_concept": None}),
    ("load_type_is_not_a_program", "Start a wash. For cotton load. Make it 40 degrees.", {"program_concept": None, "temperature": 40}),
    ("confirm_word_keeps_model_program", "Wash my clothes on delicate.", {"program_concept": "DELICATE"}),
    ("garment_object_fills_program", "Wash my jeans at 30 degrees.", {"program_concept": None, "temperature": 30}),
    ("option_drum_clean_not_program", "Start a wash. Choose heavy wash. Add drum clean.", {"program_concept": "HEAVY", "options": ["DRUM_CLEAN"]}),
    ("program_drum_clean", "Start a wash. Keep it on tub clean.", {"program_concept": "DRUM_CLEAN"}),
    ("stain_treatment_option_grounded", "Start a wash. Add stain treatment.", {"options": ["STAIN_REMOVAL"]}),
    ("lock_the_controls_disabled", "Turn off lock the controls.", {"intent": "DISABLE_OPTION", "program_concept": None, "disabled_options": ["CHILD_LOCK"]}),
    ("wash_before_main_wash_option", "Add wash before the main wash.", {"intent": "ENABLE_OPTION", "program_concept": None, "options": ["PREWASH"]}),
    ("steam_option_grounded", "Start a wash. Add steam option.", {"options": ["STEAM"]}),
    ("alternative_programs_conflict", "Wash my clothes on cotton or synthetic.", {"program_concept": "SYNTHETIC"}),
    ("model_start_not_downgraded_by_choose", "Get the laundry going. Choose wool cycle.", {"intent": "START_CYCLE", "program_concept": "WOOL"}),
    ("selection_still_protected", "Choose the wool cycle.", {"intent": "SET_TEMPERATURE", "program_concept": "WOOL"}),
]

def main():
    clause_processor = ClauseAwareRuleProcessor(DEFAULT_RULES_PATH)
    resolver = CandidateIntentResolver()
    cases = []
    for case_id, text, overrides in CASES:
        raw = {
            "intent": "START_CYCLE", "program_concept": "COTTON", "temperature": 30,
            "temperature_source": "USER", "temperature_constraint": None, "spin_speed": 800,
            "options": [], "disabled_options": [], "constraints": {},
        }
        raw.update(overrides)
        adjusted, rule_trace = apply_clause_aware_rules(text, raw, clause_processor)
        result = resolver.resolve(text, raw, adjusted, rule_trace)
        cases.append({"id": case_id, "text": text, "raw_predictions": raw,
                      "adjusted_predictions": adjusted, "rule_trace": rule_trace,
                      "expected": result})
    fixture = {"version": 1, "canonical_source": "Experiment 3D.6 Python ClauseAwareRuleProcessor + CandidateIntentResolver", "cases": cases}
    target = EXP / "embedded_core/tests/fixtures/candidate_resolver_golden.json"
    target.write_text(json.dumps(fixture, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(cases)} Python-reference resolver cases to {target}")

if __name__ == "__main__": main()
