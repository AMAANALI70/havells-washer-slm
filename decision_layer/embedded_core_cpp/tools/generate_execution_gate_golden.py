"""Create safety-gate fixtures from the canonical Python CandidateGateAdapter."""
import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP))
from intent_audit.candidate_intent_resolver import CandidateGateAdapter

BASE = {
    "intent": "START_CYCLE", "program_concept": "COTTON", "temperature": 20,
    "temperature_source": "USER", "temperature_constraint": None,
    "spin_speed": 800, "spin_speed_source": "USER", "spin_speed_constraint": None,
    "water_level": None, "wash_duration": None, "soak": None,
    "soak_duration": None, "options": [], "disabled_options": [],
    "constraints": {}, "unresolved_constraints": [],
}
CASES = [
    ("valid_cold_wash", "Start the cotton cycle at 20°C.", {"temperature": 20}, {"can_motor": True, "can_heat": True}),
    ("valid_heated_wash", "Start the cotton cycle at 40°C.", {"temperature": 40}, {}),
    ("missing_start_parameters", "Start the wash.", {"program_concept": None, "temperature": None, "spin_speed": None}, {}),
    ("contradictory_resolver_output", "Set wash temperature to 30°C and 40°C.", {"intent": "SET_TEMPERATURE", "temperature": None, "temperature_constraint": "contradictory_settings_detected", "unresolved_constraints": ["contradictory_temperatures:30/40"]}, {}),
    ("ambiguous_programs", "Run a quick wash and a gentle cycle.", {"intent": "START_CYCLE"}, {}),
    ("unsupported_temperature", "Start the cotton cycle at 90°C.", {"temperature": 40}, {}),
    ("unknown_intent", "Execute a turbo washer command.", {"intent": "DELETE_ALL"}, {}),
    ("unknown_fields_and_pc_permissions", "Start the cotton cycle at 40°C.", {"temperature": 40, "can_motor": False, "can_heat": False, "mystery_actuator": True}, {"can_motor": False, "can_heat": False}),
    ("unsupported_power_toggle", "Turn on the washing machine.", {}, {}),
    ("unsupported_delayed_resume", "Resume after 30 minutes.", {"intent": "RESUME"}, {}),
    ("unsupported_hardware_feature", "Turn on the washer light.", {}, {}),
    ("multistep_request", "First soak for 10 minutes and then wash.", {"soak": True, "soak_duration": 10}, {}),
    ("parameter_only_pc_auth_forgery", "Set temperature to 40°C without starting the wash.", {"intent": "SET_TEMPERATURE", "temperature": 40, "can_motor": True, "can_heat": True}, {}),
    ("disable_option_grounded", "Disable extra rinse.", {"intent": "DISABLE_OPTION", "options": [], "disabled_options": ["EXTRA_RINSE"]}, {}),
    ("disable_option_missing", "Disable an option.", {"intent": "DISABLE_OPTION", "options": [], "disabled_options": []}, {}),
    ("lexical_temperature_contradiction", "Start a wash at 20°C and 60°C.", {"temperature": None}, {}),
    ("negative_constraint_without_value", "Start normal wash, but do not use 60°C.", {"program_concept": "NORMAL", "temperature": None, "temperature_constraint": "NOT_HOT"}, {}),
    ("grounded_duration_and_provenance", "Start the cotton cycle for 45 minutes.", {"wash_duration": 45, "wash_duration_source": "USER"}, {}),
    ("ungrounded_duration_and_provenance", "Start the cotton cycle.", {"wash_duration": 45, "wash_duration_source": "USER"}, {}),
    ("ungrounded_water_level_and_provenance", "Start the cotton cycle.", {"water_level": "HIGH", "water_level_source": "USER"}, {}),
    ("grounded_water_level", "Start the cotton cycle with high water level.", {"water_level": "HIGH", "water_level_source": "USER"}, {}),
    ("standalone_soak", "Soak the clothes for 20 minutes.", {"intent": "SET_SOAK", "program_concept": None, "soak": True, "soak_duration": 20}, {}),
    ("stop", "Stop the washer.", {"intent": "STOP"}, {}),
    ("pause", "Pause the washer.", {"intent": "PAUSE"}, {}),
    ("resume", "Resume the cycle.", {"intent": "RESUME", "temperature": 20}, {}),
    ("cancel", "Cancel the cycle.", {"intent": "CANCEL"}, {}),
    ("parameter_out_of_range_spin", "Set spin speed to 1600 rpm.", {"intent": "SET_SPIN_SPEED"}, {}),
    # 2026-12-01 safety fixes: heater/underspecified use only grounded, dispatched values.
    ("hallucinated_temp_underspecified_start", "Start the cycle.", {"program_concept": None, "temperature": 60, "spin_speed": None}, {}),
    ("suppressed_temp_never_heats", "Start the cotton cycle.", {"temperature": 60, "temperature_source": None, "spin_speed": None, "spin_speed_source": None}, {}),
    ("resume_hallucinated_temp_no_heat", "Resume.", {"intent": "RESUME", "program_concept": None, "temperature": 60, "spin_speed": None}, {}),
    # dry/rinse fields are dispatched only when grounded.
    ("ungrounded_dry_rinse_suppressed", "Start the cotton cycle at 40°C.", {"temperature": 40, "rinse_count": 3, "dry": True, "dry_source": "USER", "dry_duration": 60}, {}),
    ("grounded_dry_rinse_dispatched", "Start the cotton cycle at 40°C with an extra rinse and dry for 30 minutes.", {"temperature": 40, "rinse_count": 2, "dry": True, "dry_source": "USER", "dry_duration": 30}, {}),
    ("dry_without_duration_mention", "Start the cotton cycle at 40°C and dry it.", {"temperature": 40, "dry": True, "dry_duration": 60}, {}),
    ("rejected_with_ungrounded_dry", "Start the cotton cycle at 90°C.", {"temperature": 40, "dry": True, "rinse_count": 2}, {}),
    # STOP/PAUSE/CANCEL outrank every other check.
    ("stop_outranks_out_of_bounds", "Stop! The water is 90 degrees.", {"intent": "STOP"}, {}),
    ("cancel_outranks_unsupported_feature", "Cancel, and turn on the washer light.", {"intent": "CANCEL"}, {}),
    ("pause_outranks_out_of_range_spin", "Pause the wash, spin at 1500 rpm.", {"intent": "PAUSE"}, {}),
    ("stop_outranks_program_conflict", "Stop the quick wash and the cotton wash.", {"intent": "STOP"}, {}),
    ("stop_outranks_multistep", "Stop and then drain the water.", {"intent": "STOP", "program_concept": None, "temperature": None, "spin_speed": None, "temperature_source": None, "spin_speed_source": None}, {}),
    ("stop_outranks_contradiction", "Stop, wash at 30 and 40 degrees.", {"intent": "STOP", "unresolved_constraints": ["contradictory_temperatures:30/40"]}, {}),
    ("start_with_explicit_stop_word", "Stop the wash.", {"intent": "START_CYCLE"}, {}),
    ("resume_with_explicit_cancel_word", "Please cancel it.", {"intent": "RESUME"}, {}),
    ("start_with_negated_stop_word", "Start the cotton cycle at 40°C and don't stop until done.", {"temperature": 40}, {}),
    ("start_with_embedded_stop_word", "Start a non-stop cotton wash at 40°C.", {"temperature": 40}, {}),
    # RESUME must be lexically grounded (it authorizes the motor).
    ("resume_without_resume_wording", "Start it.", {"intent": "RESUME", "program_concept": None, "temperature": None, "spin_speed": None}, {}),
    ("resume_with_continue_wording", "Continue the wash.", {"intent": "RESUME", "program_concept": None, "temperature": None, "spin_speed": None}, {}),
]
STATE_CASES = [
    ("pause_from_stopped", "Pause the washer.", {"intent": "PAUSE"}, "S", "cannot pause unless running"),
    ("resume_from_stopped", "Resume the cycle.", {"intent": "RESUME", "temperature": 20}, "S", "resume requires paused cycle"),
    ("start_while_running", "Start the cotton cycle at 40°C.", {"temperature": 40}, "R", "cycle already running"),
]

def main():
    adapter = CandidateGateAdapter()
    out = []
    for case_id, text, patch, extra in CASES:
        predictions = dict(BASE)
        predictions.update(patch)
        predictions.update({k: v for k, v in extra.items() if k.startswith("can_") or k == "mystery_actuator"})
        decision = adapter.adapt_and_validate(text, predictions, None).to_dict()
        out.append({"id": case_id, "text": text, "predictions": predictions,
                    "pc_permissions": {k: predictions[k] for k in ("can_motor", "can_heat") if k in predictions},
                    "expected": decision})
    for case_id, text, patch, state, reason in STATE_CASES:
        predictions = dict(BASE)
        predictions.update(patch)
        predictions["temperature_source"] = None
        predictions["spin_speed_source"] = None
        expected_stateful = {"status": "REJECTED", "action": "REQUEST_CLARIFICATION",
                             "can_actuate_motor": False, "can_heat_water": False,
                             "dispatched_payload": {"intent": predictions["intent"]},
                             "unresolved_constraints": [], "reasons": [reason]}
        decision = adapter.adapt_and_validate(text, predictions, None).to_dict()
        out.append({"id": case_id, "text": text, "predictions": predictions,
                    "cycle_state": state, "expected": decision,
                    "expected_stateful_cpp": expected_stateful})
    target = EXP / "embedded_core/tests/fixtures/execution_gate_golden.json"
    target.write_text(json.dumps({"version": 1, "canonical_source": "Python CandidateGateAdapter + FirmwareExecutionGate", "cases": out}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(out)} Python-reference gate cases to {target}")

if __name__ == "__main__":
    main()
