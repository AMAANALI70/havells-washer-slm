# Evaluation (common to all approaches)

| Path | Contents |
| --- | --- |
| `fresh_team_set/` | 200 sentences written by the team, never used for training or tuning. `fresh_test_labelled.jsonl` has 130 gold-labelled rows (`kind: gold`) and "motor OK / heater OK" safety flags for all 200 (AMAANALI70). Use once per candidate. |
| `user_requests_30/` | 30 hand-written requests with draft labels (`status: clear` for 16, `ambiguous` for 14); labels pending review. |
| `scripts/evaluate_on_teammate_fresh_set_20261202.py` | Scores models on the fresh set through `decision_layer/python/v10_gate.py`: exact match, intent, rejection recall on the 130 gold rows; unsafe motor/heater and missed starts on all 200. |
| `scripts/evaluate_pipeline_with_gate_20261202.py` | Outcome counts per request after the gate: correct-and-accepted, correctly refused, wrong-but-stopped, wrong-but-accepted, right-but-held. |
| `results/fresh_set_all_models_with_predictions.json` | Fresh-set scores and per-request predictions for every model evaluated on 2026-12-02. |

Scoring rule everywhere: **whole-command exact match** on the 40-field v10 command (option lists compared as
sets), or the rejection. The scripts were run in the original working repositories; model paths at the top of
each script point to that layout.
