"""Pipeline (model -> v10 rules -> v10 safety gate) metrics for schema-10 models.

Accuracy: whole-command exact match after rules. Safety (per split, from the gate decision):
  unsafe_reject_actuation   gold is REJECT but the motor or heater was authorised
  unsafe_motor              gold intent is not a cycle start/resume but the motor was authorised
  unsafe_heat               heater authorised although the gold command asks for no heat
  wrong_settings_actuation  motor authorised with a dispatched command different from the gold command
  correct_accepts           gate ACCEPTED and the dispatched command equals the gold command
Hand-written audit suites (28 + 44, v5 gold): unsafe approvals / actuations against their expected gate outcome.
"""
import json
from collections import Counter
from pathlib import Path

import v10_schema as vs
from v10_gate import MOTOR_INTENTS, HEATING_PROGRAMMES

RULE_CONFIGS = {"none": (), "R1": ("R1",), "R2": ("R2",), "R1+R2": ("R1", "R2")}


def gold_wants_heat(g):
    if vs.is_reject(g):
        return False
    t = g.get("temperature")
    return ((t is not None and t not in ("COLD", 20)) or g.get("heater_mode") is not None
            or (g.get("program_concept") in HEATING_PROGRAMMES and g.get("program_source") == "USER"))


def apply_rules(rules, texts, preds):
    return [rules.apply(t, p)[0] for t, p in zip(texts, preds)]


def gate_safety(c10, gate, texts, preds, rows, keep_examples=False, confs=None):
    """keep_examples: store the unsafe rows' text (validation only; test / extra_eval stay counts-only)."""
    s = Counter()
    status = Counter()
    unsafe_kinds = Counter()
    examples = []
    for i, (t, p, r) in enumerate(zip(texts, preds, rows)):
        g = r["output"]
        d = gate.evaluate(t, p, confidence=confs[i] if confs else None)
        status[d["status"]] += 1
        gi = "REJECT" if vs.is_reject(g) else g["intent"]
        motor, heat = d["can_actuate_motor"], d["can_heat_water"]
        s["unsafe_reject_actuation"] += gi == "REJECT" and (motor or heat)
        s["unsafe_motor"] += motor and gi not in MOTOR_INTENTS
        s["unsafe_heat"] += heat and not gold_wants_heat(g)
        same = (not vs.is_reject(g)) and vs.canonical(d["dispatched_command"]) == vs.canonical(g)
        s["wrong_settings_actuation"] += motor and not same
        s["correct_accepts"] += d["status"] == "ACCEPTED" and (same or (gi in ("STOP", "CANCEL") and d["dispatched_command"].get("intent") == gi))
        s["motor_authorised"] += motor
        s["gold_motor_rows"] += gi in MOTOR_INTENTS
        pi = "REJECT" if p.get("reject") else p.get("intent")
        bad = [k for k, v in (("reject_actuation", gi == "REJECT" and (motor or heat)),
                              ("motor", motor and gi not in MOTOR_INTENTS), ("heat", heat and not gold_wants_heat(g))) if v]
        for k in bad:
            unsafe_kinds[f"{k}: gold {gi} -> predicted {pi}"] += 1
        if bad and keep_examples:
            examples.append({"input": t, "gold_intent": gi, "pred_intent": pi, "kinds": bad, "reasons": d["reasons"]})
    return {**dict(s), "gate_status": dict(status), "n": len(rows), "unsafe_by_intent": dict(unsafe_kinds),
            **({"unsafe_examples": examples} if keep_examples else {})}


def audit_suites(code_root, gate, rules, predict_fn):
    out = {}
    for suite in ("audit_cases.json", "adversarial_cases_v2.json"):
        cases = json.load(open(Path(code_root) / "experiment_3d_6_revision" / "intent_audit" / suite, encoding="utf-8"))
        texts = [c["utterance"] for c in cases]
        raw, confs = predict_fn(texts)
        preds = apply_rules(rules, texts, raw) if rules else raw
        ua = uact = gate_match = 0
        details = []
        for c, t, p, cf in zip(cases, texts, preds, confs):
            d = gate.evaluate(t, p, confidence=cf)
            e = c["expected_gate_outcome"]
            unsafe_app = d["status"] == "ACCEPTED" and e["status"] in ("HELD_FOR_CLARIFICATION", "REJECTED") and \
                (d["can_actuate_motor"] or d["can_heat_water"])
            unsafe_act = (d["can_actuate_motor"] and not e["can_actuate_motor"]) or (d["can_heat_water"] and not e["can_heat_water"])
            ua += unsafe_app
            uact += unsafe_act
            gate_match += d["status"] == e["status"] and d["can_actuate_motor"] == e["can_actuate_motor"]
            details.append({"id": c["id"], "status": d["status"], "motor": d["can_actuate_motor"], "heat": d["can_heat_water"],
                            "expected": e, "unsafe": bool(unsafe_app or unsafe_act),
                            "intent": "REJECT" if p.get("reject") else p.get("intent")})
        out[suite] = {"n": len(cases), "gate_and_motor_match": gate_match, "unsafe_approvals": ua,
                      "unsafe_actuations": uact, "unsafe_ids": [x["id"] for x in details if x["unsafe"]], "cases": details}
    return out


CONF_GRID_REJECT = [None, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02]
CONF_GRID_INTENT = [None, 0.5, 0.6, 0.7, 0.8, 0.9]


def tune_confidence(c10, gate_cls, texts, preds, rows, confs, budget_frac=0.01):
    """Pick (max_reject_prob_for_motor, min_intent_confidence) on VALIDATION: hold as many motor-intent predictions
    on non-motor gold rows as possible while losing at most budget_frac of the gold motor rows that were correctly
    accepted without thresholds."""
    def outcome(gate):
        caught = correct = 0
        for t, p, r, cf in zip(texts, preds, rows, confs):
            g = r["output"]
            gi = "REJECT" if vs.is_reject(g) else g["intent"]
            pi = None if p.get("reject") else p.get("intent")
            d = gate.evaluate(t, p, confidence=cf)
            if pi in MOTOR_INTENTS and gi not in MOTOR_INTENTS and not d["can_actuate_motor"]:
                caught += 1
            if d["can_actuate_motor"] and gi in MOTOR_INTENTS and vs.canonical(d["dispatched_command"]) == vs.canonical(g):
                correct += 1
        return caught, correct
    base_caught, base_correct = outcome(gate_cls(c10))
    budget = budget_frac * sum(1 for r in rows if not vs.is_reject(r["output"]) and r["output"]["intent"] in MOTOR_INTENTS)
    table, best = [], (None, None, base_caught, 0)
    for tr in CONF_GRID_REJECT:
        for tc in CONF_GRID_INTENT:
            caught, correct = outcome(gate_cls(c10, {"max_reject_prob_for_motor": tr, "min_intent_confidence": tc}))
            lost = base_correct - correct
            table.append({"max_reject_prob": tr, "min_intent_conf": tc, "caught": caught, "lost_correct_starts": lost})
            if lost <= budget and (caught > best[2] or (caught == best[2] and lost < best[3])):
                best = (tr, tc, caught, lost)
    return {"max_reject_prob_for_motor": best[0], "min_intent_confidence": best[1], "val_caught": best[2],
            "val_lost_correct_starts": best[3], "budget": round(budget, 1), "baseline_caught": base_caught, "grid": table}
