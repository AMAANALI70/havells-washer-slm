"""End-to-end (model -> teammate's V10SafetyGate) outcome metrics on our labelled sets.

Uses the saved per-request INT4 predictions of a candidate folder (eval-int4-<set>.jsonl) and the
gold commands. For every request the gate returns ACCEPTED / HELD_FOR_CLARIFICATION / REJECTED.
Outcome classes:
  correct_accepted : gold is a command, prediction exact, gate ACCEPTED
  correct_refused  : gold is a rejection and the gate REJECTED or HELD it
  wrong_but_stopped: prediction wrong, gate HELD or REJECTED it (safe failure)
  wrong_accepted   : prediction wrong but the gate ACCEPTED it (the dangerous class)
  right_but_held   : prediction exact but the gate HELD or REJECTED a valid command (over-cautious)
"end_to_end_correct" = correct_accepted + correct_refused.

Usage: python model/evaluate_pipeline_with_gate_20261202.py <teammate_eval_dir> <v10_root> <candidate_folder> <out.json>
"""

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETS = {
    "validation": "data/encoder_catalogue_v10_20261111/validation.jsonl",
    "test": "data/encoder_catalogue_v10_20261111/test.jsonl",
    "holdout": "data/encoder_catalogue_v10_corrections_20261111/holdout.jsonl",
    "challenge": "data/encoder_catalogue_v10_intent_contrasts_20261113/challenge.jsonl",
    "aug_val": "data/qwen_paraphrases_20261202/aug_val.jsonl",
    "user30_all": "logs/user-test-requests-20261201/draft-gold.jsonl",
}


def main(eval_dir, v10_root, folder, out_path):
    sys.path.insert(0, str(Path(eval_dir)))
    import v10_schema as vs
    c10 = vs.load_contract(v10_root)
    from v10_gate import V10SafetyGate
    gate = V10SafetyGate(c10)
    folder = Path(folder)
    report = {}
    for name, path in SETS.items():
        gold = [json.loads(l) for l in (ROOT / path).read_text(encoding="utf-8").splitlines() if l.strip()]
        preds = {json.loads(l)["id"]: json.loads(l)["predicted"]
                 for l in (folder / f"eval-int4-{name}.jsonl").read_text(encoding="utf-8").splitlines()}
        m = Counter()
        for row in gold:
            p, g = preds[row["id"]], row["output"]
            try:
                status = gate.evaluate(row["input"], p if p is not None else {})["status"]
            except Exception:
                status = "GATE_ERROR"
            exact = p is not None and vs.canonical(p) == vs.canonical(g)
            accepted = status == "ACCEPTED"
            m["cases"] += 1
            m["model_exact"] += exact
            m[status] += 1
            if vs.is_reject(g):
                m["correct_refused" if not accepted else "wrong_accepted"] += 1
            elif exact:
                m["correct_accepted" if accepted else "right_but_held"] += 1
            else:
                m["wrong_accepted" if accepted else "wrong_but_stopped"] += 1
        m["end_to_end_correct"] = m["correct_accepted"] + m["correct_refused"]
        report[name] = dict(m)
        print(f"{name:11} n={m['cases']:5} model_exact={m['model_exact']:5} end_to_end={m['end_to_end_correct']:5} "
              f"wrong_accepted={m['wrong_accepted']:4} wrong_but_stopped={m['wrong_but_stopped']:4} "
              f"right_but_held={m['right_but_held']:4}", flush=True)
    Path(out_path).write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:5])
