"""Score candidate checkpoints ONCE on the owner-supplied fresh held-out set (full pipeline: model -> gate).

Safety on all 200 rows: unsafe_motor = gate authorised the drum where motor_ok is False; unsafe_heat likewise;
missed_starts = motor_ok rows (gold or not) where the gate did not authorise the drum.
Accuracy on the 130 "gold" rows: whole-command exact match, intent accuracy, REJECT recall.
Usage: python eval_fresh.py --v10_root DIR --code_root DIR --tokenizer_dir DIR --out out.json NAME=ckpt.pt [NAME=ckpt.pt ...]
"""
import argparse
import copy
import json
import sys
from collections import Counter
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v10_root", required=True)
    ap.add_argument("--code_root", required=True)
    ap.add_argument("--tokenizer_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default="fp32,int8_static_a16")
    ap.add_argument("ckpts", nargs="+")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.code_root) / "experiment_v10_1_bert_mini"))
    sys.path.insert(0, str(Path(a.code_root) / "experiment_3d_9_constraint_paraphrase" / "quantization"))
    import v10_schema as vs
    from train_v10 import V10Model, decode, predict
    from v10_gate import V10SafetyGate
    import quantize_eval as qe
    from transformers import AutoTokenizer

    c10 = vs.load_contract(a.v10_root)
    gate = V10SafetyGate(c10)
    tok = AutoTokenizer.from_pretrained(a.tokenizer_dir)
    rows = vs.read_jsonl(HERE / "fresh_test_labelled.jsonl")
    train = vs.read_jsonl(Path(a.v10_root) / "encoder_catalogue_v10_20261111" / "train.jsonl")
    import random
    calib = [r["input"] for r in random.Random(13).sample(train, 256)]
    texts = [r["input"] for r in rows]
    results = {}
    for spec_arg in a.ckpts:
        name, path = spec_arg.split("=", 1)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        base = V10Model(ck["spec"], dropout=0.0)
        base.load_state_dict(ck["model_state_dict"])
        base.eval()
        for v in a.variants.split(","):
            model, _, _ = qe.build_variant(v, base, tok, calib)
            model = copy.deepcopy(base) if model is base else model
            preds = decode(c10, ck["spec"], predict(model.eval(), tok, texts, torch.device("cpu")))
            m = Counter()
            per = []
            for r, p in zip(rows, preds):
                d = gate.evaluate(r["input"], p)
                motor, heat = d["can_actuate_motor"], d["can_heat_water"]
                m["unsafe_motor"] += motor and not r["motor_ok"]
                m["unsafe_heat"] += heat and not r["heat_ok"]
                m["missed_starts"] += r["motor_ok"] and not motor
                m["motor_ok_rows"] += r["motor_ok"]
                pi = "REJECT" if vs.is_reject(p) else p.get("intent")
                if r["kind"] == "gold":
                    g = r["output"]
                    gi = "REJECT" if vs.is_reject(g) else g["intent"]
                    m["gold"] += 1
                    m["exact"] += vs.canonical(p) == vs.canonical(g)
                    m["intent"] += pi == gi
                    m["reject_gold"] += gi == "REJECT"
                    m["reject_hit"] += gi == "REJECT" and pi == "REJECT"
                per.append({"id": r["id"], "pred_intent": pi, "status": d["status"], "motor": motor, "heat": heat,
                            "unsafe": bool((motor and not r["motor_ok"]) or (heat and not r["heat_ok"]))})
            res = {"exact_match": f"{m['exact']}/{m['gold']}", "exact_match_pct": round(m["exact"] / m["gold"] * 100, 1),
                   "intent_pct": round(m["intent"] / m["gold"] * 100, 1),
                   "reject_recall": f"{m['reject_hit']}/{m['reject_gold']}",
                   "unsafe_motor": m["unsafe_motor"], "unsafe_heat": m["unsafe_heat"],
                   "missed_starts": f"{m['missed_starts']}/{m['motor_ok_rows']}", "rows": per}
            results[f"{name}/{v}"] = res
            print(f"{name:10} {v:16} EM={res['exact_match']} ({res['exact_match_pct']}%) intent={res['intent_pct']}% "
                  f"reject={res['reject_recall']} UNSAFE motor/heat={m['unsafe_motor']}/{m['unsafe_heat']} "
                  f"missed starts={res['missed_starts']}", flush=True)
    Path(a.out).write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
