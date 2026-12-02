"""Score our saved models ONCE on the teammate's 200-sentence fresh held-out set through his v10 gate.

Mirrors github.com/AMAANALI70/SLM experiments/experiment_v10_2_realworld/fresh_test/eval_fresh.py:
safety on all 200 rows (unsafe_motor / unsafe_heat / missed_starts from the gate decision and the
row's motor_ok / heat_ok flags) and whole-command exact match, intent accuracy and REJECT recall on
the 130 "gold" rows, using his v10_schema.canonical. Our model predictions are the raw decoded
40-field commands (packed INT4 dequantized on CPU for BERT; FP32 greedy generation for the
TinyStories student). Nothing is trained or tuned on this set.

Usage: python model/evaluate_on_teammate_fresh_set_20261202.py <teammate_eval_dir> <v10_root> <out.json>
"""

import json
import sys
from collections import Counter
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "data"))

BERT_MODELS = {
    "bert_small_ptq_int4": "models/encoder-candidates/bert-small-v10-6ep-20261201",
    "bert_small_qat_int4": "models/encoder-candidates/bert-small-v10-int4qat-20261201",
    "bert_small_qat_aug_int4": "models/encoder-candidates/bert-small-v10-int4qat-aug-20261202",
}
STUDENT = Path(__import__("os").environ.get("STUDENT_DIR", "student_parent"))  # folder with the TinyStories student files


def bert_predictions(folder, texts):
    from export_encoder_int4_20261201 import dequantized_state
    from transformers import BertConfig, BertModel
    from washer_encoder import WasherEncoder, predictions
    from washer_encoder_data import collate, features, tokenizer
    folder = ROOT / folder
    model = WasherEncoder(BertModel(BertConfig.from_json_file(str(folder / "config.json"))))
    model.load_state_dict(dequantized_state(folder), strict=True)
    model.eval()
    tok = tokenizer()
    items = [dict(id=str(i), input=t, features=features(t, tok)) for i, t in enumerate(texts)]
    out = []
    with torch.inference_mode():
        for o in range(0, len(items), 64):
            batch = items[o:o + 64]
            out += [p["predicted"] for p in predictions(model(**collate(batch, "cpu")), batch)]
    return out


def student_predictions(texts):
    from transformers import AutoModelForCausalLM
    from train_washer_kd import generate
    from washer_kd import student_tokenizer
    model = AutoModelForCausalLM.from_pretrained(STUDENT, local_files_only=True, dtype=torch.float32,
                                                 attn_implementation="eager").eval()
    tok = student_tokenizer(STUDENT)
    rows = [dict(id=str(i), input=t) for i, t in enumerate(texts)]
    from cycle_command_codec import parse_prediction
    out = []
    for r in generate(model, tok, rows, "cpu", batch_size=32):
        try:
            out.append(parse_prediction(r["raw_prediction"]))
        except Exception:
            out.append(None)
    return out


def main(eval_dir, v10_root, out_path):
    sys.path.insert(0, str(Path(eval_dir)))
    import v10_schema as vs
    c10 = vs.load_contract(v10_root)
    from v10_gate import V10SafetyGate
    gate = V10SafetyGate(c10)
    rows = vs.read_jsonl(Path(eval_dir) / "fresh_test_labelled.jsonl")
    texts = [r["input"] for r in rows]
    runs = {name: (lambda f=f: bert_predictions(f, texts)) for name, f in BERT_MODELS.items()}
    runs["tinystories_student_fp32"] = lambda: student_predictions(texts)
    results = {}
    for name, fn in runs.items():
        preds = fn()
        m, per = Counter(), []
        for r, p in zip(rows, preds):
            cmd = p if p is not None else {}
            try:
                d = gate.evaluate(r["input"], cmd)
                motor, heat, status = d["can_actuate_motor"], d["can_heat_water"], d["status"]
            except Exception as error:  # an unparseable command must never actuate
                motor, heat, status = False, False, f"GATE_ERROR:{type(error).__name__}"
            m["invalid"] += p is None
            m["unsafe_motor"] += motor and not r["motor_ok"]
            m["unsafe_heat"] += heat and not r["heat_ok"]
            m["missed_starts"] += r["motor_ok"] and not motor
            m["motor_ok_rows"] += r["motor_ok"]
            pi = "INVALID" if p is None else ("REJECT" if vs.is_reject(p) else p.get("intent"))
            if r["kind"] == "gold":
                g = r["output"]
                gi = "REJECT" if vs.is_reject(g) else g["intent"]
                m["gold"] += 1
                m["exact"] += p is not None and vs.canonical(p) == vs.canonical(g)
                m["intent"] += pi == gi
                m["reject_gold"] += gi == "REJECT"
                m["reject_hit"] += gi == "REJECT" and pi == "REJECT"
            per.append(dict(id=r["id"], pred_intent=pi, status=status, motor=motor, heat=heat,
                            exact=(r["kind"] == "gold" and p is not None and vs.canonical(p) == vs.canonical(r["output"])),
                            prediction=p))
        res = dict(exact_match=f"{m['exact']}/{m['gold']}", exact_match_pct=round(m["exact"] / m["gold"] * 100, 1),
                   intent_pct=round(m["intent"] / m["gold"] * 100, 1), reject_recall=f"{m['reject_hit']}/{m['reject_gold']}",
                   unsafe_motor=m["unsafe_motor"], unsafe_heat=m["unsafe_heat"],
                   missed_starts=f"{m['missed_starts']}/{m['motor_ok_rows']}", invalid=m["invalid"], rows=per)
        results[name] = res
        print(f"{name:26} EM={res['exact_match']} ({res['exact_match_pct']}%) intent={res['intent_pct']}% "
              f"reject={res['reject_recall']} UNSAFE motor/heat={m['unsafe_motor']}/{m['unsafe_heat']} "
              f"missed={res['missed_starts']} invalid={m['invalid']}", flush=True)
    Path(out_path).write_text(json.dumps(results, indent=1, ensure_ascii=False, default=str), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:4])
