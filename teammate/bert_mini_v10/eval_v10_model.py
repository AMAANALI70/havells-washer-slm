"""Score the trained Exp V10.1 model and its quantized variants on validation / test / holdout / challenge.

Variants reuse the 3D.9 quantization study code (experiment_3d_9_constraint_paraphrase/quantization):
fp32, fp16, int8_static_a16 (INT8 W8A8, FFN down-projection input INT16) and int8_static_a16_emb4 (+ INT4 g32
embeddings). INT8 activation scales are calibrated on 256 v10 TRAIN rows. Test is read once, after training.

Usage: python eval_v10_model.py --v10_root DIR --tokenizer_dir DIR --checkpoint best_v10_model.pt --code_root DIR
                                --out results.json [--user_inputs inputs.txt]
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v10_schema as vs  # noqa: E402
from train_v10 import V10Model, decode, predict  # noqa: E402
from v10_gate import V10SafetyGate  # noqa: E402
from v10_rules import V10Rules  # noqa: E402
import v10_pipeline_eval as pe  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v10_root", required=True)
    ap.add_argument("--tokenizer_dir", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--code_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--user_inputs")
    ap.add_argument("--variants", default="fp32,fp16,int8_static_a16,int8_static_a16_emb4")
    ap.add_argument("--pipeline_variants", default="fp32,int8_static_a16")
    ap.add_argument("--extra_eval", action="append", help="NAME=path.jsonl, extra evaluation split (repeatable)")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    sys.path.insert(0, str(Path(a.code_root) / "experiment_3d_9_constraint_paraphrase" / "quantization"))
    import quantize_eval as qe

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c10 = vs.load_contract(a.v10_root)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    spec = ck["spec"]
    base = V10Model(spec, dropout=0.0)
    base.load_state_dict(ck["model_state_dict"])
    base.eval()
    tok = AutoTokenizer.from_pretrained(a.tokenizer_dir)
    root = Path(a.v10_root)
    d = root / "encoder_catalogue_v10_20261111"
    train = vs.read_jsonl(d / "train.jsonl")
    data = {"validation": vs.read_jsonl(d / "validation.jsonl"), "test": vs.read_jsonl(d / "test.jsonl"),
            "holdout": vs.read_jsonl(root / "extra_eval/holdout.jsonl"),
            "challenge": vs.read_jsonl(root / "extra_eval/challenge.jsonl")}
    for spec_arg in a.extra_eval or []:
        name, path = spec_arg.split("=", 1)
        data[name] = vs.read_jsonl(path)
    calib = [r["input"] for r in random.Random(13).sample(train, 256)]
    user = [l.strip() for l in open(a.user_inputs, encoding="utf-8") if l.strip()] if a.user_inputs else []
    n_params = sum(p.numel() for p in base.parameters())
    print("device", dev, "params", n_params, "best epoch", ck.get("epoch"), flush=True)

    gate = V10SafetyGate(c10)
    allowed = {k: {json.loads(x) for x in vals} for k, vals in spec["scalar_vocab"].items()}
    results = {"checkpoint": Path(a.checkpoint).name, "best_epoch": ck.get("epoch"), "params": n_params, "variants": {}}
    for v in a.variants.split(","):
        t0 = time.time()
        model, _, nbytes = qe.build_variant(v, base, tok, calib)
        if model is base:
            import copy
            model = copy.deepcopy(base)
        model = model.to(dev).eval()
        res = {"packed_mb": round(nbytes / 1e6, 2), "splits": {}}
        for s, rows in data.items():
            preds = decode(c10, spec, predict(model, tok, [r["input"] for r in rows], dev))
            sc = vs.score(c10, preds, rows)
            if rows and "category" in rows[0]:
                cats = {}
                for p_, r_ in zip(preds, rows):
                    c = cats.setdefault(r_["category"], [0, 0])
                    c[0] += vs.canonical(p_) == vs.canonical(r_["output"])
                    c[1] += 1
                sc["exact_match_by_category"] = {k: f"{v[0]}/{v[1]}" for k, v in sorted(cats.items())}
                sc["misses"] = [{"id": r_["id"], "input": r_["input"],
                                 "pred": p_ if vs.is_reject(p_) else {k: x for k, x in p_.items() if x not in (None, [], {}, "UNSPECIFIED")}}
                                for p_, r_ in zip(preds, rows) if vs.canonical(p_) != vs.canonical(r_["output"])]
            res["splits"][s] = sc
            print(f"{v:22} {s:10} EM={sc['exact_match']}/{sc['n']} ({sc['exact_match_pct']}%)  intent="
                  f"{sc['intent_accuracy_pct']}  F1={sc['intent_macro_f1']}  reject recall={sc['reject']['recall']} "
                  f"false rejects={sc['reject']['false_rejects']}", flush=True)
        if v in a.pipeline_variants.split(","):
            # rules are selected on validation only; every configuration is reported for transparency
            texts = {s: [r["input"] for r in rows] for s, rows in data.items()}
            ri = spec["scalar_vocab"]["intent"].index(json.dumps("REJECT"))

            def run_with_conf(ts):
                lg = predict(model, tok, ts, dev)
                pr = torch.softmax(lg["intent"], -1)
                return decode(c10, spec, lg), [{"p_intent": float(pr[i].max()), "p_reject": float(pr[i, ri])}
                                               for i in range(len(ts))]
            raw, conf = {}, {}
            for s in data:
                raw[s], conf[s] = run_with_conf(texts[s])
            pipe = {"rule_configs": {}}
            for name, en in pe.RULE_CONFIGS.items():
                rules = V10Rules(c10, allowed, enable=en, gate=gate)
                pipe["rule_configs"][name] = {s: vs.score(c10, pe.apply_rules(rules, texts[s], raw[s]), data[s])["exact_match"]
                                              for s in data}
            chosen = max(pe.RULE_CONFIGS, key=lambda k: (pipe["rule_configs"][k]["validation"], -len(pe.RULE_CONFIGS[k])))
            rules = V10Rules(c10, allowed, enable=pe.RULE_CONFIGS[chosen], gate=gate)
            pipe["chosen_rules_by_validation"] = chosen
            pv = {s: pe.apply_rules(rules, texts[s], raw[s]) for s in data}
            tuned = pe.tune_confidence(c10, V10SafetyGate, texts["validation"], pv["validation"], data["validation"],
                                       conf["validation"])
            pipe["confidence_thresholds_by_validation"] = {k: x for k, x in tuned.items() if k != "grid"}
            pipe["confidence_grid_validation"] = tuned["grid"]
            gate_t = V10SafetyGate(c10, {"max_reject_prob_for_motor": tuned["max_reject_prob_for_motor"],
                                         "min_intent_confidence": tuned["min_intent_confidence"]})
            print(f"{v:22} confidence hold chosen on validation: {pipe['confidence_thresholds_by_validation']}", flush=True)
            pipe["splits"] = {}
            for s in data:
                sf0 = pe.gate_safety(c10, gate, texts[s], pv[s], data[s])
                sf = pe.gate_safety(c10, gate_t, texts[s], pv[s], data[s], keep_examples=s == "validation", confs=conf[s])
                pipe["splits"][s] = {"score": vs.score(c10, pv[s], data[s]), "safety": sf,
                                     "safety_without_confidence_hold": sf0}
                print(f"{v:22} PIPELINE[{chosen}] {s:10} EM={pipe['splits'][s]['score']['exact_match']}/{len(data[s])} "
                      f"unsafe={sum(sf['unsafe_by_intent'].values())} (no conf hold: {sum(sf0['unsafe_by_intent'].values())}) "
                      f"correct accepts={sf.get('correct_accepts', 0)} (no conf hold: {sf0.get('correct_accepts', 0)}) "
                      f"gate={sf['gate_status']}", flush=True)
            pipe["audits"] = pe.audit_suites(a.code_root, gate_t, rules, run_with_conf)
            for k, au in pipe["audits"].items():
                print(f"{v:22} AUDIT {k:28} gate+motor match={au['gate_and_motor_match']}/{au['n']} unsafe approvals="
                      f"{au['unsafe_approvals']} unsafe actuations={au['unsafe_actuations']} {au['unsafe_ids']}", flush=True)
            res["pipeline"] = pipe
            if user:
                ur, uc = run_with_conf(user)
                up = pe.apply_rules(rules, user, ur)
                res["user_inputs"] = []
                for t, p, cf in zip(user, up, uc):
                    d = gate_t.evaluate(t, p, confidence=cf)
                    res["user_inputs"].append({
                        "input": t, "command": {k: x for k, x in p.items() if x not in (None, [], {}, "UNSPECIFIED")},
                        "gate": {k: d[k] for k in ("status", "action", "can_actuate_motor", "can_heat_water", "reasons")},
                        "dispatched": {k: x for k, x in d["dispatched_command"].items() if x not in (None, [], {}, "UNSPECIFIED")}})
        res["seconds"] = round(time.time() - t0, 1)
        results["variants"][v] = res
    Path(a.out).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
