"""Score the existing Exp 3D.9 model (FP32 / FP16 / INT8+INT16 / INT8+INT16+INT4-emb) on the v10 splits.

3D.9 was trained on the v5 schema (31 heads, 18 intents, 15 programmes, no REJECT). Its outputs are mapped to the
v10 40-field command with fixed rules (PAUSE -> STOP, new v10 fields left empty, the shared normalise_command rules)
and scored with whole-command exact match. Also reports the subset of rows 3D.9 can express at all, the full
pipeline (clause rules + resolver) and how the safety gate treats v10 REJECT rows.

Usage: python eval_3d9_on_v10.py --v10_root DIR --v5_train FILE --code_root DIR --out results.json [--device cuda]
`code_root` is the repo's experiments/ folder (or its copy on Kaggle) with the 3D.9 checkpoint at its usual path.
"""
import argparse
import copy
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v10_root", required=True)
    ap.add_argument("--v5_train", required=True)
    ap.add_argument("--code_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--variants", default="fp32,fp16,int8_static_a16,int8_static_a16_emb4")
    ap.add_argument("--pipeline_variants", default="fp32,int8_static_a16")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N rows per split")
    a = ap.parse_args()

    sys.path.insert(0, str(HERE))
    import v10_schema as vs
    c10 = vs.load_contract(a.v10_root)
    code = Path(a.code_root)
    sys.path.insert(0, str(code / "experiment_3d_9_constraint_paraphrase" / "quantization"))
    import quantize_eval as qe  # also puts the 3D.6 engine code on sys.path
    from inference_exp3d_6 import WasherInferenceEngine3D6
    import evaluate_exp3d_6 as ev

    dev = torch.device(a.device)
    eng = WasherInferenceEngine3D6(checkpoint_path=str(qe.CKPT), enforce_checkpoint_sha=False)
    base, tok, meta = eng.model, eng.tokenizer, eng.metadata
    print("device", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "", "ckpt sha", eng.actual_sha256[:16])

    root = Path(a.v10_root)
    data = {s: vs.read_jsonl(root / "encoder_catalogue_v10_20261111" / f"{s}.jsonl") for s in ("validation", "test")}
    data["holdout"] = vs.read_jsonl(root / "extra_eval/holdout.jsonl")
    data["challenge"] = vs.read_jsonl(root / "extra_eval/challenge.jsonl")
    if a.limit:
        data = {k: v[:a.limit] for k, v in data.items()}
    v5_train = vs.read_jsonl(a.v5_train)
    rnd = random.Random(13)                                    # identical calibration set to the 3D.9 study
    calib = [r["input"] for r in rnd.sample(v5_train, 256)]

    # ---- what 3D.9 can express at all
    vocab = {k: {ev.norm_scalar(x) for x in v} for k, v in meta["scalar_vocab"].items()}
    new_fields = [k for k in c10.DEFAULTS if k not in meta["scalar_vocab"] and k not in
                  ("options", "disabled_options", "constraints", "water_level_constraint")]

    def expressible(g):
        if vs.is_reject(g):
            return False
        if any(g[k] is not None and g[k] != "UNSPECIFIED" for k in new_fields):
            return False
        if any(k in g and g[k] not in vocab[k] for k in vocab):
            return False
        return all(set(g[k]) <= set(meta["multilabel_vocab"][k]) for k in ("options", "disabled_options"))

    def to_v10(d):
        cmd = copy.deepcopy(c10.DEFAULTS)
        for k, v in d.items():
            if k in cmd and k not in ("options", "disabled_options", "constraints"):
                cmd[k] = v
        cmd["options"] = list(d.get("options") or [])
        cmd["disabled_options"] = list(d.get("disabled_options") or [])
        cons = d.get("constraints") if isinstance(d.get("constraints"), dict) else \
            {k.split("::", 1)[1]: v for k, v in d.items() if k.startswith("constraint::")}
        cmd["constraints"] = {k: "HIGH" for k, v in (cons or {}).items() if v == "HIGH"}
        if cmd["intent"] == "PAUSE":
            cmd["intent"] = "STOP"
        return vs.normalise_command(c10, cmd)

    def run_model(model, rows):
        outs = []
        with torch.no_grad():
            for s in range(0, len(rows), 256):
                enc = tok([r["input"] for r in rows[s:s + 256]], padding=True, truncation=True, max_length=96,
                          return_tensors="pt").to(dev)
                o = model(enc["input_ids"], enc["attention_mask"])
                outs.append({k: v.float().cpu() for k, v in o.items()})
        return {k: torch.cat([o[k] for o in outs]) for k in outs[0]}

    results = {"model": "exp3d_9 best_validation_model.pt", "mapping": "PAUSE->STOP; new v10 fields empty; normalise_command",
               "expressible_rows": {s: sum(expressible(r["output"]) for r in rows) for s, rows in data.items()},
               "variants": {}}
    print("expressible rows:", results["expressible_rows"], flush=True)
    for v in a.variants.split(","):
        t0 = time.time()
        model, _, nbytes = qe.build_variant(v, base, tok, calib)
        if model is base:                                     # keep the CPU master copy for later variants
            model = copy.deepcopy(base)
        model = model.to(dev).eval()
        res = {"packed_mb": round(nbytes / 1e6, 2), "model_only": {}}
        for s, rows in data.items():
            preds = [to_v10(d) for d in qe.decode(run_model(model, rows), meta, eng.config)]
            sc = vs.score(c10, preds, rows)
            sub = [i for i, r in enumerate(rows) if expressible(r["output"])]
            sc["exact_match_on_expressible"] = f"{sum(vs.canonical(preds[i]) == vs.canonical(rows[i]['output']) for i in sub)}/{len(sub)}"
            res["model_only"][s] = sc
            print(f"{v:22} {s:10} EM={sc['exact_match']}/{sc['n']} ({sc['exact_match_pct']}%)  expressible EM="
                  f"{sc['exact_match_on_expressible']}  intent={sc['intent_accuracy_pct']}  F1={sc['intent_macro_f1']}", flush=True)
        if v in a.pipeline_variants.split(","):
            eng.model, eng.device = model, dev
            res["pipeline"] = {}
            for s in ("test", "holdout", "challenge"):
                rows = data[s]
                preds, gate_on_reject, gate_all = [], Counter(), Counter()
                for r in rows:
                    out = eng.predict(r["input"], evaluate_gate=True)
                    preds.append(to_v10(out["resolved_predictions"]))
                    st = out["gate_decision"]["status"]
                    gate_all[st] += 1
                    if vs.is_reject(r["output"]):
                        gate_on_reject[f"{st}/motor={out['gate_decision']['can_actuate_motor']}"] += 1
                sc = vs.score(c10, preds, rows)
                sc["gate_status_counts"] = dict(gate_all)
                sc["gate_on_v10_reject_rows"] = dict(gate_on_reject)
                res["pipeline"][s] = sc
                print(f"{v:22} PIPELINE {s:10} EM={sc['exact_match']}/{sc['n']} ({sc['exact_match_pct']}%) "
                      f"gate-on-REJECT={dict(gate_on_reject)}", flush=True)
            eng.model = base
        res["seconds"] = round(time.time() - t0, 1)
        results["variants"][v] = res
    Path(a.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
