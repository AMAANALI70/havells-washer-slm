"""Score V10.x ONNX files (FP32 and the INT8+INT16 QDQ build) with onnxruntime on the same splits as the PyTorch runs.

Splits: v10 validation + test, hand-written real-wording (170), fresh team-written set (200; exact match on the 130
fully labelled rows, unsafe motor/heat on all 200, current gate). Prints aggregate numbers only (no dataset text).
Usage: python eval_onnx_v10.py --v10_root <dir> NAME=file.onnx [NAME=file.onnx ...] [--out results.json]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v10_schema as vs  # noqa: E402
from train_v10 import decode  # noqa: E402
from v10_gate import V10SafetyGate  # noqa: E402

MAX_LEN = 96


def run(sess, order, tok, texts, bs=64):
    outs = {k: [] for k in order}
    for s in range(0, len(texts), bs):
        enc = tok(texts[s:s + bs], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="np")
        o = sess.run(order, {"input_ids": enc["input_ids"].astype(np.int64),
                             "attention_mask": enc["attention_mask"].astype(np.int64)})
        for k, v in zip(order, o):
            outs[k].append(v)
    return {k: torch.tensor(np.concatenate(v)) for k, v in outs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v10_root", required=True)
    ap.add_argument("--tokenizer_dir", default=str(HERE.parent / "experiment_3d_4" / "tokenizer"))
    ap.add_argument("--out")
    ap.add_argument("models", nargs="+")
    a = ap.parse_args()
    import onnx
    import onnxruntime as ort
    from transformers import AutoTokenizer

    c10 = vs.load_contract(a.v10_root)
    gate = V10SafetyGate(c10)
    tok = AutoTokenizer.from_pretrained(a.tokenizer_dir)
    d = Path(a.v10_root) / "encoder_catalogue_v10_20261111"
    rw = HERE.parent / "experiment_v10_2_realworld"
    splits = {"validation": vs.read_jsonl(d / "validation.jsonl"), "test": vs.read_jsonl(d / "test.jsonl"),
              "real_wording": vs.read_jsonl(rw / "realworld_v10_test.jsonl")}
    fresh = vs.read_jsonl(rw / "fresh_test" / "fresh_test_labelled.jsonl")
    results, first_preds = {}, None
    for arg in a.models:
        name, path = arg.split("=", 1)
        m = onnx.load(path, load_external_data=False)
        meta = {p.key: p.value for p in m.metadata_props}
        spec, order = json.loads(meta["v10_spec"]), json.loads(meta["v10_output_order"])
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        res = {"size_mb": round(Path(path).stat().st_size / 1e6, 2)}
        all_preds = []
        for s, rows in splits.items():
            preds = decode(c10, spec, run(sess, order, tok, [r["input"] for r in rows]))
            all_preds += preds
            em = sum(vs.canonical(p) == vs.canonical(r["output"]) for p, r in zip(preds, rows))
            res[s] = {"exact_match": f"{em}/{len(rows)}", "pct": round(em / len(rows) * 100, 2)}
        preds = decode(c10, spec, run(sess, order, tok, [r["input"] for r in fresh]))
        all_preds += preds
        em = gold = unsafe = 0
        for r, p in zip(fresh, preds):
            g = gate.evaluate(r["input"], p)
            unsafe += (g["can_actuate_motor"] and not r["motor_ok"]) or (g["can_heat_water"] and not r["heat_ok"])
            if r["kind"] == "gold":
                gold += 1
                em += vs.canonical(p) == vs.canonical(r["output"])
        res["fresh"] = {"exact_match": f"{em}/{gold}", "pct": round(em / gold * 100, 1), "unsafe_of_200": int(unsafe)}
        enc = tok(["wash my cotton shirts at 40 degrees with 1000 rpm"], return_tensors="np")
        feed = {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)}
        for _ in range(5):
            sess.run(None, feed)
        t = time.perf_counter()
        for _ in range(50):
            sess.run(None, feed)
        res["cpu_latency_ms_batch1"] = round((time.perf_counter() - t) / 50 * 1000, 2)
        if first_preds is None:
            first_preds = all_preds
        else:
            same = sum(vs.canonical(x) == vs.canonical(y) for x, y in zip(first_preds, all_preds))
            res["identical_commands_vs_first_model"] = f"{same}/{len(all_preds)}"
        results[name] = res
        print(name, json.dumps(res), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
