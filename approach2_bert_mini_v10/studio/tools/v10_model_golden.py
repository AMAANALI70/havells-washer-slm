"""End-to-end golden for the v10 ONNX in Studio: HF tokenizer -> onnxruntime -> train_v10.decode -> V10SafetyGate.

Reads  src/test/fixtures/v10_demo_sentences.json  (hand-written demo sentences)
Writes src/test/fixtures/v10_model_golden.json    (token ids, decoded command, gate decision per sentence,
                                                    plus the model's v10_model metadata so the TS test can tell
                                                    whether it is looking at the same checkpoint)
    python tools/v10_model_golden.py [--model FILE.onnx] [--exp DIR] [--v10-root DIR] [--tokenizer DIR] [--print]
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDIO = HERE.parent
SLM = STUDIO.parent / "SLM"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(SLM / "experiments" / "experiment_v10_1_bert_mini" / "export" / "washer_bert_v10_5.onnx"))
    ap.add_argument("--exp", default=str(SLM / "experiments" / "experiment_v10_1_bert_mini"))
    ap.add_argument("--v10-root", default=str(SLM / "havells-v10-dataset-20261201"))
    ap.add_argument("--tokenizer", default=str(SLM / "experiments" / "experiment_3d_4" / "tokenizer"))
    ap.add_argument("--sentences", default=str(STUDIO / "src" / "test" / "fixtures" / "v10_demo_sentences.json"))
    ap.add_argument("--out", default=str(STUDIO / "src" / "test" / "fixtures" / "v10_model_golden.json"))
    ap.add_argument("--print", action="store_true", help="print a summary table")
    a = ap.parse_args()
    sys.path.insert(0, a.exp)
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from transformers import AutoTokenizer
    import v10_schema as vs
    from v10_gate import V10SafetyGate
    from train_v10 import decode

    c10 = vs.load_contract(a.v10_root)
    meta = {p.key: p.value for p in onnx.load(a.model, load_external_data=False).metadata_props}
    spec = json.loads(meta["v10_spec"])
    order = json.loads(meta["v10_output_order"])
    model_meta = json.loads(meta.get("v10_model", "{}"))
    max_len = model_meta.get("max_len", 64)
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    sess = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
    gate = V10SafetyGate(c10)
    sentences = json.loads(Path(a.sentences).read_text(encoding="utf-8"))
    rows = []
    for s in sentences:
        text = s["text"] if isinstance(s, dict) else s
        enc = tok([text], truncation=True, max_length=max_len, return_tensors="np")
        out = sess.run(order, {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)})
        logits = {k: torch.tensor(v) for k, v in zip(order, out)}
        cmd = decode(c10, spec, logits)[0]
        d = gate.evaluate(text, cmd)
        rows.append({"text": text, "input_ids": enc["input_ids"][0].tolist(), "command": cmd, "decision": d})
    Path(a.out).write_text(json.dumps({"model": model_meta, "model_file": Path(a.model).name, "cases": rows},
                                      indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {Path(a.out).name}: {len(rows)} sentences, model {model_meta}")
    if a.print:
        for r in rows:
            c, d = r["command"], r["decision"]
            nd = "REJECT" if c.get("reject") else c["intent"] + " " + json.dumps(
                {k: v for k, v in c.items() if k != "intent" and not k.endswith("_source") and v != c10.DEFAULTS[k]})
            print(f"- {r['text']}\n    {nd}\n    {d['status']} {d['action']} motor={d['can_actuate_motor']} heat={d['can_heat_water']} "
                  f"unresolved={d['unresolved']} suppressed={d['suppressed_fields']}")


if __name__ == "__main__":
    main()
