"""Export a V10.x checkpoint to ONNX for ESP32 AI Studio (onnxruntime-web) and the ESP-DL path.

Inputs: input_ids, attention_mask (int64, [batch, seq]). Outputs: one logits tensor per head, named after the head
(scalar heads in spec order, then options, disabled_options, constraints). The v10 head spec (label vocabularies) and
the output order are stored in the ONNX metadata (keys "v10_spec", "v10_output_order", "v10_model"), so the file is
self-describing. A parity check against PyTorch runs on the hand-written real-wording sentences.
Usage: python export_onnx_v10.py <checkpoint.pt> <out.onnx> [--name V10.4]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_v10 import V10Model, MAX_LEN  # noqa: E402


class Wrapped(torch.nn.Module):
    def __init__(self, m, order):
        super().__init__()
        self.m, self.order = m, order

    def forward(self, input_ids, attention_mask):
        out = self.m(input_ids, attention_mask)
        return tuple(out[k] for k in self.order)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--name", default="V10")
    ap.add_argument("--tokenizer_dir", default=str(HERE.parent / "experiment_3d_4" / "tokenizer"))
    a = ap.parse_args()
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    spec = ck["spec"]
    model = V10Model(spec, dropout=0.0)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    order = list(spec["scalar_vocab"]) + list(spec["multilabel_vocab"])
    w = Wrapped(model, order).eval()
    ids = torch.ones(1, 16, dtype=torch.long)
    am = torch.ones(1, 16, dtype=torch.long)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(w, (ids, am), str(out), input_names=["input_ids", "attention_mask"], output_names=order,
                      dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                                    **{k: {0: "batch"} for k in order}}, opset_version=17, do_constant_folding=True,
                      dynamo=False)
    import onnx
    m = onnx.load(str(out))
    for k, v in (("v10_spec", json.dumps(spec)), ("v10_output_order", json.dumps(order)),
                 ("v10_model", json.dumps({"name": a.name, "epoch": ck.get("epoch"), "max_len": MAX_LEN,
                                           "source": Path(a.checkpoint).name}))):
        p = m.metadata_props.add()
        p.key, p.value = k, v
    onnx.save(m, str(out))
    # parity
    import onnxruntime as ort
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer_dir)
    rw = HERE.parent / "experiment_v10_2_realworld" / "realworld_v10_test.jsonl"
    texts = [json.loads(l)["input"] for l in open(rw, encoding="utf-8")]
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    worst, agree = 0.0, 0
    for t in texts:
        enc = tok([t], truncation=True, max_length=MAX_LEN, return_tensors="np")
        o = sess.run(None, {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)})
        with torch.no_grad():
            ref = w(torch.tensor(enc["input_ids"]), torch.tensor(enc["attention_mask"]))
        diff = max(float(np.abs(a_ - b_.numpy()).max()) for a_, b_ in zip(o, ref))
        worst = max(worst, diff)
        agree += all(int(np.argmax(a_)) == int(b_.argmax()) for a_, b_ in zip(o[:len(spec["scalar_vocab"])], ref))
    print(f"exported {out} ({out.stat().st_size / 1e6:.1f} MB); parity on {len(texts)} sentences: "
          f"max |diff| {worst:.2e}, identical argmax on all scalar heads {agree}/{len(texts)}")


if __name__ == "__main__":
    main()
