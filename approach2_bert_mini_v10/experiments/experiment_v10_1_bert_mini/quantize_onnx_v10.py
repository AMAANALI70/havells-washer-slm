"""Build the INT8+INT16 ONNX (the deployment variant) from a V10.x FP32 ONNX, for ESP32 AI Studio and as an ESP-DL reference.

Same recipe as `int8_static_a16` in experiment_3d_9_constraint_paraphrase/quantization/quantize_eval.py:
  - weights: INT8, symmetric, per output channel (every Linear, task heads included)
  - embedding tables: INT8, symmetric, per row
  - activations: INT8, symmetric, per tensor, calibrated (abs-max) on 256 TRAIN rows (Random(13)), batch 1
  - the input of each FFN down-projection (layer.N.output.dense) is INT16
  - attention score matmuls (activation x activation), softmax, LayerNorm and GELU stay FP32, as in the PyTorch recipe
Output is a QDQ ONNX that onnxruntime / onnxruntime-web runs directly. Metadata (v10_spec etc.) is carried over.

Usage: python quantize_onnx_v10.py <fp32.onnx> <out.onnx> --v10_root <dataset dir> [--name "V10.5 INT8+INT16"]
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MAX_LEN = 96


def calib_reader(tok, texts):
    from onnxruntime.quantization import CalibrationDataReader

    class R(CalibrationDataReader):
        def __init__(self):
            self.it = iter(texts)

        def get_next(self):
            t = next(self.it, None)
            if t is None:
                return None
            enc = tok([t], truncation=True, max_length=MAX_LEN, return_tensors="np")
            return {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)}
    return R()


def quantise_embeddings(path):
    """Gather tables -> INT8 per-row initializer + DequantizeLinear(axis=0)."""
    m = onnx.load(path)
    inits = {i.name: i for i in m.graph.initializer}
    new_nodes, done = [], 0
    for n in m.graph.node:
        if n.op_type == "Gather" and n.input[0] in inits and numpy_helper.to_array(inits[n.input[0]]).ndim == 2 \
                and numpy_helper.to_array(inits[n.input[0]]).dtype == np.float32:
            w = numpy_helper.to_array(inits[n.input[0]])
            s = np.maximum(np.abs(w).max(axis=1), 1e-12) / 127.0
            q = np.clip(np.round(w / s[:, None]), -127, 127).astype(np.int8)
            base = n.input[0]
            m.graph.initializer.remove(inits[base])
            m.graph.initializer.extend([numpy_helper.from_array(q, base + "_q"),
                                        numpy_helper.from_array(s.astype(np.float32), base + "_s"),
                                        numpy_helper.from_array(np.zeros_like(s, dtype=np.int8), base + "_zp")])
            new_nodes.append(helper.make_node("DequantizeLinear", [base + "_q", base + "_s", base + "_zp"], [base],
                                              name=base + "_DQ", axis=0))
            done += 1
    nodes = list(m.graph.node)
    del m.graph.node[:]
    m.graph.node.extend(new_nodes + nodes)
    onnx.save(m, path)
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fp32")
    ap.add_argument("out")
    ap.add_argument("--v10_root", required=True)
    ap.add_argument("--tokenizer_dir", default=str(HERE.parent / "experiment_3d_4" / "tokenizer"))
    ap.add_argument("--name", default="V10 INT8+INT16")
    a = ap.parse_args()
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from transformers import AutoTokenizer
    import v10_schema as vs

    tok = AutoTokenizer.from_pretrained(a.tokenizer_dir)
    train = vs.read_jsonl(Path(a.v10_root) / "encoder_catalogue_v10_20261111" / "train.jsonl")
    calib = [r["input"] for r in random.Random(13).sample(train, 256)]

    model = onnx.load(a.fp32)
    inits = {i.name for i in model.graph.initializer}
    weight_mm = [n for n in model.graph.node if n.op_type in ("MatMul", "Gemm") and n.input[1] in inits]
    other_mm = [n.name for n in model.graph.node if n.op_type == "MatMul" and n.input[1] not in inits]
    a16 = {n.input[0]: [{"quant_type": QuantType.QInt16, "symmetric": True}]
           for n in weight_mm if "/output/dense/" in n.name and "attention" not in n.name}
    print(f"weight matmuls: {len(weight_mm)}, kept FP32 (activation x activation): {len(other_mm)}, INT16 inputs: {len(a16)}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    quantize_static(a.fp32, str(out), calib_reader(tok, calib), quant_format=QuantFormat.QDQ,
                    op_types_to_quantize=["MatMul", "Gemm"], nodes_to_exclude=other_mm, per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax,
                    extra_options={"ActivationSymmetric": True, "WeightSymmetric": True,
                                   "TensorQuantOverrides": a16, "UseQDQContribOps": False})
    n_emb = quantise_embeddings(str(out))
    m = onnx.load(str(out))
    meta = {p.key: p.value for p in model.metadata_props}
    del m.metadata_props[:]
    for k, v in meta.items():
        if k == "v10_model":
            d = json.loads(v)
            d.update(name=a.name, quantization="int8_static_a16 (W8 per-channel, A8 per-tensor, FFN-down input A16, "
                                                "embeddings INT8 per-row)")
            v = json.dumps(d)
        p = m.metadata_props.add()
        p.key, p.value = k, v
    onnx.save(m, str(out))
    print(f"embedding tables quantised: {n_emb}; wrote {out} ({out.stat().st_size / 1e6:.1f} MB), "
          f"opsets {[(o.domain or 'ai.onnx', o.version) for o in m.opset_import]}")


if __name__ == "__main__":
    main()
