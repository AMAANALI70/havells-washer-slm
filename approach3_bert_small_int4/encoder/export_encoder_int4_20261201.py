"""Pack a structured-encoder checkpoint into rowwise signed INT4 and verify it.

Matches the host evaluation in train_encoder_capacity_r2_20261201.py: every
2-D encoder weight (Linear and Embedding matrices) is quantized per row with a
symmetric scale = max|w_row| / 7 and integers clamped to [-8, 7]; biases,
LayerNorm parameters and all schema heads stay FP32. Packing follows the
project convention: low nibble first, then high nibble, two's-complement
values in [-8, 7]; an odd row length is padded with one zero nibble.

Outputs (in the candidate folder):
  model-int4.safetensors  packed uint8 tensors "<name>.q4", FP32 "<name>.scale",
                          and FP32 copies of all non-quantized tensors
  int4-manifest.json      tensor table, convention, sizes and hashes
With --verify-split, the packed file is unpacked, loaded into the model on CPU
and scored against the frozen v10 labels for that split.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def quantize_rows(weight):
    scale = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 7
    q = (weight / scale).round().clamp(-8, 7).to(torch.int8)
    return q, scale.squeeze(1).float()


def pack(q):
    rows, cols = q.shape
    if cols % 2:
        q = torch.cat([q, torch.zeros(rows, 1, dtype=torch.int8)], dim=1)
    nib = (q.to(torch.int16) & 0xF).to(torch.uint8)
    return (nib[:, 0::2] | (nib[:, 1::2] << 4)).contiguous()


def unpack(packed, cols):
    low = (packed & 0xF).to(torch.int16)
    high = (packed >> 4).to(torch.int16)
    both = torch.stack([low, high], dim=2).reshape(packed.shape[0], -1)[:, :cols]
    return torch.where(both > 7, both - 16, both).to(torch.int8)


def quantized_names(state):
    return [k for k, v in state.items() if k.startswith("encoder.") and v.ndim == 2 and k.endswith(".weight")]


def export(folder):
    state = load_file(str(folder / "model.safetensors"))
    names = set(quantized_names(state))
    out, table = {}, {}
    for name, tensor in state.items():
        if name in names:
            q, scale = quantize_rows(tensor.float())
            packed = pack(q)
            if not torch.equal(unpack(packed, tensor.shape[1]), q):
                raise ValueError(f"Pack/unpack mismatch for {name}")
            out[name + ".q4"] = packed
            out[name + ".scale"] = scale
            table[name] = dict(kind="int4_rowwise", shape=list(tensor.shape), packed_bytes=packed.numel(),
                               scale_count=scale.numel())
        else:
            out[name] = tensor.float().contiguous()
            table[name] = dict(kind="fp32", shape=list(tensor.shape))
    target = folder / "model-int4.safetensors"
    save_file(out, str(target))
    weight_bytes = sum(v.numel() * v.element_size() for v in out.values())
    manifest = dict(
        source="model.safetensors", source_sha256=sha(folder / "model.safetensors"),
        packed="model-int4.safetensors", packed_sha256=sha(target), packed_file_bytes=target.stat().st_size,
        tensor_payload_bytes=weight_bytes,
        convention="rowwise symmetric signed INT4, scale=max|row|/7, q in [-8,7], low nibble first then high nibble, "
                   "odd row length padded with a zero nibble; scale FP32; non-encoder-matrix tensors FP32",
        quantized_tensors=len(names), fp32_tensors=len(state) - len(names),
        quantized_parameters=sum(state[n].numel() for n in names),
        total_parameters=sum(v.numel() for v in state.values()),
        tensors=table)
    (folder / "int4-manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def dequantized_state(folder):
    packed = load_file(str(folder / "model-int4.safetensors"))
    manifest = json.loads((folder / "int4-manifest.json").read_text(encoding="utf-8"))
    state = {}
    for name, info in manifest["tensors"].items():
        if info["kind"] == "int4_rowwise":
            q = unpack(packed[name + ".q4"], info["shape"][1]).float()
            state[name] = q * packed[name + ".scale"].unsqueeze(1)
        else:
            state[name] = packed[name]
    return state


def verify(folder, split):
    sys.path.insert(0, str(HERE))
    from transformers import BertConfig, BertModel
    from needle_washer_data import read
    from train_washer_encoder_full import metrics
    from washer_encoder import WasherEncoder, predictions
    from washer_encoder_data import collate, prepared_rows, tokenizer

    config = BertConfig.from_json_file(str(folder / "config.json"))
    model = WasherEncoder(BertModel(config))
    model.load_state_dict(dequantized_state(folder), strict=True)
    model.eval()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    tok = tokenizer()
    if split == "train-sample":
        import random
        source = read(ROOT / "data/encoder_catalogue_v10_20261111/train.jsonl")
        source = random.Random(20261201).sample(source, 4000)  # fixed sample for train-vs-heldout comparison
    else:
        source = read(ROOT / f"data/encoder_catalogue_v10_20261111/{split}.jsonl")
    rows = prepared_rows(source, tok)
    results = []
    with torch.inference_mode():
        for offset in range(0, len(rows), 64):
            batch = rows[offset:offset + 64]
            for row, pred in zip(batch, predictions(model(**collate(batch, "cpu")), batch), strict=True):
                results.append(dict(id=row["id"], expected=row["output"], **pred))
    score = metrics(results)
    saved = {json.loads(l)["id"]: json.loads(l)["predicted"]
             for l in (folder / f"eval-int4-{split}.jsonl").read_text(encoding="utf-8").splitlines()} \
        if (folder / f"eval-int4-{split}.jsonl").exists() else None
    agree = sum(saved[r["id"]] == r["predicted"] for r in results) if saved else None
    return dict(split=split, correct=score["correct"], cases=score["cases"], invalid=score["invalid"],
                matches_saved_kaggle_int4_predictions=agree)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--verify-split", choices=["validation", "test", "train-sample"], action="append")
    args = parser.parse_args()
    manifest = export(args.folder)
    print(json.dumps({k: manifest[k] for k in ("packed_sha256", "packed_file_bytes", "tensor_payload_bytes",
                                               "quantized_tensors", "quantized_parameters", "total_parameters")}), flush=True)
    for split in args.verify_split or []:
        result = verify(args.folder, split)
        (args.folder / f"int4-verification-{split}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
