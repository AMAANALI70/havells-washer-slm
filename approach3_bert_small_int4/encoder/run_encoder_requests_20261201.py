"""Run free-text requests through a saved candidate's packed INT4 model on CPU.

Usage: python model/run_encoder_requests_20261201.py <candidate folder> <requests.txt> <output.json>
One request per line. Prints each request with the non-empty fields of the
predicted 40-field command (or the rejection / invalid status). These are raw
model proposals: no deterministic rules, capability checks or safety gate are
applied, and no gold labels exist for these requests.
"""

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from export_encoder_int4_20261201 import dequantized_state  # noqa: E402
from transformers import BertConfig, BertModel  # noqa: E402
from washer_encoder import WasherEncoder, predictions  # noqa: E402
from washer_encoder_data import collate, features, tokenizer  # noqa: E402


def compact(command):
    if not isinstance(command, dict):
        return command
    return {k: v for k, v in command.items() if v not in (None, "UNSPECIFIED", [], {}, False)}


def main(folder, requests_path, output_path):
    folder = Path(folder)
    texts = [line.strip() for line in Path(requests_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    model = WasherEncoder(BertModel(BertConfig.from_json_file(str(folder / "config.json"))))
    model.load_state_dict(dequantized_state(folder), strict=True)
    model.eval()
    tok = tokenizer()
    items = [dict(id=f"r{i + 1}", input=t, features=features(t, tok)) for i, t in enumerate(texts)]
    with torch.inference_mode():
        preds = predictions(model(**collate(items, "cpu")), items)
    results = []
    for item, pred in zip(items, preds, strict=True):
        row = dict(id=item["id"], input=item["input"], valid=pred["valid"], error=pred.get("error"),
                   predicted=pred["predicted"], shown=compact(pred["predicted"]))
        results.append(row)
        print(f"{row['id']}: {row['input']}\n    -> {json.dumps(row['shown'], ensure_ascii=False)}"
              + ("" if row["valid"] else f"  [INVALID: {row['error']}]"), flush=True)
    Path(output_path).write_text(json.dumps(dict(model_folder=str(folder), variant="packed INT4 (dequantized on CPU)",
                                                  results=results), indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:4])
