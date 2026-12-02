"""Capacity screen r2: longer training plus post-training weight-quantization checks.

Same recipe as train_encoder_capacity_20261201.py (frozen v10 data, all 40 fields,
seed, batch 32, hard25 option loss, validation-selected checkpoint, test once)
with an explicit epoch count. After training, the selected checkpoint is
re-evaluated with simulated rowwise symmetric INT8 and INT4 weights for every
encoder Linear and Embedding matrix (biases, LayerNorm and the schema heads stay
FP32). This is host-side post-training quantization only: no QAT, no firmware.
Extra development sets (targeted holdout 114, wording challenge 140) are scored
for every variant; neither was used for training or selection.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TINY_VOCAB_SHA = "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"
EXTRA_SETS = {
    "holdout": ("data/encoder_catalogue_v10_corrections_20261111/holdout.jsonl",
                "a94415e21e77ffbd7d9cc833517233adae007299e572b6b6f1872b15c5ff07a2"),
    "challenge": ("data/encoder_catalogue_v10_intent_contrasts_20261113/challenge.jsonl",
                  "dc11f639afcd16aa886b7dfb1a98657753d70299ca3f1b857ad82dde12e64a85"),
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def substitute(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected exactly one occurrence of: {old!r}")
    return source.replace(old, new)


def emit(event, **details):
    print(json.dumps(dict(event=event, **details), allow_nan=False), flush=True)


def fake_quantize_(model, bits):
    import torch
    qmax = 2 ** (bits - 1) - 1
    count = 0
    with torch.no_grad():
        for module in model.encoder.modules():
            if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
                weight = module.weight
                scale = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / qmax
                weight.copy_((weight / scale).round().clamp(-qmax - 1, qmax) * scale)
                count += weight.numel()
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", required=True, type=Path)
    parser.add_argument("--backbone-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--encoder-lr", required=True, type=float)
    parser.add_argument("--epochs", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--skip-train", action="store_true", help="evaluation only, for local checks")
    args = parser.parse_args()

    backbone = args.backbone.resolve()
    if digest(backbone / "vocab.txt") != TINY_VOCAB_SHA:
        raise ValueError("Backbone vocabulary differs from the BERT-tiny vocabulary")
    files = {name: digest(backbone / name) for name in ("config.json", "vocab.txt", "pytorch_model.bin")}
    extra = {}
    for name, (relative, expected) in EXTRA_SETS.items():
        if digest(ROOT / relative) != expected:
            raise ValueError(f"Extra evaluation set checksum differs: {name}")
        extra[name] = ROOT / relative

    sys.path.insert(0, str(HERE))
    import torch
    from safetensors.torch import load_file
    import washer_encoder
    import washer_encoder_data
    from transformers import BertModel
    from needle_washer_data import read
    from train_washer_encoder_full import metrics
    from washer_encoder import predictions
    from washer_encoder_data import collate, prepared_rows, tokenizer

    original_manifest = washer_encoder_data.manifest

    def manifest(max_length=128):
        data = original_manifest(max_length)
        data.update(backbone=args.backbone_id, revision=args.revision, backbone_files=files,
                    tokenizer="bert-tiny vocabulary (identical SHA-256)",
                    loss="washer_encoder_hard25.gold_loss hard_fraction=0.25",
                    encoder_lr=args.encoder_lr, epochs=args.epochs)
        return data

    @classmethod
    def pretrained(cls):
        return cls(BertModel.from_pretrained(backbone, local_files_only=True))

    washer_encoder.WasherEncoder.pretrained = pretrained

    if not args.skip_train:
        source = (HERE / "train_encoder_catalogue.py").read_text(encoding="utf-8")
        source = substitute(source, "from washer_encoder import WasherEncoder, gold_loss, predictions",
                            "from washer_encoder import WasherEncoder, predictions\n"
                            "from washer_encoder_hard25 import gold_loss")
        source = substitute(source, "from washer_encoder_data import BACKBONE, collate, manifest, prepared_rows, tokenizer",
                            "from washer_encoder_data import collate, prepared_rows, tokenizer")
        source = substitute(source, "dict(params=model.encoder.parameters(), lr=3e-4)",
                            "dict(params=model.encoder.parameters(), lr=ENCODER_LR)")
        source = substitute(source, "EPOCHS = 3\n", "EPOCHS = EPOCHS_OVERRIDE\n")
        source = substitute(source, 'if __name__ == "__main__":', 'if False:')
        namespace = dict(__name__="capacity_trainer", __file__=str(HERE / "train_encoder_catalogue.py"),
                         BACKBONE=backbone, manifest=manifest, ENCODER_LR=args.encoder_lr,
                         EPOCHS_OVERRIDE=args.epochs)
        exec(compile(source, "train_encoder_catalogue.py[capacity-r2]", "exec"), namespace)
        namespace["train"](args.output)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = tokenizer()
    dataset = ROOT / "data/encoder_catalogue_v10_20261111"
    split_paths = dict(validation=dataset / "validation.jsonl", test=dataset / "test.jsonl", **extra)
    prepared = {name: prepared_rows(read(path), tok) for name, path in split_paths.items()}
    selected = load_file(str(args.output / "model.safetensors"))
    quantization = {}
    for label, bits in (("fp32", None), ("int8", 8), ("int4", 4)):
        model = washer_encoder.WasherEncoder.pretrained()
        model.load_state_dict(selected, strict=True)
        quantized = fake_quantize_(model, bits) if bits else 0
        model.to(device).eval()
        scores = {}
        for name, rows in prepared.items():
            results = []
            with torch.inference_mode():
                for offset in range(0, len(rows), 64):
                    batch = rows[offset:offset + 64]
                    for row, pred in zip(batch, predictions(model(**collate(batch, device)), batch), strict=True):
                        results.append(dict(id=row["id"], expected=row["output"], **pred))
            scores[name] = metrics(results)
            with (args.output / f"eval-{label}-{name}.jsonl").open("w", encoding="utf-8") as stream:
                for row in results:
                    stream.write(json.dumps(dict(id=row["id"], predicted=row["predicted"], valid=row["valid"]),
                                            ensure_ascii=False) + "\n")
        quantization[label] = dict(bits=bits, quantized_weights=quantized, scores=scores)
        emit("quantized_evaluation", backbone=args.backbone_id, variant=label,
             correct={name: f"{s['correct']}/{s['cases']}" for name, s in scores.items()},
             invalid={name: s["invalid"] for name, s in scores.items()})
    (args.output / "quantization.json").write_text(json.dumps(quantization, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
