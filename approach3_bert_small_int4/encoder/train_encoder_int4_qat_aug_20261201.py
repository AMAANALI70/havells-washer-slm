"""INT4 QAT continuation on v10 TRAIN plus verified Qwen paraphrases (derived from train_encoder_int4_qat_20261201.py).

Augmented rows are split by source request: about 10% of source ids (and their paraphrases)
form an augmented-validation set that is never trained on; the rest are added to TRAIN.
The epoch is selected on INT4 correct count of (v10 validation + augmented validation).

Original description of the base recipe:

Parent: models/encoder-candidates/bert-small-v10-6ep-20261201 (Kaggle 376611337,
epoch 6, SHA-256 4f8ad6af...). Both arms start from the same parent weights,
use the same seed, TRAIN order, optimizer, schedule, hard25 loss and number of
updates on the frozen v10 TRAIN split. The only difference:

  --mode qat   forward/backward use rowwise symmetric INT4 weights for every
               2-D encoder matrix (straight-through estimator: gradients are
               applied to FP32 master weights); heads, biases, LayerNorm FP32.
  --mode fp32  ordinary FP32 continuation (control).

After every epoch the master weights are scored on v10 validation after INT4
fake quantization; the epoch with the most correct INT4 validation commands is
selected (FP32 validation recorded alongside). Test, the targeted holdout and
the wording challenge are scored once for the selected checkpoint at FP32,
INT8 and INT4. Quantization matches export_encoder_int4_20261201.py.
"""

import argparse
import copy
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATASET_SHA = "2748f9935744db391bc465113a31dd3d40997d02a3dee52e30eb88d8f3fa2562"
EXTRA_SETS = {
    "holdout": ("data/encoder_catalogue_v10_corrections_20261111/holdout.jsonl",
                "a94415e21e77ffbd7d9cc833517233adae007299e572b6b6f1872b15c5ff07a2"),
    "challenge": ("data/encoder_catalogue_v10_intent_contrasts_20261113/challenge.jsonl",
                  "dc11f639afcd16aa886b7dfb1a98657753d70299ca3f1b857ad82dde12e64a85"),
}
SEED = 20261201
BATCH_SIZE = 32


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def emit(event, **details):
    print(json.dumps(dict(event=event, **details), allow_nan=False), flush=True)


def quant_targets(model):
    return [m for m in model.encoder.modules() if isinstance(m, (torch.nn.Linear, torch.nn.Embedding))]


def fake_quant(weight, bits):
    qmax = 2 ** (bits - 1) - 1
    scale = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / qmax
    return (weight / scale).round().clamp(-qmax - 1, qmax) * scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path, help="folder with model.safetensors and config.json")
    parser.add_argument("--mode", required=True, choices=["qat", "fp32"])
    parser.add_argument("--epochs", required=True, type=int)
    parser.add_argument("--encoder-lr", required=True, type=float)
    parser.add_argument("--head-lr", required=True, type=float)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--parent-sha", required=True)
    parser.add_argument("--augment", required=True, type=Path)
    parser.add_argument("--augment-sha", required=True)
    parser.add_argument("--extra-eval", action="append", default=[], help="name=path.jsonl with gold outputs")
    args = parser.parse_args()

    PARENT_SHA = args.parent_sha
    if sha(args.augment) != args.augment_sha:
        raise ValueError("Augmented data hash differs")
    if sha(args.parent / "model.safetensors") != PARENT_SHA:
        raise ValueError("Parent checkpoint hash differs")
    dataset = ROOT / "data/encoder_catalogue_v10_20261111"
    if sha(dataset / "manifest.json") != DATASET_SHA:
        raise ValueError("Frozen v10 manifest differs")
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        if sha(dataset / name) != expected:
            raise ValueError(f"Frozen v10 checksum failed for {name}")
    for name, (relative, expected) in EXTRA_SETS.items():
        if sha(ROOT / relative) != expected:
            raise ValueError(f"Extra evaluation set checksum differs: {name}")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA runtime is required")

    sys.path.insert(0, str(HERE))
    from transformers import BertConfig, BertModel
    from needle_washer_data import read
    from train_washer_encoder_full import metrics
    from washer_encoder import WasherEncoder, predictions
    from washer_encoder_data import collate, prepared_rows, tokenizer
    from washer_encoder_hard25 import gold_loss

    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    tok = tokenizer()
    model = WasherEncoder(BertModel(BertConfig.from_json_file(str(args.parent / "config.json"))))
    model.load_state_dict(load_file(str(args.parent / "model.safetensors")), strict=True)
    model.cuda()
    targets = quant_targets(model)

    training = prepared_rows(read(dataset / "train.jsonl"), tok)
    if len(training) != manifest["splits"]["train"]["rows"] or any(r["targets"]["uncovered"] for r in training):
        raise ValueError("Incomplete TRAIN targets")
    base_train = len(training)
    aug_rows = read(args.augment)
    def bucket(row):
        key = row.get("source_id") or row["id"]
        return int(hashlib.sha256(key.encode()).hexdigest(), 16) % 10
    aug_prepared, dropped = [], 0
    for row in aug_rows:
        try:
            p = prepared_rows([row], tok)[0]
        except Exception:
            dropped += 1
            continue
        if p["targets"]["uncovered"]:
            dropped += 1
            continue
        p["bucket"] = bucket(row)
        aug_prepared.append(p)
    aug_val = [p for p in aug_prepared if p["bucket"] == 0]
    training = training + [p for p in aug_prepared if p["bucket"] != 0]
    evaluation = {"validation": prepared_rows(read(dataset / "validation.jsonl"), tok),
                  "test": prepared_rows(read(dataset / "test.jsonl"), tok)}
    for name, (relative, _) in EXTRA_SETS.items():
        evaluation[name] = prepared_rows(read(ROOT / relative), tok)
    evaluation["aug_val"] = aug_val
    for spec in args.extra_eval:
        name, path = spec.split("=", 1)
        evaluation[name] = prepared_rows(read(Path(path)), tok)
    emit("inputs_verified", mode=args.mode, gpu=torch.cuda.get_device_name(), train=len(training),
         quantized_matrices=len(targets), parent_sha256=PARENT_SHA,
         base_train=base_train, augmented_train=len(training) - base_train, augmented_val=len(aug_val), augmented_dropped=dropped)

    optimizer = torch.optim.AdamW([
        dict(params=model.encoder.parameters(), lr=args.encoder_lr),
        dict(params=[p for n, p in model.named_parameters() if not n.startswith("encoder.")], lr=args.head_lr),
    ], weight_decay=.01)
    total = args.epochs * math.ceil(len(training) / BATCH_SIZE)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s:
        min((s + 1) / 50, 1.) * max(.1, .5 * (1 + math.cos(math.pi * max(0, s - 50) / max(1, total - 50)))))

    def score(state_model, rows, bits, name=None):
        clone = copy.deepcopy(state_model).eval()
        if bits:
            with torch.no_grad():
                for m in quant_targets(clone):
                    m.weight.copy_(fake_quant(m.weight, bits))
        results = []
        with torch.inference_mode():
            for offset in range(0, len(rows), 64):
                batch = rows[offset:offset + 64]
                for row, pred in zip(batch, predictions(clone(**collate(batch, "cuda")), batch), strict=True):
                    results.append(dict(id=row["id"], expected=row["output"], **pred))
        if name:
            with (args.output / f"eval-{name}.jsonl").open("w", encoding="utf-8") as stream:
                for r in results:
                    stream.write(json.dumps(dict(id=r["id"], predicted=r["predicted"], valid=r["valid"]), ensure_ascii=False) + "\n")
        return metrics(results)

    parent_int4 = score(model, evaluation["validation"], 4)
    emit("parent_validation_int4", correct=parent_int4["correct"], invalid=parent_int4["invalid"])
    report = dict(mode=args.mode, parent_sha256=PARENT_SHA, seed=SEED, epochs=args.epochs, total_updates=total,
                  encoder_lr=args.encoder_lr, head_lr=args.head_lr, parent_validation_int4=parent_int4, epochs_scored=[])
    rng = random.Random(SEED)
    best, step = None, 0
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(training)))
        rng.shuffle(order)
        model.train()
        for offset in range(0, len(order), BATCH_SIZE):
            batch = [training[i] for i in order[offset:offset + BATCH_SIZE]]
            masters = None
            if args.mode == "qat":
                masters = [m.weight.data.clone() for m in targets]
                with torch.no_grad():
                    for m in targets:
                        m.weight.data.copy_(fake_quant(m.weight.data, 4))
            optimizer.zero_grad(set_to_none=True)
            loss = gold_loss(model(**collate(batch, "cuda")), batch)
            if not bool(torch.isfinite(loss)):
                raise ValueError("Nonfinite loss")
            loss.backward()
            if masters is not None:
                with torch.no_grad():
                    for m, w in zip(targets, masters):
                        m.weight.data.copy_(w)  # straight-through: apply gradients to FP32 masters
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            step += 1
            if step == 1 or step % 25 == 0:
                emit("optimizer_update", mode=args.mode, epoch=epoch, step=step, total_updates=total,
                     loss=float(loss.detach()), gradient_norm=float(gradient), finite=True)
            if step == 25:
                path = args.output / "recovery.pt"
                torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), step=step), path)
                back = torch.load(path, map_location="cpu", weights_only=True)
                if back["step"] != step or not all(torch.equal(v.cpu(), back["model"][k]) for k, v in model.state_dict().items()):
                    raise ValueError("Recovery readback differs")
                emit("recovery_readback", step=step, verified=True, sha256=sha(path))
                path.unlink()
        val4 = score(model, evaluation["validation"], 4)
        val32 = score(model, evaluation["validation"], None)
        aug4 = score(model, evaluation["aug_val"], 4)
        val4 = dict(val4, combined_correct=val4["correct"] + aug4["correct"], aug_val_correct=aug4["correct"], aug_val_cases=aug4["cases"])
        report["epochs_scored"].append(dict(epoch=epoch, validation_int4=val4, validation_fp32=val32))
        emit("validation_complete", mode=args.mode, epoch=epoch, int4_correct=val4["correct"], int4_invalid=val4["invalid"],
             aug_val_int4=f'{aug4["correct"]}/{aug4["cases"]}',
             fp32_correct=val32["correct"])
        if best is None or val4["combined_correct"] > best[1]:
            best = (epoch, val4["combined_correct"])
            save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(args.output / "model.safetensors"))
            report["selected_epoch"] = epoch
        (args.output / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    model.load_state_dict(load_file(str(args.output / "model.safetensors")), strict=True)
    (args.output / "config.json").write_bytes((args.parent / "config.json").read_bytes())
    final = {}
    for label, bits in (("fp32", None), ("int8", 8), ("int4", 4)):
        final[label] = {name: score(model, rows, bits, f"{label}-{name}") for name, rows in evaluation.items()}
        emit("final_evaluation", mode=args.mode, variant=label,
             correct={n: f"{s['correct']}/{s['cases']}" for n, s in final[label].items()},
             invalid={n: s["invalid"] for n, s in final[label].items()})
    report.update(final=final, model_sha256=sha(args.output / "model.safetensors"), optimizer_updates=step, status="complete")
    (args.output / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    emit("arm_complete", mode=args.mode, selected_epoch=report["selected_epoch"], updates=step)


if __name__ == "__main__":
    main()
