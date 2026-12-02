"""Train the structured BERT-tiny encoder on the frozen catalogue labels."""

import argparse
import json
import math
from pathlib import Path
import random

import torch
from safetensors.torch import load_file, save_file

from needle_washer_data import ROOT, contract, read, sha
from train_washer_encoder_full import metrics, rank, write
from washer_encoder import WasherEncoder, gold_loss, predictions
from washer_encoder_data import BACKBONE, collate, manifest, prepared_rows, tokenizer

DATASET = ROOT / "data/encoder_catalogue_v10_20261111"
DATASET_SHA = "2748f9935744db391bc465113a31dd3d40997d02a3dee52e30eb88d8f3fa2562"
SEED = 20261111
BATCH_SIZE = 32
EPOCHS = 3


def emit(event, **details):
    print(json.dumps(dict(event=event, **details), allow_nan=False), flush=True)


def dataset_manifest():
    path = DATASET / "manifest.json"
    if sha(path) != DATASET_SHA:
        raise ValueError("Frozen catalogue manifest differs")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["contract_sha256"] != contract.contract_sha256():
        raise ValueError("Dataset and runtime command schema differ")
    for name, expected in data["files"].items():
        if sha(DATASET / name) != expected:
            raise ValueError(f"Frozen catalogue checksum failed for {name}")
    return data


def train(output):
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA runtime is required for this run")
    output.mkdir(exist_ok=False)
    data = dataset_manifest()
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(2)
    tok = tokenizer()
    model = WasherEncoder.pretrained().cuda()
    model_manifest = manifest()
    optimizer = torch.optim.AdamW([
        dict(params=model.encoder.parameters(), lr=3e-4),
        dict(params=[p for name, p in model.named_parameters() if not name.startswith("encoder.")], lr=2e-3),
    ], weight_decay=.01)
    batches_per_epoch = math.ceil(data["splits"]["train"]["rows"] / BATCH_SIZE)
    total_updates = EPOCHS * batches_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step:
        min((step + 1) / 50, 1.) * max(.1, .5 * (1 + math.cos(math.pi * max(0, step - 50) / (total_updates - 50)))))
    report = dict(status="preparing", dataset_sha256=DATASET_SHA, model=model_manifest,
                  objective="supervised catalogue labels", seed=SEED, batch_size=BATCH_SIZE,
                  epochs=EPOCHS, total_updates=total_updates, optimizer_updates=0, validation=[],
                  gpu=torch.cuda.get_device_name(), parameters=sum(p.numel() for p in model.parameters()))
    write(output / "report.json", report)
    emit("inputs_verified", gpu=report["gpu"], parameters=report["parameters"], total_updates=total_updates)

    def load_split(split):
        rows = prepared_rows(read(DATASET / f"{split}.jsonl"), tok)
        if len(rows) != data["splits"][split]["rows"] or any(row["targets"]["uncovered"] for row in rows):
            raise ValueError(f"Incomplete targets in {split}")
        return rows

    def evaluate(rows, name):
        model.eval()
        results = []
        with torch.inference_mode():
            for offset in range(0, len(rows), 64):
                batch = rows[offset:offset + 64]
                for row, pred in zip(batch, predictions(model(**collate(batch, "cuda")), batch), strict=True):
                    results.append(dict(id=row["id"], input=row["input"], expected=row["output"], **pred))
        with (output / f"{name}.jsonl").open("x", encoding="utf-8") as stream:
            for row in results:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary = metrics(results)
        rejects = [row for row in results if row["expected"] == {"reject": True}]
        summary.update(rejections=len(rejects), correct_rejections=sum(row["predicted"] == row["expected"] for row in rejects))
        return summary

    training = load_split("train")
    validation = load_split("validation")
    emit("training_rows_prepared", train=len(training), validation=len(validation))
    rng = random.Random(SEED)
    best = None
    step = 0
    for epoch in range(1, EPOCHS + 1):
        order = list(range(len(training)))
        rng.shuffle(order)
        model.train()
        for offset in range(0, len(order), BATCH_SIZE):
            batch = [training[index] for index in order[offset:offset + BATCH_SIZE]]
            optimizer.zero_grad(set_to_none=True)
            loss = gold_loss(model(**collate(batch, "cuda")), batch)
            if not bool(torch.isfinite(loss)):
                raise ValueError("Nonfinite supervised loss")
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            step += 1
            if step == 1 or step % 25 == 0:
                progress = dict(epoch=epoch, step=step, total_updates=total_updates, loss=float(loss.detach()),
                                gradient_norm=float(gradient), finite=True)
                write(output / "progress.json", progress)
                emit("optimizer_update", **progress)
            if step == 25 or offset + BATCH_SIZE >= len(order):
                temporary = output / "recovery.pt.part"
                torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                                step=step, epoch=epoch, next_offset=offset + len(batch), order=order,
                                shuffle_rng=rng.getstate(), cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                                dataset_sha256=DATASET_SHA), temporary)
                restored = torch.load(temporary, map_location="cpu", weights_only=True)
                if (restored["step"] != step or restored["dataset_sha256"] != DATASET_SHA
                        or not restored["optimizer"]["state"]
                        or not all(torch.equal(value.cpu(), restored["model"][key]) for key, value in model.state_dict().items())):
                    raise ValueError("Recovery checkpoint readback differs")
                temporary.replace(output / "recovery.pt")
                emit("recovery_readback", step=step, verified=True, sha256=sha(output / "recovery.pt"))

        score = evaluate(validation, f"validation-epoch-{epoch}")
        report["validation"].append(dict(epoch=epoch, **score))
        if best is None or rank(score) > rank(best):
            best = score
            weights = output / "model.safetensors"
            temporary = weights.with_suffix(".part")
            save_file({name: value.detach().cpu().contiguous() for name, value in model.state_dict().items()}, str(temporary))
            temporary.replace(weights)
            report["selected_epoch"] = epoch
        report.update(status="training", optimizer_updates=step)
        write(output / "report.json", report)
        emit("validation_complete", epoch=epoch, **score)

    model.load_state_dict(load_file(str(weights)), strict=True)
    tok.save_pretrained(output)
    (output / "config.json").write_bytes((BACKBONE / "config.json").read_bytes())
    report.update(status="complete", model_sha256=sha(weights), test=evaluate(load_split("test"), "test-predictions"))
    write(output / "report.json", report)
    emit("training_complete", selected_epoch=report["selected_epoch"], updates=step, test=report["test"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    train(args.output)
