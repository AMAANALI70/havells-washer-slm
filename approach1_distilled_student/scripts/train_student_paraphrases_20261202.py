"""Fine-tune the frozen TinyStories washer student on v10 TRAIN + verified Qwen paraphrases.

Same data recipe as the BERT-small paraphrase run: all v10 TRAIN rows plus the parser-verified
paraphrases and 400 distinct refusals, minus the ~10% of paraphrase source ids held back as
augmented validation (identical hash split, so the 972 held-back rows match). Supervised
next-token loss on the compact command only (prompt tokens masked), the student's own prompt
format ("Request: ...\\nCommand:"). Epoch selected on greedy exact match over the first 1,000
v10 validation rows + the 972 held-back paraphrases. The selected model is then scored with
plain and schema-constrained greedy decoding on v10 test, holdout, challenge, held-back
paraphrases, the user's 30 requests and the teammate's 130 fresh gold rows (predictions for all
200 fresh rows are saved so the decision layer can be run afterwards).

Usage: python model/train_student_paraphrases_20261202.py --student DIR --augment augment-mixed.jsonl
       --fresh fresh_test_labelled.jsonl --epochs 2 --lr 1e-4 --output OUT
"""

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "data"))

from cycle_command_codec import parse_prediction, target  # noqa: E402

PROMPT = "Request: {request}\nCommand:"
SEED = 20261202
EVAL_SETS = {
    "test": "data/encoder_catalogue_v10_20261111/test.jsonl",
    "holdout": "data/encoder_catalogue_v10_corrections_20261111/holdout.jsonl",
    "challenge": "data/encoder_catalogue_v10_intent_contrasts_20261113/challenge.jsonl",
    "user30_all": "logs/user-test-requests-20261201/draft-gold.jsonl",
}


def emit(event, **v):
    print(json.dumps(dict(event=event, **v)), flush=True)


def read(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def canonical(o):
    if not isinstance(o, dict):
        return o
    if o.get("reject") is True:
        return {"reject": True}
    o = dict(o)
    for k in ("options", "disabled_options"):
        o[k] = sorted(o.get(k) or [])
    o["constraints"] = dict(sorted((o.get("constraints") or {}).items()))
    return o


def encode(tok, row, maximum=384):
    prefix = [tok.bos_token_id] + tok.encode(PROMPT.format(request=row["input"]), add_special_tokens=False)
    completion = tok.encode(target(row["output"]), add_special_tokens=False) + [tok.eos_token_id]
    full = prefix + completion
    if len(full) > maximum:
        return None
    return dict(input_ids=full, labels=[-100] * len(prefix) + completion)


def plain_generate(model, tok, texts, device, batch_size=64, max_new=160):
    out = []
    for o in range(0, len(texts), batch_size):
        group = texts[o:o + batch_size]
        prompts = [[tok.bos_token_id] + tok.encode(PROMPT.format(request=t), add_special_tokens=False) for t in group]
        length = max(map(len, prompts))
        ids = torch.tensor([[tok.pad_token_id] * (length - len(p)) + p for p in prompts], device=device)
        mask = torch.tensor([[0] * (length - len(p)) + [1] * len(p) for p in prompts], device=device)
        with torch.inference_mode():
            res = model.generate(input_ids=ids, attention_mask=mask, do_sample=False, max_new_tokens=max_new,
                                 eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, use_cache=True)
        for seq in res[:, length:].tolist():
            if tok.eos_token_id in seq:
                seq = seq[:seq.index(tok.eos_token_id)]
            out.append(tok.decode(seq, skip_special_tokens=True))
    return out


def score(rows, raws):
    exact = invalid = 0
    preds = []
    for r, raw in zip(rows, raws):
        try:
            p = parse_prediction(raw)
        except Exception:
            p = None
        invalid += p is None
        ok = p is not None and "output" in r and canonical(p) == canonical(r["output"])
        exact += ok
        preds.append(dict(id=r["id"], raw=raw, exact=bool(ok)))
    return exact, invalid, preds


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--student", required=True, type=Path)
    ap.add_argument("--augment", required=True, type=Path)
    ap.add_argument("--fresh", required=True, type=Path)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--extra-train", type=Path, action="append", default=[],
                    help="additional training-only jsonl files (e.g. the teammate's V10.5 augmentation)")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from student_constrained_decoding_20261202 import generate_constrained

    a.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(SEED)
    device = "cuda"
    tok = AutoTokenizer.from_pretrained(a.student, local_files_only=True)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.student, local_files_only=True, dtype=torch.float32,
                                                 attn_implementation="eager").to(device)
    parent_sha = hashlib.sha256((a.student / "model.safetensors").read_bytes()).hexdigest()

    train = read(ROOT / "data/encoder_catalogue_v10_20261111/train.jsonl")
    aug = read(a.augment)
    bucket = lambda r: int(hashlib.sha256((r.get("source_id") or r["id"]).encode()).hexdigest(), 16) % 10
    aug_val = [r for r in aug if bucket(r) == 0]
    rows = train + [r for r in aug if bucket(r) != 0]
    extra_rows = [r for path in a.extra_train for r in read(path)]
    rows += extra_rows
    examples = [e for e in (encode(tok, r) for r in rows) if e is not None]
    validation = read(ROOT / "data/encoder_catalogue_v10_20261111/validation.jsonl")[:1000]
    emit("inputs", parent_sha256=parent_sha, train_rows=len(train), augmented_train=len(rows) - len(train) - len(extra_rows),
         extra_train=len(extra_rows),
         encoded=len(examples), aug_val=len(aug_val), gpu=torch.cuda.get_device_name())

    def selection_score():
        model.eval()
        v, _, _ = score(validation, plain_generate(model, tok, [r["input"] for r in validation], device))
        g, gi, _ = score(aug_val, plain_generate(model, tok, [r["input"] for r in aug_val], device))
        model.train()
        return v, g, gi

    v0, g0, gi0 = selection_score()
    emit("parent_selection", validation_1000=v0, aug_val=f"{g0}/{len(aug_val)}", aug_val_invalid=gi0)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(examples) / a.batch)
    total = a.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / 100, 1.0) * max(0.1, 0.5 * (1 + math.cos(math.pi * s / total))))
    rng = random.Random(SEED)
    best, step, history = None, 0, []
    model.train()
    start = time.time()
    for epoch in range(1, a.epochs + 1):
        order = list(range(len(examples)))
        rng.shuffle(order)
        for o in range(0, len(order), a.batch):
            group = [examples[i] for i in order[o:o + a.batch]]
            length = max(len(e["input_ids"]) for e in group)
            ids = torch.tensor([e["input_ids"] + [tok.pad_token_id] * (length - len(e["input_ids"])) for e in group], device=device)
            mask = torch.tensor([[1] * len(e["input_ids"]) + [0] * (length - len(e["input_ids"])) for e in group], device=device)
            labels = torch.tensor([e["labels"] + [-100] * (length - len(e["labels"])) for e in group], device=device)
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step == 1 or step % 100 == 0:
                emit("update", epoch=epoch, step=step, total=total, loss=round(float(loss), 5), grad=round(float(grad), 4),
                     seconds=round(time.time() - start, 1))
        v, g, gi = selection_score()
        history.append(dict(epoch=epoch, validation_1000=v, aug_val=g, aug_val_invalid=gi))
        emit("epoch_selection", epoch=epoch, validation_1000=v, aug_val=f"{g}/{len(aug_val)}", aug_val_invalid=gi)
        if best is None or v + g > best[1]:
            best = (epoch, v + g)
            model.save_pretrained(a.output / "model")
            tok.save_pretrained(a.output / "model")
    model = AutoModelForCausalLM.from_pretrained(a.output / "model", local_files_only=True, dtype=torch.float32,
                                                 attn_implementation="eager").to(device).eval()
    report = dict(parent_sha256=parent_sha, epochs=a.epochs, lr=a.lr, batch=a.batch, updates=step, history=history,
                  selected_epoch=best[0], parent_selection=dict(validation_1000=v0, aug_val=g0, aug_val_invalid=gi0),
                  model_sha256=hashlib.sha256((a.output / "model" / "model.safetensors").read_bytes()).hexdigest(), final={})
    fresh = read(a.fresh)
    sets = {name: read(ROOT / p) for name, p in EVAL_SETS.items()}
    sets["aug_val"] = aug_val
    sets["fresh"] = fresh
    for mode in ("plain", "constrained"):
        for name, rows_ in sets.items():
            t0 = time.time()
            texts = [r["input"] for r in rows_]
            raws = plain_generate(model, tok, texts, device) if mode == "plain" else generate_constrained(model, tok, texts, device, batch_size=64)
            gold_rows = [r for r in rows_ if name != "fresh" or r["kind"] == "gold"]
            gold_raws = [raw for r, raw in zip(rows_, raws) if name != "fresh" or r["kind"] == "gold"]
            exact, invalid_gold, _ = score(gold_rows, gold_raws)
            _, invalid_all, preds = score(rows_, raws)
            report["final"][f"{mode}/{name}"] = dict(exact=exact, cases=len(gold_rows), invalid=invalid_all, rows=len(rows_))
            (a.output / f"pred-{mode}-{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in preds), encoding="utf-8")
            emit("final", mode=mode, set=name, exact=f"{exact}/{len(gold_rows)}", invalid=invalid_all, seconds=round(time.time() - t0, 1))
            (a.output / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    emit("done", selected_epoch=best[0], updates=step)


if __name__ == "__main__":
    main()
