"""Exp V10.1 — BERT-mini with schema-10 heads, fine-tuned from the Exp 3D.9 encoder.

Heads (built from train.jsonl only):
  * one softmax head per scalar field of the 40-field command (values + their *_source fields); `intent` also has
    a REJECT class standing for the {"reject": true} output. water_level_constraint has no non-null value in v10
    and is fixed to null.
  * sigmoid multi-label heads: options (20), disabled_options (20), constraints (3).
Rows labelled REJECT only train the intent head (all other heads are masked).
Decoding = argmax / threshold, then the shared deterministic `normalise_command` rules (v10_schema.py).

Selection: whole-command exact match on validation.jsonl, every epoch. test / extra_eval are NOT read here.

Usage: python train_v10.py --v10_root DIR --tokenizer_dir DIR --init_checkpoint 3d9.pt --output_dir OUT
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoTokenizer, BertConfig, BertModel, get_linear_schedule_with_warmup

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v10_schema as vs  # noqa: E402

MULTI = ("options", "disabled_options", "constraints")
FIXED_NULL = ("water_level_constraint",)
MAX_LEN = 64
BERT_MINI = dict(vocab_size=30522, hidden_size=256, num_hidden_layers=4, num_attention_heads=4, intermediate_size=1024,
                 max_position_embeddings=512)


def key(v):
    return json.dumps(v)


def build_spec(c10, train_rows):
    scalars = [k for k in c10.DEFAULTS if k not in MULTI and k not in FIXED_NULL]
    vocab = {k: {key(None)} for k in scalars}
    vocab["intent"] = {key("REJECT")}
    for r in train_rows:
        o = r["output"]
        if vs.is_reject(o):
            continue
        for k in scalars:
            vocab[k].add(key(o[k]))
    vocab = {k: sorted(v) for k, v in vocab.items()}
    multi = {"options": list(c10.OPTIONS), "disabled_options": list(c10.OPTIONS),
             "constraints": ["cleaning_priority", "fabric_care_priority", "time_priority"]}
    return {"scalar_vocab": vocab, "multilabel_vocab": multi, "max_len": MAX_LEN}


class V10Model(nn.Module):
    def __init__(self, spec, dropout=0.1):
        super().__init__()
        self.encoder = BertModel(BertConfig(**BERT_MINI, hidden_dropout_prob=dropout, attention_probs_dropout_prob=dropout),
                                 add_pooling_layer=False)
        self.dropout = nn.Dropout(dropout)
        h = BERT_MINI["hidden_size"]
        self.scalar_heads = nn.ModuleDict({k: nn.Linear(h, len(v)) for k, v in spec["scalar_vocab"].items()})
        self.multilabel_heads = nn.ModuleDict({k: nn.Linear(h, len(v)) for k, v in spec["multilabel_vocab"].items()})

    def forward(self, input_ids, attention_mask):
        cls = self.dropout(self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0])
        out = {k: hd(cls) for k, hd in self.scalar_heads.items()}
        out.update({k: hd(cls) for k, hd in self.multilabel_heads.items()})
        return out


def encode_targets(spec, rows):
    sv, mv = spec["scalar_vocab"], spec["multilabel_vocab"]
    idx = {k: {v: i for i, v in enumerate(vals)} for k, vals in sv.items()}
    t = {k: [] for k in sv}
    t.update({k: [] for k in mv})
    t["is_reject"] = []
    for r in rows:
        o = r["output"]
        rej = vs.is_reject(o)
        t["is_reject"].append(rej)
        for k in sv:
            if k == "intent":
                t[k].append(idx[k][key("REJECT" if rej else o["intent"])])
            else:
                t[k].append(-100 if rej else idx[k].get(key(o[k]), -100))
        for k, labels in mv.items():
            if rej:
                on = set()
            elif k == "constraints":
                on = {c for c, v in (o.get(k) or {}).items() if v == "HIGH"}
            else:
                on = set(o.get(k) or [])
            t[k].append([float(l in on) for l in labels])
    out = {k: torch.tensor(v) for k, v in t.items()}
    return out


def decode(c10, spec, logits, thr=0.5):
    sv, mv = spec["scalar_vocab"], spec["multilabel_vocab"]
    n = logits["intent"].shape[0]
    am = {k: logits[k].argmax(-1).tolist() for k in sv}
    pr = {k: torch.sigmoid(logits[k]).tolist() for k in mv}
    preds = []
    for b in range(n):
        intent = json.loads(sv["intent"][am["intent"][b]])
        if intent == "REJECT":
            preds.append({"reject": True})
            continue
        cmd = dict(c10.DEFAULTS)
        for k in sv:
            cmd[k] = json.loads(sv[k][am[k][b]])
        cmd["intent"] = intent
        cmd["options"] = [l for l, p in zip(mv["options"], pr["options"][b]) if p >= thr]
        cmd["disabled_options"] = [l for l, p in zip(mv["disabled_options"], pr["disabled_options"][b]) if p >= thr]
        cmd["constraints"] = {l: "HIGH" for l, p in zip(mv["constraints"], pr["constraints"][b]) if p >= thr}
        preds.append(vs.normalise_command(c10, cmd))
    return preds


def predict(model, tok, texts, device, bs=256):
    model.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, len(texts), bs):
            enc = tok(texts[s:s + bs], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
            o = model(enc["input_ids"], enc["attention_mask"])
            outs.append({k: v.float().cpu() for k, v in o.items()})
    return {k: torch.cat([o[k] for o in outs]) for k in outs[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v10_root", required=True)
    ap.add_argument("--tokenizer_dir", required=True)
    ap.add_argument("--init_checkpoint", required=True, help="3D.9 checkpoint; only encoder.* weights are used")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr_encoder", type=float, default=1e-4)
    ap.add_argument("--lr_heads", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N train/val rows")
    ap.add_argument("--extra_train_file", help="extra training rows (jsonl with input/output), e.g. augmentation")
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(a.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    c10 = vs.load_contract(a.v10_root)
    d = Path(a.v10_root) / "encoder_catalogue_v10_20261111"
    train, val = vs.read_jsonl(d / "train.jsonl"), vs.read_jsonl(d / "validation.jsonl")
    if a.extra_train_file:
        extra = [{"input": r["input"], "output": r["output"]} for r in vs.read_jsonl(a.extra_train_file)]
        for r in extra:
            c10.validate_output(r["output"])
        print(f"extra training rows: {len(extra)} from {Path(a.extra_train_file).name}", flush=True)
        train = train + extra
    spec = build_spec(c10, train)
    if a.limit:
        train, val = train[:a.limit], val[:a.limit]
    (out_dir / "v10_spec.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    print("heads:", len(spec["scalar_vocab"]), "scalar +", len(spec["multilabel_vocab"]), "multi-label; logits:",
          sum(map(len, spec["scalar_vocab"].values())) + sum(map(len, spec["multilabel_vocab"].values())), flush=True)

    tok = AutoTokenizer.from_pretrained(a.tokenizer_dir)
    model = V10Model(spec)
    ck = torch.load(a.init_checkpoint, map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict", ck)
    enc_sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.") and "pooler" not in k}
    missing, unexpected = model.encoder.load_state_dict(enc_sd, strict=False)
    print("init encoder from", Path(a.init_checkpoint).name, "missing:", missing, "unexpected:", unexpected, flush=True)
    model.to(dev)

    enc_all = tok([r["input"] for r in train], padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt")
    tg = encode_targets(spec, train)
    n = len(train)
    steps = math.ceil(n / a.batch_size) * a.epochs
    opt = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": a.lr_encoder},
        {"params": list(model.scalar_heads.parameters()) + list(model.multilabel_heads.parameters()), "lr": a.lr_heads},
    ], weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    ce = nn.CrossEntropyLoss(ignore_index=-100)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    best, best_ep, history, bad = -1, -1, [], 0
    val_texts = [r["input"] for r in val]
    for ep in range(1, a.epochs + 1):
        model.train()
        t0 = time.time()
        perm = torch.randperm(n)
        tot = 0.0
        for s in range(0, n, a.batch_size):
            ix = perm[s:s + a.batch_size]
            am = enc_all["attention_mask"][ix]
            L = int(am.sum(1).max())
            ids, am = enc_all["input_ids"][ix, :L].to(dev), am[:, :L].to(dev)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                out = model(ids, am)
            keep = (~tg["is_reject"][ix]).float().to(dev)
            loss = 0.0
            for k in spec["scalar_vocab"]:
                loss = loss + ce(out[k].float(), tg[k][ix].to(dev))
            for k in spec["multilabel_vocab"]:
                per = bce(out[k].float(), tg[k][ix].to(dev)).mean(1)
                loss = loss + (per * keep).sum() / keep.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(ix)
        preds = decode(c10, spec, predict(model, tok, val_texts, dev))
        sc = vs.score(c10, preds, val)
        rec = {"epoch": ep, "train_loss": round(tot / n, 4), "val_exact_match": sc["exact_match"],
               "val_exact_match_pct": sc["exact_match_pct"], "val_intent_pct": sc["intent_accuracy_pct"],
               "val_macro_f1": sc["intent_macro_f1"], "val_reject_recall": sc["reject"]["recall"],
               "seconds": round(time.time() - t0, 1)}
        history.append(rec)
        print(json.dumps(rec), flush=True)
        if sc["exact_match"] > best:
            best, best_ep, bad = sc["exact_match"], ep, 0
            torch.save({"model_state_dict": model.state_dict(), "spec": spec, "epoch": ep, "val": sc,
                        "init_checkpoint": Path(a.init_checkpoint).name, "args": vars(a)}, out_dir / "best_v10_model.pt")
            (out_dir / "best_val_metrics.json").write_text(json.dumps(sc, indent=1), encoding="utf-8")
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop", flush=True)
                break
    (out_dir / "training_history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    print(f"best epoch {best_ep}: val exact match {best}/{len(val)} ({best / len(val) * 100:.2f}%)")


if __name__ == "__main__":
    main()
