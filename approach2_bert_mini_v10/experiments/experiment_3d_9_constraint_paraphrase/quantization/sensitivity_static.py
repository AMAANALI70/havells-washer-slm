"""Validation-only sensitivity of INT8 activation quantisation, per Linear group (W8 everywhere)."""
import copy
import json
import random
import re

import torch
import torch.nn as nn

from quantize_eval import (CKPT, DATA, SPLITS, ActFakeQuant, WasherInferenceEngine3D6, build_variant, decode,
                           is_head, model_metrics, run_model)

eng = WasherInferenceEngine3D6(checkpoint_path=str(CKPT), enforce_checkpoint_sha=False)
base, tok, meta, cfg = eng.model, eng.tokenizer, eng.metadata, eng.config
torch.set_num_threads(8)
rows = [json.loads(l) for l in (DATA / SPLITS["validation"]).open(encoding="utf-8")]
train = [json.loads(l) for l in (DATA / SPLITS["train"]).open(encoding="utf-8")]
calib = [r["input"] for r in random.Random(13).sample(train, 256)]
ref = decode(run_model(base, tok, rows), meta, cfg)

def group_of(name):
    if is_head(name): return "heads"
    m = re.search(r"layer\.\d+\.(attention\.self|attention\.output|intermediate|output)\.", name + ".")
    return m.group(1) if m else "other"

w8, _, _ = build_variant("int8_w", base, tok, calib)
def run(skip_groups=()):
    m = copy.deepcopy(w8)
    hooks = []
    for name, mod in m.named_modules():
        if isinstance(mod, nn.Linear) and group_of(name) not in skip_groups:
            h = ActFakeQuant()
            mod.register_forward_pre_hook(h)
            hooks.append(h)
    with torch.no_grad():
        for t in calib:
            enc = tok([t], truncation=True, max_length=96, return_tensors="pt")
            m(enc["input_ids"], enc["attention_mask"])
    for h in hooks:
        h.calibrating = False
    r = model_metrics(decode(run_model(m, tok, rows), meta, cfg), rows, meta, ref)
    return r["strict_em"], r["intent_accuracy"], r["agree_with_fp32_all_heads"]


print("all A8           ", run())
for g in ["attention.self", "attention.output", "intermediate", "output", "heads"]:
    print(f"A8 except {g:16}", run(skip_groups=(g,)))
