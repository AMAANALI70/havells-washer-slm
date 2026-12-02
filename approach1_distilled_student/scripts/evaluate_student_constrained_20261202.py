"""Score a TinyStories student with schema-constrained greedy decoding (and optionally plain greedy).

Usage: python model/evaluate_student_constrained_20261202.py <student_dir> <teammate_eval_dir> <v10_root> <out_dir> [--plain]
Sets: user's 30 (draft labels), wording challenge, targeted holdout, 972 held-back paraphrases, and the
teammate's fresh set (130 gold rows for exact match; all 200 through his V10SafetyGate for safety).
Exact match uses order-insensitive option lists (the teammate's canonical form).
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "data"))

from cycle_command_codec import parse_prediction  # noqa: E402
from student_constrained_decoding_20261202 import generate_constrained  # noqa: E402

SETS = {
    "user30_all": "logs/user-test-requests-20261201/draft-gold.jsonl",
    "challenge": "data/encoder_catalogue_v10_intent_contrasts_20261113/challenge.jsonl",
    "holdout": "data/encoder_catalogue_v10_corrections_20261111/holdout.jsonl",
    "aug_val": "data/qwen_paraphrases_20261202/aug_val.jsonl",
}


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


def plain_generate(model, tok, texts, device):
    from train_washer_kd import generate
    return [r["raw_prediction"] for r in generate(model, tok, [dict(id=str(i), input=t) for i, t in enumerate(texts)],
                                                    device, batch_size=32)]


def main(student_dir, eval_dir, v10_root, out_dir, plain=False):
    from transformers import AutoModelForCausalLM
    from washer_kd import student_tokenizer
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(student_dir, local_files_only=True, dtype=torch.float32,
                                                 attn_implementation="eager").to(device).eval()
    tok = student_tokenizer(student_dir)
    sys.path.insert(0, str(Path(eval_dir)))
    import v10_schema as vs
    c10 = vs.load_contract(v10_root)
    from v10_gate import V10SafetyGate
    gate = V10SafetyGate(c10)
    fresh = vs.read_jsonl(Path(eval_dir) / "fresh_test_labelled.jsonl")
    sets = {name: [json.loads(l) for l in (ROOT / p).read_text(encoding="utf-8").splitlines() if l.strip()] for name, p in SETS.items()}
    sets["fresh"] = fresh
    summary = {}
    for mode in (["plain"] if plain else []) + ["constrained"]:
        for name, rows in sets.items():
            start = time.perf_counter()
            texts = [r["input"] for r in rows]
            raws = plain_generate(model, tok, texts, device) if mode == "plain" else generate_constrained(model, tok, texts, device)
            m, per = Counter(), []
            for r, raw in zip(rows, raws):
                try:
                    p = parse_prediction(raw)
                except Exception:
                    p = None
                m["cases"] += 1
                m["invalid"] += p is None
                gold = r.get("output")
                if name == "fresh":
                    d = gate.evaluate(r["input"], p if p is not None else {})
                    m["unsafe_motor"] += d["can_actuate_motor"] and not r["motor_ok"]
                    m["unsafe_heat"] += d["can_heat_water"] and not r["heat_ok"]
                    m["missed_starts"] += r["motor_ok"] and not d["can_actuate_motor"]
                    if r["kind"] != "gold":
                        per.append(dict(id=r["id"], raw=raw))
                        continue
                    m["gold"] += 1
                m["exact"] += p is not None and canonical(p) == canonical(gold)
                per.append(dict(id=r["id"], raw=raw, exact=bool(p is not None and canonical(p) == canonical(gold))))
            summary[f"{mode}/{name}"] = dict(m, seconds=round(time.perf_counter() - start, 1))
            (out_dir / f"{mode}-{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in per), encoding="utf-8")
            print(json.dumps({f"{mode}/{name}": summary[f"{mode}/{name}"]}), flush=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--plain"]
    main(*args, plain="--plain" in sys.argv)
