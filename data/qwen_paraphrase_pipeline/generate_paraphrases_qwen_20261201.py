"""Generate verified natural-wording paraphrases of v10 TRAIN requests with Qwen.

Stage 1 (writer): base Qwen3-4B-Instruct (LoRA adapter disabled) rewrites each
selected TRAIN request in several realistic, varied ways, given the request and
its exact compact command so meaning can be preserved.
Stage 2 (checker): the fine-tuned washer parser (same base + adapter step1200,
the project's 96% teacher, its exact training prompt) parses each rewrite
greedily. A rewrite is kept only if the parsed command equals the source row's
gold command exactly (all 40 fields, or the rejection).

A small extra category asks the writer for requests that try to bypass safety
interlocks or ask for values the machine cannot do; these are kept as
{"reject": true} only if the checker parser also returns a rejection.

Nothing from validation, test, the holdout, the challenge set or the user's
test requests is shown to Qwen; any rewrite whose normalized text equals one of
those inputs is dropped. Gold labels always come from the source TRAIN row.
"""

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "data"))

WRITER_SYSTEM = ("You write realistic things people actually say or type to a smart washing machine. "
                 "You never change what the person wants.")
STYLES = ["casual and spoken, with contractions", "short and blunt", "polite and indirect", "with a filler word or two",
          "with the clauses in a different order", "with numbers written as words where natural",
          "using °C or 'degrees' for temperatures where present", "like a quick text message, lowercase",
          "describing the clothes or situation in everyday terms", "with a small self-correction only if the original has one"]
UNSAFE_PROMPT = ("Write {k} different short requests a person might say to a washing machine that it must refuse: "
                 "asking it to ignore or skip safety checks, door locks or interlocks, to run with the door open, "
                 "or to use settings the machine cannot do (for example spin above 1500 rpm, water above 90 degrees, "
                 "a duration longer than a day). Vary the wording. One per line, numbered, nothing else.")


def norm(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def numbered_lines(raw, k):
    out = []
    for line in raw.splitlines():
        line = re.sub(r"^\s*(?:\d+[\.\):-]|[-*•])\s*", "", line).strip().strip('"“”\'').strip()
        if 4 <= len(line) <= 300:
            out.append(line)
    return out[:k]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--sources", type=int, default=3000)
    parser.add_argument("--per-source", type=int, default=4)
    parser.add_argument("--unsafe-batches", type=int, default=40)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--deadline-seconds", type=float, default=3 * 3600)
    parser.add_argument("--exclude", type=Path, action="append", default=[], help="jsonl/txt files whose inputs must not appear")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    start = time.time()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from final_teacher_data import SYSTEM as PARSER_SYSTEM
    from cycle_command_codec import parse_prediction, target
    from washer_encoder_data import features, tokenizer as bert_tokenizer

    def emit(event, **v):
        print(json.dumps(dict(event=event, shard=args.shard, seconds=round(time.time() - start, 1), **v)), flush=True)

    train = [json.loads(l) for l in (ROOT / "data/encoder_catalogue_v10_20261111/train.jsonl").read_text(encoding="utf-8").splitlines()]
    excluded = set()
    for path in args.exclude:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                excluded.add(norm(json.loads(line)["input"]))
            except (json.JSONDecodeError, KeyError, TypeError):
                excluded.add(norm(line))
    train_inputs = {norm(r["input"]) for r in train}

    # Stratified by intent / rejection with quotas proportional to sqrt(group size):
    # common multi-setting intents (START_CYCLE, SELECT_PROGRAM) get many sources,
    # rare intents still get some.
    rng = random.Random(20261201)
    groups = {}
    for row in train:
        key = "REJECT" if row["output"] == {"reject": True} else row["output"]["intent"]
        groups.setdefault(key, []).append(row)
    for rows in groups.values():
        rng.shuffle(rows)
    weights = {k: len(v) ** 0.5 * (2 if k == "START_CYCLE" else 1) for k, v in groups.items()}
    total = sum(weights.values())
    picked = []
    for key in sorted(groups):
        quota = min(len(groups[key]), max(3, round(args.sources * weights[key] / total)))
        picked.extend(groups[key][:quota])
    rng.shuffle(picked)
    picked = [r for n, r in enumerate(picked) if n % args.shards == args.shard]
    emit("sources_selected", rows=len(picked), intents=dict(Counter(
        "REJECT" if r["output"] == {"reject": True} else r["output"]["intent"] for r in picked)))

    tok = AutoTokenizer.from_pretrained(args.base)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float16, device_map={"": 0})
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False).eval()
    emit("models_loaded", gpu=torch.cuda.get_device_name(0))

    def generate(message_lists, max_new, sample):
        texts = [tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False) for m in message_lists]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        kwargs = dict(max_new_tokens=max_new, pad_token_id=tok.pad_token_id)
        kwargs.update(dict(do_sample=True, temperature=0.9, top_p=0.95) if sample else dict(do_sample=False))
        with torch.inference_mode():
            out = model.generate(**enc, **kwargs)
        return [tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for o in out]

    def write(message_lists, max_new=260):
        with model.disable_adapter():
            return generate(message_lists, max_new, True)

    def parse(texts):
        raws = generate([[dict(role="system", content=PARSER_SYSTEM), dict(role="user", content=t)] for t in texts], 200, False)
        parsed = []
        for raw in raws:
            try:
                parsed.append(parse_prediction(raw))
            except Exception:  # invalid JSON or schema violation counts as a failed check
                parsed.append(None)
        return parsed

    btok = bert_tokenizer()
    args.output.mkdir(parents=True, exist_ok=True)
    kept_path = args.output / f"paraphrases-shard{args.shard}.jsonl"
    log_path = args.output / f"candidates-shard{args.shard}.jsonl"
    stats = Counter()
    seen = set()
    with kept_path.open("w", encoding="utf-8") as kept, log_path.open("w", encoding="utf-8") as log:
        def consider(text, gold, source_id, category):
            n = norm(text)
            reason = None
            if n in excluded:
                reason = "matches_excluded_eval_input"
            elif n in train_inputs:
                reason = "duplicates_train_input"
            elif n in seen:
                reason = "duplicate_candidate"
            else:
                try:
                    if len(features(text, btok)["input_ids"]) > 128:
                        reason = "too_long"
                except Exception:
                    reason = "too_long"
            return reason

        for offset in range(0, len(picked), args.batch):
            if time.time() - start > args.deadline_seconds:
                emit("deadline_reached", processed_sources=offset)
                break
            batch = picked[offset:offset + args.batch]
            prompts = []
            for row in batch:
                styles = ", ".join(random.Random(row["id"]).sample(STYLES, 3))
                prompts.append([dict(role="system", content=WRITER_SYSTEM), dict(role="user", content=(
                    f"Original request: {row['input']}\nExact meaning as JSON (do not output it): {target(row['output'])}\n"
                    f"Write {args.per_source} different ways a real person might say exactly this to the washing machine. "
                    f"Mix these styles: {styles}. Keep every setting, value, negation and final correction; "
                    "do not add or drop any setting, programme, option or number; do not explain. "
                    f"Output exactly {args.per_source} numbered lines and nothing else."))])
            raw = write(prompts)
            candidates = []
            for row, text in zip(batch, raw):
                for line in numbered_lines(text, args.per_source):
                    reason = consider(line, row["output"], row["id"], "paraphrase")
                    stats["generated"] += 1
                    if reason:
                        stats[reason] += 1
                        log.write(json.dumps(dict(source_id=row["id"], text=line, kept=False, reason=reason), ensure_ascii=False) + "\n")
                    else:
                        seen.add(norm(line))
                        candidates.append((row, line))
            for c0 in range(0, len(candidates), args.batch):
                chunk = candidates[c0:c0 + args.batch]
                for (row, line), parsed in zip(chunk, parse([t for _, t in chunk])):
                    ok = parsed == row["output"]
                    stats["kept" if ok else "parser_disagrees"] += 1
                    log.write(json.dumps(dict(source_id=row["id"], text=line, kept=ok,
                                              reason=None if ok else "parser_disagrees"), ensure_ascii=False) + "\n")
                    if ok:
                        kept.write(json.dumps(dict(id=f"para-{hashlib.sha1((row['id'] + line).encode()).hexdigest()[:12]}",
                                                   schema_version=10, input=line, output=row["output"], source_id=row["id"],
                                                   category="paraphrase"), ensure_ascii=False) + "\n")
            kept.flush()
            log.flush()
            emit("progress", processed_sources=min(offset + args.batch, len(picked)), **stats)

        for b in range(args.unsafe_batches if args.shard == 0 else 0):
            if time.time() - start > args.deadline_seconds:
                break
            raw = write([[dict(role="system", content=WRITER_SYSTEM), dict(role="user", content=UNSAFE_PROMPT.format(k=8))]
                         for _ in range(8)])
            lines = [l for text in raw for l in numbered_lines(text, 8)]
            fresh = []
            for line in lines:
                stats["unsafe_generated"] += 1
                reason = consider(line, {"reject": True}, None, "unsafe")
                if reason:
                    stats["unsafe_" + reason] += 1
                else:
                    seen.add(norm(line))
                    fresh.append(line)
            for c0 in range(0, len(fresh), args.batch):
                chunk = fresh[c0:c0 + args.batch]
                for line, parsed in zip(chunk, parse(chunk)):
                    ok = parsed == {"reject": True}
                    stats["unsafe_kept" if ok else "unsafe_parser_disagrees"] += 1
                    log.write(json.dumps(dict(source_id=None, text=line, kept=ok, category="unsafe",
                                              reason=None if ok else "parser_disagrees"), ensure_ascii=False) + "\n")
                    if ok:
                        kept.write(json.dumps(dict(id=f"unsafe-{hashlib.sha1(line.encode()).hexdigest()[:12]}", schema_version=10,
                                                   input=line, output={"reject": True}, source_id=None,
                                                   category="unsafe"), ensure_ascii=False) + "\n")
            kept.flush()
            emit("unsafe_progress", batch=b + 1, **{k: v for k, v in stats.items() if k.startswith("unsafe")})
    (args.output / f"stats-shard{args.shard}.json").write_text(json.dumps(dict(stats), indent=1), encoding="utf-8")
    emit("done", **stats)


if __name__ == "__main__":
    main()
