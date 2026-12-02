"""Score the frozen TinyStories distilled student on the 2026-12 evaluation sets (CPU, no training).

Usage: python model/evaluate_student_on_new_sets_20261202.py <student folder> <output folder>
Uses the student's own prompt/generation/scoring code (washer_kd / train_washer_kd):
greedy decoding, compact schema-10 JSON parsed and compared with the full 40-field
reference. Sets: the user's 30 requests (assistant draft labels), the 972 held-back
Qwen paraphrases, the 140-request wording challenge and the 114-request holdout.
Note: the student was trained on the Oct-24 final-teacher corpus, whose labels are a
separate schema-10 migration of the same catalogue data; small policy differences are
possible.
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "data"))

from transformers import AutoModelForCausalLM  # noqa: E402
from train_washer_kd import generate  # noqa: E402
from washer_kd import student_tokenizer  # noqa: E402

SETS = {
    "user30_all": "logs/user-test-requests-20261201/draft-gold.jsonl",
    "user30_clear": "logs/user-test-requests-20261201/draft-gold-clear.jsonl",
    "challenge": "data/encoder_catalogue_v10_intent_contrasts_20261113/challenge.jsonl",
    "holdout": "data/encoder_catalogue_v10_corrections_20261111/holdout.jsonl",
    "aug_val": "data/qwen_paraphrases_20261202/aug_val.jsonl",
}


def main(folder, output):
    folder, output = Path(folder), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    sha = hashlib.sha256((folder / "model.safetensors").read_bytes()).hexdigest()
    model = AutoModelForCausalLM.from_pretrained(folder, local_files_only=True, dtype=torch.float32,
                                                 attn_implementation="eager").eval()
    tok = student_tokenizer(folder)
    summary = dict(student_sha256=sha, sets={})
    start = time.perf_counter()
    for name, path in SETS.items():
        rows = [json.loads(l) for l in (ROOT / path).read_text(encoding="utf-8").splitlines() if l.strip()]
        results = list(generate(model, tok, rows, "cpu", batch_size=32))
        with (output / f"{name}.predictions.jsonl").open("w", encoding="utf-8") as stream:
            for r in results:
                stream.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary["sets"][name] = dict(correct=sum(r["passed"] for r in results), cases=len(results),
                                     invalid=sum(not r["schema_valid"] for r in results),
                                     generation_limit=sum(r["generation_limit_reached"] for r in results))
        print(json.dumps(dict(set=name, seconds=round(time.perf_counter() - start, 1), **summary["sets"][name])), flush=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:3])
