# Approach 1 — distilled TinyStories generator (simran-kalkeri)

A Qwen3-4B-Instruct model was fine-tuned on the washer schema (96.1% exact match on the original suite) and
used as a teacher. A small causal student (TinyStories-Instruct, 19.7M parameters) was then trained with the
teacher's answers and probability distillation to write the compact command JSON after the prompt
`Request: …\nCommand:`. The output is parsed into the 40-field v10 command and passed to the common
decision layer.

## Results

Whole-command exact match (option lists compared as sets). "Constrained" = schema-constrained greedy decoding
([`scripts/student_constrained_decoding_20261202.py`](scripts/student_constrained_decoding_20261202.py)): only
tokens that keep the output a valid prefix of a well-formed v10 command are allowed, and a command can only
finish if it passes the full contract validator.

| Set | Frozen student | Frozen + constrained | **Fine-tuned on paraphrases** | Fine-tuned + constrained |
| --- | --- | --- | --- | --- |
| v10 test (3,946) | — | — | 3,632 (92.0%) | 3,635 (92.1%) |
| Fresh team-written set (130 gold) | 63 (48.5%) | 63 (48.5%) | **85 (65.4%)** | 85 (65.4%) |
| Invalid outputs, fresh set (200) | 27 | **0** | 9 | **0** |
| Held-back natural rewrites | 604/972 (62.1%) | 612/972 (63.0%) | 884/987 (89.6%) | 884/987 |
| Wording challenge (140) | 65 | 65 | **81** | 81 |
| Targeted holdout (114) | 52 | 52 | 64 | 64 |
| 30 hand-written requests (draft labels) | 8 | 8 | 10 | 10 |

- **Fine-tuning on the verified Qwen paraphrases** ([`scripts/train_student_paraphrases_20261202.py`](scripts/train_student_paraphrases_20261202.py)):
  2 epochs (2,366 updates) from the frozen student on v10 train + 7,967 paraphrases, epoch selected on
  validation and held-back paraphrases (Kaggle, 956 s on one T4). Held-back rows are the paraphrases of ~10% of
  source requests; the frozen student's 604/972 was measured on the encoder's 972-row version of that split.
- **Constrained decoding removes malformed outputs** (fresh set: invalid 27 → 0 frozen, 9 → 0 fine-tuned) but
  barely changes accuracy (+8 on the frozen student's held-back rewrites, no change elsewhere): most requests it
  repairs were wrong in meaning as well. For the frozen student it also reduced missed starts on the fresh set
  from 22 to 15 through the decision layer; unsafe motor starts stayed at 8.
- Historical frozen-student score on the original synthetic suite with earlier labels: 3,322/3,946 (84.19%).
- Safety through the decision layer for the fine-tuned student has not been scored yet.

Compared with approach 2 (BERT-mini, 73.1% on the fresh set at 11.3 MB), the student remains behind on real
wording, needs one model step per output token (about 50–80 per command) and is harder to compress to 4-bit.

## Contents

```text
model-frozen/   config, tokenizer and generation config of the frozen student (weights not stored)
scripts/        evaluation on the new sets, constrained decoding, paraphrase fine-tuning and its Kaggle cell
results/        score summaries
```

Frozen student weights (not stored): `model.safetensors`, 78,821,312 bytes,
SHA-256 `50be47755916e4d92616a74f84dabbcb26445cd7c47577106a25221d7b0e5d0b`.
