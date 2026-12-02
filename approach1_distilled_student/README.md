# Approach 1 — distilled TinyStories generator (simran-kalkeri)

A Qwen3-4B-Instruct model was fine-tuned on the washer schema (96.1% exact match on the original suite) and
used as a teacher. A small causal student (TinyStories-Instruct, 19.7M parameters) was then trained with the
teacher's answers and probability distillation to write the compact command JSON after the prompt
`Request: …\nCommand:`. The output is parsed into the 40-field v10 command and passed to the common
decision layer.

## Results of the frozen student (FP32, no compression)

| Set | Exact match |
| --- | --- |
| Original synthetic suite (historical, earlier labels) | 3,322/3,946 (84.19%) |
| Fresh team-written set (130 labelled, common evaluation) | 63 (48.5%), 27 invalid outputs on 200 |
| Held-back natural rewrites (972) | 604 (62.1%) |
| Wording challenge (140) / targeted holdout (114) | 65 / 52 |

Compared with the encoder approaches it produces more malformed outputs, needs one model step per output
token (about 50–80 per command) and is harder to compress to 4-bit.

## Improvements in progress

- **Schema-constrained decoding** ([`scripts/student_constrained_decoding_20261202.py`](scripts/student_constrained_decoding_20261202.py)):
  at every step only tokens that keep the output a valid prefix of a well-formed v10 command are allowed, and a
  command can only finish if it passes the full contract validator. No retraining.
- **Fine-tuning on the verified Qwen paraphrases** ([`scripts/train_student_paraphrases_20261202.py`](scripts/train_student_paraphrases_20261202.py),
  Kaggle cell alongside): v10 train + the verified Qwen paraphrases in `data/qwen_paraphrases_20261202/`, with a held-back split.

## Contents

```text
model-frozen/   config, tokenizer and generation config of the frozen student (weights not stored)
scripts/        evaluation on the new sets, constrained decoding, paraphrase fine-tuning and its Kaggle cell
results/        score summaries
```

Frozen student weights (not stored): `model.safetensors`, 78,821,312 bytes,
SHA-256 `50be47755916e4d92616a74f84dabbcb26445cd7c47577106a25221d7b0e5d0b`.
