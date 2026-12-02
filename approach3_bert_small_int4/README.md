# Approach 3 — BERT-small 4-bit encoder with verified Qwen paraphrases (simran-kalkeri)

A pretrained BERT-small encoder (google/bert_uncased_L-4_H-512_A-8, 4 layers, hidden 512, 30M parameters
with heads) reads the request and predicts all 40 schema-10 fields directly with structured heads (intent,
programme and source, load, soil, stain, temperature, spin, water, durations via span pointers, options,
constraints), or a rejection. Weights are packed to rowwise 4-bit (19.6 MB) after quantization-aware training.
Uses the common `schema/`, `data/` and `decision_layer/`.

## Results (whole-command exact match, 4-bit)

| Model | v10 test /3,946 | Held-back natural rewrites /972 | Wording challenge /140 | Targeted holdout /114 | Fresh team set /130 |
| --- | --- | --- | --- | --- | --- |
| Post-training 4-bit (`models/bert-small-v10-6ep-20261201`) | 3,674 (93.1%) | — | 46 | 62 | 60 (46.2%) |
| 4-bit QAT (`models/bert-small-v10-int4qat-20261201`) | 3,719 (94.2%) | 661 (68.0%) | 53 | 64 | 67 (51.5%) |
| **4-bit QAT + Qwen paraphrases (`models/bert-small-v10-int4qat-aug-20261202`)** | **3,742 (94.8%)** | **865 (89.0%)** | **64** | **64** | **91 (70.0%)** |

How we got there (summaries in [`results/`](results/)):

1. **Model size was the bottleneck.** Same data and recipe: BERT-tiny (4.5M) 67.6% on v10 test, BERT-mini
   (11.5M) 90.6%, BERT-small (30M) 93.2% ([`results/capacity_screen_r2.json`](results/capacity_screen_r2.json)).
2. **8-bit is lossless; 4-bit needs quantization-aware training.** Training with 4-bit weights in the loop beat
   full precision (3,719 vs 3,679), while a matched FP32 continuation scored 3,678 at 4-bit.
3. **Synthetic accuracy did not transfer to real wording** (51.5% on the fresh set). Adding 8,554 natural
   rewrites, written offline by Qwen3-4B and kept only when the fine-tuned Qwen parser read them back as the
   exact original command, raised it to **70.0%** without hurting the synthetic benchmark.

[`results/pipeline_with_gate_bert_small_qat_aug.json`](results/pipeline_with_gate_bert_small_qat_aug.json)
counts, per request, what the decision layer did with each prediction (correct-and-accepted, correctly
refused, wrong-but-stopped, wrong-but-accepted, right-but-held).

## Contents

```text
encoder/          model, data pipeline, losses, training runners (capacity screen, INT4 QAT, QAT + paraphrases),
                  INT4 export/verification, CPU runner for free-text requests
  kaggle/         the exact Kaggle cells used for each run
models/           three candidates: packed INT4 weights (Git LFS), config, tokenizer, INT4 manifest, report,
                  per-request predictions; the current best also keeps its training mix
results/          score summaries and model cards
```

## Full-precision weights (not stored here)

| Model | FP32 file | SHA-256 |
| --- | --- | --- |
| INT4 QAT + paraphrases (current best) | `model.safetensors`, 119,996,700 bytes | `ca686d82b3a57de33fdad8c02a207870228f7c626c741afd2a271635b7fa1fe1` |
| INT4 QAT | `model.safetensors`, 119,996,700 bytes | `3c6fbad5267408d546ee09422b93c4e3feadbf9715aeed8d8668e0adda64e643` |
| 6 epochs (post-training INT4) | `model.safetensors`, 119,996,700 bytes | `4f8ad6afd7f38eb30b6e8d3bc3465c94feadef018b2e86191ac791914cbdab5c` |

The packed INT4 files are what the device uses; `encoder/export_encoder_int4_20261201.py` unpacks them, so
every reported INT4 score can be reproduced from this repository.
