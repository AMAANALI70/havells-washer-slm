# Candidate: BERT-small, INT4 QAT + verified Qwen paraphrases (2026-12-02)

Current best candidate for natural wording. The two earlier candidates are kept
unchanged in `../bert-small-v10-6ep-20261201/` (PTQ) and
`../bert-small-v10-int4qat-20261201/` (QAT, the parent of this model).

- Source: Kaggle private notebook `simrankalkeri/encoder-aug-qat-20261202`, Version 2
  (scriptVersionId 376936216); archive
  `kaggle-backups/encoder-capacity-20261201/encoder_aug_qat_20261202_outputs.zip`
  (SHA-256 81ba13f6322d3d22c47a1d5a967f6829d6a114cfcc26734404180524a25f40ae).
- Parent: `../bert-small-v10-int4qat-20261201/model.safetensors` (SHA-256 3c6fbad5…).
- Training data: frozen v10 TRAIN (29,880) + 7,850 verified Qwen paraphrases/refusals
  = 37,730 rows (`augment-mixed.jsonl`: all 8,554 parser-verified paraphrases plus
  400 distinct unsafe/impossible-value refusals; source
  `data/qwen_paraphrases_20261202/paraphrases.jsonl`, SHA 5e870fa0…). About 10% of
  paraphrase source ids (972 rows, `data/qwen_paraphrases_20261202/aug_val.jsonl`) were
  held out and never trained on; 132 rows were dropped for uncovered duration targets.
- Recipe: 2 epochs (2,360 updates) INT4 QAT with straight-through estimator, seed
  20261201, encoder LR 2e-5, head LR 2e-4, hard25 loss; epoch 2 selected on INT4
  (validation + held-back paraphrases). Runner `model/train_encoder_int4_qat_aug_20261201.py`.
- `model.safetensors` FP32 master (SHA ca686d82…, see `report.json`);
  `model-int4.safetensors` packed INT4 (19,625,516 bytes,
  SHA-256 1e44cd68dbabb9ded4d3fa9f1d46fa2b48262f7a2ffad187ff90874b4e013fe6).

Whole-command exact match:

| Variant | Validation /3,939 | Test /3,946 | Holdout /114 | Challenge /140 | Held-back paraphrases /972 | User 30 (draft labels) |
| --- | --- | --- | --- | --- | --- | --- |
| FP32 | 3,689 | 3,742 | 63 | 63 | 848 | 7 |
| INT8 (host PTQ) | 3,694 | 3,741 | 64 | 63 | 848 | 8 |
| INT4 | 3,659 | 3,742 (94.8%) | 64 | 64 | 865 (89.0%) | 11 |

Parent (INT4) on the same sets: validation 3,663, test 3,719, holdout 64,
challenge 53, held-back paraphrases 661 (68.0%, measured locally), user 30: 9.

The packed INT4 file was unpacked on CPU: test reproduced 3,742/3,946 and matched
all 3,946 Kaggle INT4 predictions.

Caveats: held-back paraphrases reword meanings whose original TRAIN sentence was
trained on. User-30 labels are assistant drafts pending review. Not established:
ESP32-S3 build, memory mapping, firmware parity, latency or real-user accuracy.
