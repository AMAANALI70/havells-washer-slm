# Candidate: BERT-small structured encoder, v10, 6 epochs (2026-12-01)

Saved as the current deployment candidate. Replace only if a later model
improves accuracy under the same evaluation.

- Source: Kaggle private notebook `simrankalkeri/encoder-capacity-screen-20261201`,
  Version 2 (scriptVersionId 376611337); archive
  `kaggle-backups/encoder-capacity-20261201/encoder_capacity_r2_20261201_outputs.zip`
  (SHA-256 f73ce1e479f7b840f3921c0d058b260d86ea4a1c9915111bda09e7882c413882).
- Backbone: google/bert_uncased_L-4_H-512_A-8 @606e4d55252882ac25ba1f1d1a182075830f5a90
  (4 layers, hidden 512), fresh schema-10 heads for all 40 fields; tokenizer =
  the 30,522-token uncased vocabulary identical to BERT-tiny's.
- Training: frozen `data/encoder_catalogue_v10_20261111` TRAIN only, seed 20261111,
  batch 32, 6 epochs (5,604 updates), encoder LR 1e-4, hard25 option loss;
  epoch 6 selected on validation. Runner: `model/train_encoder_capacity_r2_20261201.py`.
- 29,995,871 parameters.

| File | Contents |
| --- | --- |
| `model.safetensors` | FP32 master weights (120.0 MB), SHA in `report.json` |
| `model-int4.safetensors` | Packed rowwise INT4 export (19,625,516 bytes); see `int4-manifest.json` |
| `config.json`, `tokenizer*.json` | Backbone config and tokenizer |
| `report.json`, `quantization.json` | Training report and FP32/INT8/INT4 scores |
| `eval-*.jsonl`, `test-predictions.jsonl` | Per-request predictions from the Kaggle run |
| `int4-verification-test.json` | Local CPU check of the packed INT4 file |

Whole-command exact match:

| Variant | Validation /3,939 | Test /3,946 | Holdout /114 | Challenge /140 |
| --- | --- | --- | --- | --- |
| FP32 | 3,651 | 3,679 | 70 | 53 |
| INT8 (host PTQ) | 3,651 | 3,683 | 70 | 54 |
| INT4 (host PTQ) | 3,624 | 3,674 | 62 | 46 |

INT4 export: `model/export_encoder_int4_20261201.py` quantizes the 28 encoder
matrices (28,735,488 parameters) per row, scale = max|row|/7, integers in
[-8, 7], low nibble first; all other tensors FP32. Unpacking it on CPU and
re-scoring test reproduced 3,674/3,946 and matched all 3,946 Kaggle INT4
predictions exactly.

Not established: ESP32-S3 build, memory mapping, firmware parity or latency.
INT4 here is post-training quantization; QAT may change these numbers.
