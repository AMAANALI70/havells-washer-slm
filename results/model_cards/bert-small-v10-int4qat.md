# Candidate: BERT-small, INT4 quantization-aware training (2026-12-01)

Current best 4-bit candidate. The earlier post-training-quantized candidate is
kept unchanged in `../bert-small-v10-6ep-20261201/`.

- Source: Kaggle private notebook `simrankalkeri/encoder-int4-qat-20261201`,
  Version 2; archive `kaggle-backups/encoder-capacity-20261201/encoder_int4_qat_20261201_outputs.zip`
  (SHA-256 d3695917316c3eb9fb49c9c52635906a4ed7524f1f7f627eeaec1df46db7f5e6).
- Parent: `../bert-small-v10-6ep-20261201/model.safetensors` (SHA-256 4f8ad6af…).
- Training: 2 further epochs (1,868 updates) on frozen v10 TRAIN, seed 20261201,
  encoder LR 2e-5, head LR 2e-4, hard25 loss, rowwise INT4 fake quantization of the
  28 encoder matrices with a straight-through estimator; epoch 2 selected on INT4
  validation. Runner: `model/train_encoder_int4_qat_20261201.py`. A matched FP32
  continuation (control arm in the same archive) scored 3,631 / 3,678 at INT4.
- `model.safetensors` = FP32 master weights (SHA in `report.json`);
  `model-int4.safetensors` = packed INT4 export (19,625,516 bytes,
  SHA-256 7488e01e6309640bf3bfe2a21b8dea3378d58e4d6eaa48457c71d0d870fdf684),
  format described in `int4-manifest.json` and `model/export_encoder_int4_20261201.py`.

Whole-command exact match:

| Variant | Train sample /4,000 | Validation /3,939 | Test /3,946 | Holdout /114 | Challenge /140 |
| --- | --- | --- | --- | --- | --- |
| FP32 | — | 3,683 | 3,698 | 66 | 53 |
| INT8 (host PTQ) | — | 3,684 | 3,703 | 65 | 53 |
| INT4 | 3,961 (99.0%) | 3,663 (93.0%) | 3,719 (94.2%) | 64 (56.1%) | 53 (37.9%) |

The packed INT4 file was unpacked on CPU: test reproduced 3,719/3,946 and matched
all 3,946 Kaggle INT4 predictions. The train sample is a fixed random 4,000 TRAIN
rows (seed 20261201).

Not established: ESP32-S3 build, memory mapping, firmware parity or latency, or
real-user accuracy. Test has been viewed after several runs; a fresh held-out set
is needed for a final claim.
