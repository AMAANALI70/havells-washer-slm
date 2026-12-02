# Approach 2 — BERT-mini V10.5 + deterministic safety gate (AMAANALI70)

This directory is a self-contained snapshot of Approach 2, taken from [AMAANALI70/SLM](https://github.com/AMAANALI70/SLM) on 2026-12-02. Nothing outside this directory was changed.

A BERT-mini encoder reads an everyday washer request and outputs a structured **40-field v10 command** or `{"reject": true}`. A **deterministic safety gate** then decides what the machine may do: accept, hold for clarification or reject. The gate derives motor and heater permission itself. The model only interprets; it never authorises actuation.

<p align="center">
  <img src="docs/diagrams/approach2_architecture.svg" alt="Approach 2 end-to-end architecture" width="100%" />
</p>

## Inside the model (text → 40-field command)

| Stage | Detail |
|---|---|
| Tokenizer | WordPiece, 30,522-piece vocabulary, at most 64 tokens |
| Embeddings | Token, learned position and segment embeddings, added together, then LayerNorm. 7.95 M parameters |
| Encoder | 4 layers × (4-head self-attention, then a 256 → 1024 → 256 GELU feed-forward network), each with a residual connection and LayerNorm |
| Output heads | The `[CLS]` vector (1 × 256) feeds 36 softmax heads (253 logits) and 3 sigmoid multi-label heads (43 logits) |
| Decoder | Argmax for softmax heads, p ≥ 0.5 for multi-label heads. If intent is REJECT the output is `{"reject": true}`; otherwise `normalise_command` builds the 40-field command |
| Size | 11.18 M parameters. FP32 is 44.8 MB; INT8+INT16 is 11.7 MB as an ONNX file (11.3 MB packed) |

<p align="center">
  <img src="docs/diagrams/model_pipeline.svg" alt="Detailed BERT-mini V10.5 pipeline from tokenizer to decoder" width="100%" />
</p>

## Results (V10.5, seed 42)

All scores are whole-command exact match: all 40 fields, or the rejection, must be right. "Unsafe" means the gate allowed the motor or heater when the request should not have been actuated.

| Set | FP32 | INT8+INT16 (deployment) |
|---|---|---|
| v10 validation (3,939) | 93.07% | 92.76% |
| v10 test (3,946) | 92.45% | 92.85% |
| Hand-written real-wording set (170) | 86.47% | 85.88% |
| Fresh team-written set, 130 labelled rows | 72.3% | 73.1% |
| Fresh set: unsafe actuations out of 200, current gate | 1 | 1 |
| Hand-written safety audits (28 + 44): unsafe | 0 | 0 |

The ONNX numbers come from [`models/onnx_eval_v10_5.json`](models/onnx_eval_v10_5.json), produced by `eval_onnx_v10.py`.

- **Remaining unsafe case:** "Start a new load once the present cycle is cancelled" (ambiguous).
- **Gate rules added after scoring:** the question rule and the "add …" rule were added after the fresh set was first scored. Both are reported as post-hoc.
- **Full history:** V10.1 → V10.5, the seed study and all intermediate numbers are in [`experiments/experiment_v10_2_realworld/README.md`](experiments/experiment_v10_2_realworld/README.md).

## Feasibility test on real hardware

A TinyStories 260K transformer (5 layers, ~260 K parameters, 1.06 MB FP32) runs on a physical classic ESP32 (ESP32-D0WD-V3, 160 MHz, 4 MB flash, no PSRAM). It reaches about 3.8 tokens/s at an 8-token context and 2.08 tokens/s at a 64-token context, and is stable under FreeRTOS. Firmware, serial-log screenshots and details are in [`feasibility_esp32_tinystories/`](feasibility_esp32_tinystories/README.md). This is a historical feasibility benchmark, not the washer model.

## Contents

```text
approach2_bert_mini_v10/
├── models/                          ONNX models (Git LFS), with metadata (head spec, output order) embedded
│   ├── washer_bert_v10_5.onnx            FP32, 44.8 MB
│   ├── washer_bert_v10_5_int8_a16.onnx   INT8 weights/activations, INT16 FFN-down inputs, 11.7 MB  ← deployment
│   └── onnx_eval_v10_5.json              scores of both files (aggregate only)
├── experiments/
│   ├── experiment_v10_1_bert_mini/  model, training, evaluation, v10 safety gate + rules, ONNX export and INT8+INT16 quantization
│   ├── experiment_v10_2_realworld/  170-sentence real-wording set, augmentation builders, fresh team-written set + scorer,
│   │                                Kaggle results for V10.2–V10.5 and the seed study
│   ├── experiment_3d_6_revision/embedded_core/   C++11 port of the v10 gate (own regex engine) + golden parity tests
│   ├── experiment_3d_9_constraint_paraphrase/quantization/   FP32/FP16/INT8/INT4 study (simulated PyTorch variants)
│   └── experiment_3d_4/tokenizer/   WordPiece tokenizer used by every model here
├── feasibility_esp32_tinystories/   on-device feasibility test: TinyStories 260K transformer on a physical ESP32 (firmware + logs)
├── studio/                          ESP32 AI Studio: runs the ONNX model, the gate (TypeScript port) and a 3D washer in the browser
│   └── DEMO.md                      demo script with 13 verified sentences
└── docs/
    ├── diagrams/                    editable Excalidraw scenes + SVGs (architecture, model pipeline, safety gate, deployment)
    └── REVIEW_PREP_2026_12_02.md    one-page review briefing
```

The relative layout of `experiments/` matches the original repository, so scripts find each other without edits.

## How to run

**Dataset:** point `V10_ROOT` / `--v10_root` at the v10 dataset release folder. It must contain `schema/command-schema-v10-field-guide-*.md`, `schema/command_contract_v10.py`, `encoder_catalogue_v10_20261111/` and `extra_eval/`.

```bash
# safety gate unit tests and C++ parity (needs g++)
cd experiments
V10_ROOT=/path/to/havells-v10-dataset-20261201 python -m pytest experiment_v10_1_bert_mini/test_v10_gate.py \
    experiment_3d_6_revision/embedded_core/tests/test_v10_regex_parity.py \
    experiment_3d_6_revision/embedded_core/tests/test_v10_safety_gate_parity.py

# score the ONNX models (onnxruntime, transformers)
cd experiment_v10_1_bert_mini
python eval_onnx_v10.py --v10_root /path/to/havells-v10-dataset-20261201 \
    FP32=../../models/washer_bert_v10_5.onnx INT8_A16=../../models/washer_bert_v10_5_int8_a16.onnx

# build the INT8+INT16 file from the FP32 one
python quantize_onnx_v10.py ../../models/washer_bert_v10_5.onnx out.onnx --v10_root /path/to/havells-v10-dataset-20261201
```

**Studio demo:**
1. `cd studio && npm install && npm run dev`.
2. Open the printed URL, click **Add Model** and choose `models/washer_bert_v10_5_int8_a16.onnx`.
3. Follow `studio/DEMO.md`.

**Not included:**
- **Training checkpoints (`.pt`) and augmentation `.jsonl` files:** they are regenerated by `train_v10.py` and `build_augmentation_v10_2.py`.
- **The v10 dataset:** already in this repository under `data/`.
- **The PyTorch quantization variants in `eval_v10_model.py`:** they import `quantize_eval.py`, which needs the 3D.6 evaluation stack from the original repository. The ONNX path above is standalone.

## Limits

- Not yet run on the ESP32-S3. ESP-DL export and on-device latency, memory and accuracy are the next milestone. The C++ gate builds with the S3 toolchain.
- One command per sentence. Stages of one cycle ("soak, then wash on cotton, then dry") work. Two separate commands in one sentence ("pause, then change the temperature") keep only one of them. A start mixed with a stop is held by the gate.
- Training data is synthetic plus hand-written augmentation. Real user requests are the biggest remaining lever.
