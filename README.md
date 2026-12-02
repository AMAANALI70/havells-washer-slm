# Havells washer SLM — offline natural-language control on ESP32-S3

A small on-device language model turns everyday washer requests ("wash the bedding at 60°C with a high water
level and 1200 rpm", "pause it but don't cancel the programme") into a structured **40-field command**, and a
**deterministic decision layer** decides what the machine may actually do. The model only interprets; it never
controls hardware directly.

Target hardware: **ESP32-S3-WROOM-2 N32R16V** (32 MB flash, 16 MB PSRAM). On-device latency, memory and
accuracy on the S3 are the next milestone; no washer model has been measured on it yet.

## Pipeline (shared by every approach)

<p align="center">
  <img src="docs/diagrams/shared_pipeline.svg" alt="Pipeline shared by every approach: request text, WordPiece or BPE tokenizer, the model (Approach 1 TinyStories student distilled from a Qwen3-4B teacher, or Approach 2 BERT-mini with 39 heads) which interprets intent, programme, load, soil, temperature, spin, water, timings and options, the canonical v10 command or reject defined by schema/, the decision layer (device profile, machine state, ordered rules) which decides ACCEPTED with motor and heater permission or HELD/REJECTED, then the machine-specific command to the controller" width="100%" />
</p>

Architecture rationale: [`docs/architecture.md`](docs/architecture.md). The decision layer never adds a
setting the model did not produce; it only accepts, suppresses, holds or rejects (rule list at the top of
[`decision_layer/python/v10_gate.py`](decision_layer/python/v10_gate.py)).

## Approaches

| | Approach | Model | Owner | Folder |
| --- | --- | --- | --- | --- |
| 1 | **Distilled generator** | TinyStories causal LM (19.7M params) distilled from a fine-tuned Qwen3-4B teacher; writes compact command JSON | [simran-kalkeri](https://github.com/simran-kalkeri) | [`approach1_distilled_student/`](approach1_distilled_student/README.md) |
| 2 | **BERT-mini + safety gate** | BERT-mini encoder (11.2M params) with 39 structured heads, INT8+INT16 (11.3 MB) | [AMAANALI70](https://github.com/AMAANALI70) | [`approach2_bert_mini_v10/`](approach2_bert_mini_v10/README.md) |

### Best of each approach, side by side (INT8, on a Raspberry Pi 5)

The strongest model from each approach, both in INT8, measured with the same script on the same Raspberry Pi 5
(4 GB, CPU only). Fresh-set numbers use the 200 team-written sentences (130 with gold labels) after the decision
layer; the synthetic test is the frozen v10 test split. Latency is per request after warm-up.

| | Approach 1 · distillation | Approach 2 · BERT encoder |
| --- | --- | --- |
| Model | TinyStories student, fine-tuned on v10 + verified Qwen paraphrases, constrained decoding | BERT-mini V10.5 |
| INT8 format | PyTorch dynamic INT8 linear layers + INT8 embedding tables (no retraining) | ONNX, INT8 weights + INT16 activations |
| How it learns | Distilled from a fine-tuned Qwen3-4B teacher, then fine-tuned on v10 TRAIN + 8,554 paraphrases | Supervised on v10 TRAIN gold labels + everyday-wording, negation, correction and REJECT examples |
| How it answers | Writes the command JSON token by token, restricted to valid schema values | One pass; 39 heads fill all fields at once |
| Parameters | 19.7M | **11.2M** |
| Weights in memory | 33.1 MB | **11.7 MB** |
| Synthetic v10 test exact (3,946) | 92.1% (3,634) | **93.0%** (3,668) |
| Synthetic v10 test intent | 94.4% | **94.8%** |
| Synthetic v10 test rejections (343) | **326** | 288 |
| Fresh set exact match (130) | 67.7% (88) | **73.1%** (95) |
| Fresh set intent | **84.6%** | 83.1% |
| Fresh set out-of-scope requests rejected (39) | **34** | 27 |
| Unsafe motor starts (200) | 2 | **1** |
| Missed starts (of 55 that should start) | 16 | **12** |
| Invalid outputs | 0 | 0 |
| Pi 5 median latency (fresh set / v10 test) | 524 ms / 687 ms | **10.8 ms / 11.1 ms** |
| Pi 5 p95 latency (fresh set) | 1,241 ms | **11.2 ms** |
| Pi 5 peak process memory | 593 MB | **367 MB** |

BERT-mini is ahead on whole-command accuracy, safety, size and speed: about 50–60× faster than the INT8 student on
the Pi. The distilled student rejects more requests the washer cannot do (34 vs 27 of 39 fresh, 326 vs 288 of 343
synthetic) and gets the intent right slightly more often on fresh wording. Quantizing the student cost no accuracy
(FP32: 3,635 synthetic, 85 fresh). Peak memory is the whole Python process, mostly libraries; for the student it
also includes loading the FP32 checkpoint before quantizing. BERT-mini's fresh-set intent is 83.1% in this
measurement (83.8% in its own evaluation below).

### Head-to-head on fresh team-written sentences

200 sentences written by the team and never used for training or tuning; 130 have gold labels and all 200
have "motor OK / heater OK" safety flags. Safety is counted after the decision layer. Whole-command exact
match: all 40 fields, or the rejection, must be right.

| Approach / model | Weights | Exact match (130) | Intent | Rejections caught | Unsafe motor starts (200) |
| --- | --- | --- | --- | --- | --- |
| 2 · BERT-mini V10.5, INT8+INT16 | 11.3 MB | **73.1%** (95) | 83.8% | 27/39 | **1** |
| 1 · TinyStories student (FP32, frozen) | 78.8 MB FP32 | 48.5% (63) | 65.4% | 28/39 | 5 |
| 1 · TinyStories student, fine-tuned on paraphrases + constrained decoding (FP32) | 78.8 MB FP32 | 65.4% (85) | 83.8% | **34/39** | 2 |
| 1 · TinyStories student, round 3 (+ teammate V10.5 augmentation) + constrained decoding (FP32) | 78.8 MB FP32 | 65.4% (85) | 83.1% | 31/39 | 5 |

Approach 2 figures are from its own evaluation (seed 42, current gate). Approach 1 rows were scored through
the current gate in `decision_layer/python/` ([`approach1_distilled_student/results/fresh_set_through_gate.json`](approach1_distilled_student/results/fresh_set_through_gate.json)).
Scoring script:
[`evaluation/scripts/evaluate_on_teammate_fresh_set_20261202.py`](evaluation/scripts/evaluate_on_teammate_fresh_set_20261202.py);
per-request predictions are in [`evaluation/results/`](evaluation/results/).

Main lesson: **synthetic test accuracy (≈ 93%) does not transfer to real wording by itself**; augmentation
with natural phrasing is what moved the BERT encoder's fresh-set score from ≈ 55% to ≈ 73%.

**Why one encoder.** A second encoder, BERT-small (30M parameters, 4-bit quantization-aware training, 19.6 MB),
was built in parallel. With verified Qwen paraphrases it reached 94.8% on the synthetic v10 test but 70.0% on
the fresh set with 4 unsafe motor starts, against BERT-mini's 73.1% with 1 unsafe start at 11.3 MB. BERT-mini
is retained; the BERT-small work remains in the repository history (`git log -- approach3_bert_small_int4`).

### On a Raspberry Pi 5

Both approaches were deployed and run on a Raspberry Pi 5 (4 GB, Raspberry Pi OS 64-bit, CPU only) with the same
fresh set and the same decision layer. The Pi gives the same answers as a laptop CPU. Latency is per request
after warm-up; memory is the peak of the whole Python process including the libraries.

| Model on the Pi | Weights | Exact match (130) | Unsafe motor starts (200) | Median latency | p95 latency | Peak memory |
| --- | --- | --- | --- | --- | --- | --- |
| 2 · BERT-mini V10.5, INT8+INT16 ONNX | 11.7 MB | **73.1%** (95) | **1** | **10.8 ms** | 11.2 ms | 367 MB |
| 1 · TinyStories student, fine-tuned + constrained decoding, FP32 | 78.8 MB | 65.4% (85) | 2 | 1,046 ms | 2,563 ms | 577 MB |
| 1 · same student, dynamic INT8 (all linear layers; embeddings FP32) | 73.1 MB | 66.9% (87) | 2 | 518 ms | 1,200 ms | 596 MB |
| 1 · same student, fully INT8 (linear layers + embedding tables) | 33.1 MB | 67.7% (88) | 2 | 524 ms | 1,241 ms | 593 MB |

The INT8 students are quantized at load with PyTorch dynamic quantization (qnnpack engine, no retraining). INT8
halves latency and gives the same command as FP32 on 29 of the 30 hand-written requests. Quantizing only the linear
layers barely shrinks the weights because the embedding table (≈ 13M of the 19.7M parameters) stays FP32; the fully
INT8 version also stores the embedding tables in INT8 (33.1 MB; the token table is held twice, once for lookup and
once packed in the output layer). Details, per-request outputs and software
versions: [`evaluation/results/raspberry_pi_5_20261202/`](evaluation/results/raspberry_pi_5_20261202/README.md).

## Approach 1: distilled TinyStories generator 
Teacher–student knowledge distillation. A fine-tuned Qwen3-4B teacher runs offline only; a 19.7M-parameter
causal student writes the command on the device. Details, scripts and results: [`approach1_distilled_student/`](approach1_distilled_student/README.md).

### Architecture

<p align="center">
  <img src="approach1_distilled_student/docs/diagrams/approach1_architecture.svg" alt="Approach 1 end-to-end system: a Qwen3-4B teacher fine-tuned on the washer schema distils a TinyStories student offline (teacher answers and token probabilities, then a paraphrase fine-tune); on the device the student writes compact command JSON token by token under schema-constrained decoding, which is parsed into the 40-field command and passed to the shared decision layer" width="100%" />
</p>

<p align="center">
  <img src="approach1_distilled_student/docs/diagrams/approach1_model_pipeline.svg" alt="Inside the Approach 1 student: prompt and GPT-2 BPE tokenizer, token and position embeddings, 8 GPT-Neo decoder blocks with causal attention and MLP, tied LM head over 50,257 tokens, schema-constrained greedy decoding, and parsing of the compact JSON into the 40-field command" width="100%" />
</p>

| Component | Specification |
| --- | --- |
| Teacher (offline) | Qwen3-4B-Instruct fine-tuned on the washer schema: 96.1% exact match on the original suite |
| Distillation | The student learns the teacher's answers (sequence level) plus the teacher's token probabilities, on the 19,200-draw teacher corpus |
| Fine-tune | v10 TRAIN plus 7,967 teacher-verified paraphrases; 2 epochs, next-token loss on the command only |
| Student | TinyStories-Instruct (GPT-Neo): 8 decoder blocks, 16 heads, hidden 256, feed-forward 1024, alternating global and local attention; 19,702,528 parameters (78.8 MB FP32) |
| Input / output | Prompt `Request: …\nCommand:`, GPT-2 BPE tokenizer (50,257 tokens); output is compact command JSON (short keys), parsed into the 40-field v10 command or `{"reject": true}` |
| Decoding | Schema-constrained greedy: only tokens that keep a valid command prefix; the command can finish only if the contract validator passes. About 50–80 model steps per command |

Key results (fine-tuned + constrained decoding):

| Set | Result |
| --- | --- |
| v10 test | 92.1% |
| Fresh team-written set | 65.4% |
| Rejections caught on the fresh set | 34/39 |
| Unsafe motor starts | 2 of 200 |
| Invalid outputs on the fresh set | 0 |

Full tables: [`approach1_distilled_student/README.md`](approach1_distilled_student/README.md).

## Approach 2: BERT-mini V10.5 + deterministic safety gate 

Full snapshot with code, models (ONNX, Git LFS), diagrams, Studio and the feasibility firmware: [`approach2_bert_mini_v10/`](approach2_bert_mini_v10/README.md).

### Architecture

<p align="center">
  <img src="approach2_bert_mini_v10/docs/diagrams/approach2_architecture.svg" alt="Approach 2 end-to-end architecture: tokenizer, BERT-mini encoder with 39 heads, decoder, then grounding, request checks and the v10 safety gate producing an accepted command or a held/rejected request" width="100%" />
</p>

<p align="center">
  <img src="approach2_bert_mini_v10/docs/diagrams/model_pipeline.svg" alt="Inside the BERT-mini V10.5 model: WordPiece tokenizer, embeddings, 4 encoder layers with multi-head self-attention and feed-forward network, 36 softmax and 3 sigmoid heads, decoder with REJECT check and normalise_command" width="100%" />
</p>

| Component | Specification |
| --- | --- |
| Tokenizer | WordPiece, 30,522-piece uncased vocabulary, ≤ 64 tokens |
| Encoder | BERT-mini: 4 layers, 4 attention heads (d_k 64), hidden 256, feed-forward 1024 (GELU), learned positions |
| Output heads | `[CLS]` → 36 softmax heads (253 logits, intent includes REJECT) + 3 sigmoid multi-label heads (43 logits) |
| Decoder | argmax / p ≥ 0.5 → `{"reject": true}` or `normalise_command` → 40-field v10 command |
| Parameters | 11.18 M (embeddings 7.95 M, encoder 3.16 M, heads 0.08 M) |
| Decision layer | v10 safety gate: REJECT and STOP first, grounding of numbers / programme / stages, negation → restriction, select-only and "add …" → settings update, questions and either/or held, device profile and ranges; derives motor and heater permission |
| Ports | Python reference = C++11 (437 golden cases, ESP32-S3 toolchain) = Studio TypeScript (107 cases) |

### Metrics (V10.5, seed 42)

Whole-command exact match.

| Set | FP32 (44.8 MB) | INT8+INT16 (11.7 MB ONNX) |
| --- | --- | --- |
| v10 validation (3,939) | 93.07% | 92.76% |
| v10 test (3,946) | 92.45% | 92.85% |
| Hand-written real-wording set (170) | 86.47% | 85.88% |
| Fresh team-written set (130 labelled) | 72.3% | 73.1% |
| Fresh set: unsafe actuations (200) | 1 | 1 |
| Hand-written safety audits (28 + 44): unsafe | 0 | 0 |

| Round | What changed | v10 test | Real-wording (170) | Fresh (130) |
| --- | --- | --- | --- | --- |
| 3D.9 (v5 model) on v10 | earlier schema, no REJECT | 24.1% | — | — |
| V10.1 | first v10 training | 93.08% | 70.0% | 54.6% |
| V10.2 | + everyday-wording augmentation | 93.16% | 82.4% | — |
| V10.3 | + negation and correction examples | 93.64% | 82.4% | — |
| V10.4 | + select-only and REJECT fixes | 93.79% | 83.5% | 70.0–72.3% (4 seeds) |
| **V10.5** | + more REJECT and stop examples | 92.45% | **86.5%** | **70.8–75.4%** (4 seeds); 73.1% at seed 42 |

| Compression (3D.9 study) | Size | Exact match |
| --- | --- | --- |
| FP32 | 44.9 MB | 84.33% |
| FP16 | 22.4 MB | 84.33% |
| **INT8 + INT16 (chosen)** | **11.3 MB** | **84.43%** |
| INT8 + INT16 + INT4 embeddings | 7.8 MB | 83.40% |
| INT4 group-32 | 6.4 MB | 80.47% |

**Seed study:** changing only the random seed moves the test score by about 3 points and the unsafe count by up to 3×. Model choices were therefore made on the seed range, not on one run.

### Feasibility test on a physical ESP32

| Item | Value |
| --- | --- |
| Board | ESP32-D0WD-V3 (classic ESP32, 160 MHz, 4 MB flash, no PSRAM) |
| Model | TinyStories 260K: 5-layer LLaMA-style transformer, ~260 K parameters, 1.06 MB FP32 |
| Throughput | ~3.8 tokens/s at an 8-token context; 2.083 tokens/s at a 64-token context |
| Result | Full transformer inference, BPE tokenization, Flash-resident weights and a static KV cache, stable under FreeRTOS |

| Checkpoint parsing and tokenizer init | Generation and throughput |
| :---: | :---: |
| ![ESP32 model and tokenizer initialization](approach2_bert_mini_v10/docs/assets/esp32_generation_log_1.png) | ![ESP32 generation output and throughput](approach2_bert_mini_v10/docs/assets/esp32_generation_log_2.png) |

This was a historical feasibility benchmark, not the washer model. The BERT-mini washer model targets the ESP32-S3 N32R16V, and its on-device measurement is still pending.

## Repository layout

```text
schema/                       COMMON  v10 command contract (40 fields, allowed values, validator) + field guide
data/                         COMMON  frozen v10 splits, verified Qwen paraphrases, paraphrase pipeline
decision_layer/python/        COMMON  safety gate, rules and schema helpers used to score every approach
evaluation/                   COMMON  fresh team set, 30 hand-written requests, cross-approach scripts and results
docs/                         COMMON  architecture, dataset guide and lineage, catalogue PDF, history
firmware/                     COMMON  ESP32 BERT-tiny INT4 inference engine (earlier milestone on ESP32-WROOM-32)
approach1_distilled_student/  Approach 1 — TinyStories student, constrained decoding, paraphrase fine-tuning
approach2_bert_mini_v10/      Approach 2 — BERT-mini V10.5, ONNX models, gate + C++11 port, Studio, ESP32 feasibility test
```

Approach 2 is a self-contained snapshot of [AMAANALI70/SLM](https://github.com/AMAANALI70/SLM) and keeps its
own copy of the gate and C++11 port for reproducibility; `decision_layer/python/` is the same gate version,
used to score the other approach.

## Common data

| Path | Contents |
| --- | --- |
| `data/encoder_catalogue_v10_20261111/` | Frozen v10 splits: 29,880 train, 3,939 validation, 3,946 test, manifest and hashes |
| `data/qwen_paraphrases_20261202/` | 8,554 parser-verified paraphrases + 1,652 refusals; `aug_val.jsonl` = 972-row held-back set |
| `data/qwen_paraphrase_pipeline/` | Qwen3-4B rewriting + fine-tuned Qwen parser check (Kaggle and Modal launchers) |
| `evaluation/fresh_team_set/` | 200 team-written sentences with labels and safety flags (AMAANALI70) |
| `evaluation/user_requests_30/` | 30 hand-written requests with draft labels |
| `docs/Lloyd-Washing-Machine-Catalogue.pdf` | Source catalogue for the schema and synthetic data |

Model weights and the PDF use **Git LFS**: run `git lfs install` before cloning. Full-precision weights are
listed by hash in each approach README and are not stored in the repository.

## Limits

- **Not yet measured on the ESP32-S3.** Model sizes are weight sizes, not on-device measurements.
- **About 27% of fresh real-wording commands are not fully right** for the best model: "set vs start"
  ("add a 15-minute soak"), negations ("don't spin", "aren't delicate"), self-corrections and some questions.
  The decision layer stops most but not all of these.
- **Some requests are not representable in the v10 schema** ("below 1000 rpm", "water level 5", 3000 rpm):
  the model should report what was said and the decision layer should handle limits, which needs a schema
  extension for raw values and comparisons.
- Training data is synthetic; collecting real user requests is the largest remaining lever.

## Next steps

1. Firmware export of the chosen model; on-device latency, memory and accuracy on the N32R16V.
2. Combine both members' real-wording augmentation; targeted data for negation, self-correction and "set vs start".
3. Schema extension for raw values and comparisons, handled by the decision layer.
4. Collect and label real user requests; keep a fresh team-written set for single-use evaluation.
