# Havells washer SLM — offline natural-language control on ESP32-S3

A small on-device language model turns everyday washer requests ("wash the bedding at 60°C with a high water
level and 1200 rpm", "pause it but don't cancel the programme") into a structured **40-field command**, and a
**deterministic decision layer** decides what the machine may actually do. The model only interprets; it never
controls hardware directly.

Target hardware: **ESP32-S3-WROOM-2 N32R16V** (32 MB flash, 16 MB PSRAM). Not yet run on the S3: on-device
latency, memory and accuracy are the next milestone.

This repository combines the work of two team members:

| Area | Owner | Where |
| --- | --- | --- |
| BERT-small encoder, 4-bit quantization-aware training, Qwen-verified paraphrase augmentation, evaluation | [simran-kalkeri](https://github.com/simran-kalkeri) | `encoder/`, `augmentation/`, `evaluation/`, `results/`, `firmware/`, `schema/` |
| Decision layer (Python safety gate + C++11 embedded core), BERT-mini v10 model, real-wording rounds, fresh team-written test set, browser Studio | [AMAANALI70](https://github.com/AMAANALI70) ([original repo](https://github.com/AMAANALI70/SLM)) | `decision_layer/`, `teammate/`, `evaluation/fresh_team_set/`, `studio/`, `docs/diagrams/` |

## Pipeline

```text
Request text
   │  WordPiece tokenizer (30,522-token uncased vocabulary, shared by every model here)
   ▼
Encoder (BERT-small 4-bit, or BERT-mini INT8)        ← interprets: intent, programme, load, soil,
   │  structured heads for all 40 fields                  temperature, spin, water, timings, options …
   ▼
Canonical v10 command  —or—  {"reject": true}
   │
   ▼
Decision layer (decision_layer/)                     ← decides: ACCEPTED / HELD / REJECTED,
   │  device profile · machine state · 15 ordered rules   motor and heater permission
   ▼
Machine-specific command → controller
```

The architecture rationale is in [`docs/architecture.md`](docs/architecture.md). The decision layer
implements its "device registry · machine state · validation rules" box: it never adds a setting the model
did not produce; it only accepts, suppresses, holds or rejects (see the rule list at the top of
[`decision_layer/python/v10_gate.py`](decision_layer/python/v10_gate.py)). The C++11 port matches the Python
reference on 437 golden cases and builds with the ESP32-S3 toolchain.

## Results

All accuracies are **whole-command exact match**: every one of the 40 fields (or the rejection) must be right.

### Fresh team-written sentences (independent; scored once, through the decision layer)

200 sentences written by the team, never used for training or tuning. 130 have gold labels; all 200 have
"motor OK / heater OK" safety flags. Scoring code: [`evaluation/evaluate_on_teammate_fresh_set_20261202.py`](evaluation/evaluate_on_teammate_fresh_set_20261202.py).

| Model | Size (weights) | Exact match (130) | Intent | Rejections caught | Unsafe motor starts (200) |
| --- | --- | --- | --- | --- | --- |
| BERT-mini V10.5 (AMAANALI70, INT8+INT16) | 11.3 MB | **73.1%** | — | — | **1** |
| **BERT-small, 4-bit QAT + Qwen paraphrases** | **19.6 MB** | **70.0%** (91) | 86.2% | 30/39 | 4 |
| BERT-small, 4-bit QAT (before paraphrases) | 19.6 MB | 51.5% (67) | 68.5% | 18/39 | 5 |
| BERT-small, 4-bit post-training | 19.6 MB | 46.2% (60) | 66.2% | 15/39 | 5 |
| TinyStories distilled generator (19.7M params, FP32) | — | 48.5% (63) | 65.4% | 28/39 | 8 |

BERT-mini figures are as reported in [`docs/teammate_review_briefing.md`](docs/teammate_review_briefing.md).

### Synthetic v10 benchmark and harder sets (BERT-small)

| Model (4-bit) | v10 test /3,946 | Held-back natural rewrites /972 | Wording challenge /140 | Targeted holdout /114 |
| --- | --- | --- | --- | --- |
| Post-training 4-bit | 3,674 (93.1%) | — | 46 | 62 |
| 4-bit QAT | 3,719 (94.2%) | 661 (68.0%) | 53 | 64 |
| **4-bit QAT + Qwen paraphrases** | **3,742 (94.8%)** | **865 (89.0%)** | **64** | **64** |

How we got there (details in [`results/`](results/)):

1. **Model size was the bottleneck.** With identical data and recipe, BERT-tiny (4.5M) reached 67.6% on v10
   test, BERT-mini (11.5M) 90.6%, BERT-small (30M) 93.2% ([`results/capacity_screen_r2.json`](results/capacity_screen_r2.json)).
2. **8-bit is lossless; 4-bit needs quantization-aware training.** Training with 4-bit weights in the loop
   recovered and exceeded full precision (3,719 vs 3,679 on test), versus a matched FP32 control (3,678 at 4-bit).
3. **Synthetic accuracy did not transfer to real wording** (51.5% on the fresh set). Adding 8,554 natural
   rewrites, written offline by Qwen3-4B and kept only when the fine-tuned Qwen parser read them back as the
   exact original command, raised the fresh-set score to **70.0%** without hurting the synthetic benchmark.

### With the decision layer on our own sets

[`results/pipeline_with_gate_bert_small_qat_aug.json`](results/pipeline_with_gate_bert_small_qat_aug.json)
counts, per request, whether the model was right and what the gate decided (correct-and-accepted,
correctly refused, wrong-but-stopped, wrong-but-accepted, right-but-held). Many correct commands are
**held** by design, for example a start with no programme, until a device-default policy is decided.

## Repository map

```text
schema/            v10 command contract (40 fields, allowed values, validator) + field guide
encoder/           BERT-small model, training (capacity screen, INT4 QAT, QAT + paraphrases), INT4 export, CPU runner
  kaggle/          the exact Kaggle cells used for each run
augmentation/      Qwen paraphrase writer + parser verification (Kaggle and Modal launchers)
decision_layer/    python/ safety gate, rules, schema helpers, tests · embedded_core_cpp/ C++11 port + golden parity tests
evaluation/        fresh team set (AMAANALI70), our 30 hand-written requests, scoring scripts
results/           score summaries and model cards for every BERT-small candidate
teammate/          BERT-mini v10 training/eval/ONNX export and real-wording rounds (AMAANALI70)
firmware/          ESP32 BERT-tiny INT4 inference engine (ESP-IDF 5.5.5, earlier milestone on ESP32-WROOM-32)
studio/            browser Studio: ONNX inference, rules, gate, Web Serial link to the board (AMAANALI70)
docs/              architecture, dataset guide and lineage, diagrams, review briefing
```

## Data, models and notes (private repository)

| Path | Contents |
| --- | --- |
| `data/encoder_catalogue_v10_20261111/` | Frozen v10 splits: 29,880 train, 3,939 validation, 3,946 test, with manifest and hashes |
| `data/qwen_paraphrases_20261202/` | 8,554 parser-verified paraphrases + 1,652 refusals; `aug_val.jsonl` is the 972-row held-back set |
| `models/bert-small-v10-int4qat-aug-20261202/` | **Current best**: `model-int4.safetensors` (19.6 MB packed INT4), config, tokenizer, INT4 manifest, per-request predictions |
| `models/bert-small-v10-int4qat-20261201/`, `models/bert-small-v10-6ep-20261201/` | Earlier BERT-small candidates (packed INT4 + configs and predictions) |
| `models/tinystories-student-frozen/` | Config and tokenizer of the distilled TinyStories generator (19.7M params) used for comparison |

**Full-precision weights are not stored here** (about 120 MB each). They exist and can be shared on request:

| Model | FP32 file | SHA-256 |
| --- | --- | --- |
| BERT-small INT4 QAT + paraphrases (current best) | `model.safetensors`, 119,996,700 bytes | `ca686d82b3a57de33fdad8c02a207870228f7c626c741afd2a271635b7fa1fe1` |
| BERT-small INT4 QAT | `model.safetensors`, 119,996,700 bytes | `3c6fbad5267408d546ee09422b93c4e3feadbf9715aeed8d8668e0adda64e643` |
| BERT-small 6 epochs (post-training INT4) | `model.safetensors`, 119,996,700 bytes | `4f8ad6afd7f38eb30b6e8d3bc3465c94feadef018b2e86191ac791914cbdab5c` |
| TinyStories student | `model.safetensors`, 78,821,312 bytes | `50be47755916e4d92616a74f84dabbcb26445cd7c47577106a25221d7b0e5d0b` |

The packed INT4 files are what the device uses; `encoder/export_encoder_int4_20261201.py` unpacks them for
evaluation, so every reported INT4 score can be reproduced from this repository alone.
| `docs/Lloyd-Washing-Machine-Catalogue.pdf` | Source catalogue used to build the command schema and synthetic data |
| `docs/internal/` | Full working log (`PROGRESS.md`) and project instructions (`AGENTS.md`) |

Weight files and the PDF are stored with **Git LFS**: run `git lfs install` before cloning.
The BERT-mini ONNX models are not in this repository; see the original repository above.

## Honest limits

- **Not yet measured on the ESP32-S3.** The 19.6 MB 4-bit size and the 11.3 MB BERT-mini size are weight
  sizes, not on-device measurements.
- **About 30% of fresh real-wording commands are not fully right.** Remaining confusions are "set vs start"
  ("add a 15-minute soak", "turn on the gentle-care option"), negations ("don't spin", "aren't delicate"),
  self-corrections and some questions. The decision layer stops most but not all of these.
- **Some requests are not representable in the v10 schema** ("below 1000 rpm", "water level 5", 3000 rpm);
  the model is meant to report what was said and the decision layer to handle limits, which needs a
  schema extension for raw values and comparisons.
- Training data is synthetic. Collecting real user requests is the largest remaining lever.

## Next steps

1. ESP-DL / firmware export of the chosen model; on-device latency, memory and accuracy on the N32R16V.
2. Combine both members' real-wording augmentation; targeted data for negation, self-correction and
   "set vs start".
3. Schema extension for raw values and comparisons, handled by the decision layer.
4. Collect and label real user requests; keep a fresh team-written set for single-use evaluation.
