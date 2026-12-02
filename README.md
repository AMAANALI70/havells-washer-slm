# Havells washer SLM — offline natural-language control on ESP32-S3

A small on-device language model turns everyday washer requests ("wash the bedding at 60°C with a high water
level and 1200 rpm", "pause it but don't cancel the programme") into a structured **40-field command**, and a
**deterministic decision layer** decides what the machine may actually do. The model only interprets; it never
controls hardware directly.

Target hardware: **ESP32-S3-WROOM-2 N32R16V** (32 MB flash, 16 MB PSRAM). On-device latency, memory and
accuracy on the S3 are the next milestone; no washer model has been measured on it yet.

## Pipeline (shared by every approach)

```text
Request text
   │  WordPiece / BPE tokenizer
   ▼
Model (one of the approaches below)                  ← interprets: intent, programme, load, soil,
   │                                                     temperature, spin, water, timings, options …
   ▼
Canonical v10 command  —or—  {"reject": true}        ← schema/ (40 fields, allowed values, validator)
   │
   ▼
Decision layer (decision_layer/)                     ← decides: ACCEPTED / HELD / REJECTED,
   │  device profile · machine state · ordered rules       motor and heater permission
   ▼
Machine-specific command → controller
```

Architecture rationale: [`docs/architecture.md`](docs/architecture.md). The decision layer never adds a
setting the model did not produce; it only accepts, suppresses, holds or rejects (rule list at the top of
[`decision_layer/python/v10_gate.py`](decision_layer/python/v10_gate.py)).

## Approaches

| | Approach | Model | Owner | Folder |
| --- | --- | --- | --- | --- |
| 1 | **Distilled generator** | TinyStories causal LM (19.7M params) distilled from a fine-tuned Qwen3-4B teacher; writes compact command JSON | [simran-kalkeri](https://github.com/simran-kalkeri) | [`approach1_distilled_student/`](approach1_distilled_student/README.md) |
| 2 | **BERT-mini + safety gate** | BERT-mini encoder (11.2M params) with 39 structured heads, INT8+INT16 (11.3 MB) | [AMAANALI70](https://github.com/AMAANALI70) | [`approach2_bert_mini_v10/`](approach2_bert_mini_v10/README.md) |

### Head-to-head on fresh team-written sentences

200 sentences written by the team and never used for training or tuning; 130 have gold labels and all 200
have "motor OK / heater OK" safety flags. Safety is counted after the decision layer. Whole-command exact
match: all 40 fields, or the rejection, must be right.

| Approach / model | Weights | Exact match (130) | Intent | Rejections caught | Unsafe motor starts (200) |
| --- | --- | --- | --- | --- | --- |
| 2 · BERT-mini V10.5, INT8+INT16 | 11.3 MB | **73.1%** (95) | 83.8% | 27/39 | **1** |
| 1 · TinyStories student (FP32, frozen) | 78.8 MB FP32 | 48.5% (63) | 65.4% | 28/39 | 8 |
| 1 · TinyStories student, fine-tuned on paraphrases (FP32) | 78.8 MB FP32 | 65.4% (85) | — | — | not yet scored |

Approach 2 figures are from its own evaluation (seed 42, current gate). The frozen approach 1 student was
scored through the previous gate version; the fine-tuned student's exact match comes from its training run
and its safety has not been scored yet. Scoring script:
[`evaluation/scripts/evaluate_on_teammate_fresh_set_20261202.py`](evaluation/scripts/evaluate_on_teammate_fresh_set_20261202.py);
per-request predictions are in [`evaluation/results/`](evaluation/results/).

Main lesson: **synthetic test accuracy (≈ 93%) does not transfer to real wording by itself**; augmentation
with natural phrasing is what moved the BERT encoder's fresh-set score from ≈ 55% to ≈ 73%.

**Why one encoder.** A second encoder, BERT-small (30M parameters, 4-bit quantization-aware training, 19.6 MB),
was built in parallel. With verified Qwen paraphrases it reached 94.8% on the synthetic v10 test but 70.0% on
the fresh set with 4 unsafe motor starts, against BERT-mini's 73.1% with 1 unsafe start at 11.3 MB. BERT-mini
is retained; the BERT-small work remains in the repository history (`git log -- approach3_bert_small_int4`).

## Repository layout

```text
schema/                       COMMON  v10 command contract (40 fields, allowed values, validator) + field guide
data/                         COMMON  frozen v10 splits, verified Qwen paraphrases, paraphrase pipeline
decision_layer/python/        COMMON  safety gate, rules and schema helpers used to score every approach
evaluation/                   COMMON  fresh team set, 30 hand-written requests, cross-approach scripts and results
docs/                         COMMON  architecture, dataset guide and lineage, catalogue PDF, internal log, history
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
| `docs/internal/` | Working log (`PROGRESS.md`) and project instructions (`AGENTS.md`) |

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
