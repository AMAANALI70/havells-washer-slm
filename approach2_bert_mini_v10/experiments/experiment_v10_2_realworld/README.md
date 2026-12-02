# Exp V10.2 / V10.3 — real-wording test set + augmentation (2026-12-02)

Goal: close V10.1's gap on everyday wording without losing safety. Everything ran on Kaggle; the v10 test split was scored once per model, and model choices were made on validation.

## What was built

| File | Purpose |
|---|---|
| `build_realworld_set.py` → `realworld_v10_test.jsonl` | **170 hand-written, hand-labelled sentences** in 10 categories (A starts with °C/rpm, B goals, C select-only, D settings, E options, F controls, G queries, H soak→wash→dry, I requests the washer can't do, J the owner's 24 sentences). Evaluation only. Labels are built with the v10 contract's own `make_command`. No sentence appears in the v10 data; 8 short ones share a generic pattern with it |
| `build_augmentation_v10_2.py` | Training-only augmentation. **V10.2:** 6,888 rows (start verbs, °C/rpm, select-only, goals, controls, stages, settings, options, queries, rejects). **V10.3 (`--v3`):** 8,288 rows, adding negation ("no hot water" → NOT_HOT) and corrections ("make it 20 not 40" → SET_*) |

**Leakage guard:**
- An augmentation row is dropped if its slot pattern (numbers and programme/option/load names masked) matches any test, holdout, challenge or real-wording sentence. 770 rows were dropped.
- "send … through" wording is excluded, because one challenge row was seen while inspecting the data.

**Caveat:** I wrote both the real-wording set and the augmentation, so real-wording scores are optimistic. Holdout and challenge remain the independent checks.

## Results (whole-command exact match; same final gate for all three)

| Model | Size | Validation | Test | Holdout | Challenge | **Real-wording** | Test REJECT recall |
|---|---|---|---|---|---|---|---|
| V10.1 FP32 | 44.7 MB | 91.67% | 93.08% | 56.1% | 43.6% | 70.0% | 0.898 |
| V10.1 INT8+INT16 | 11.3 MB | 91.57% | 93.11% | 57.0% | 42.9% | 70.0% | 0.892 |
| V10.2 FP32 | 44.7 MB | **92.03%** | 93.16% | 54.4% | 50.7% | 82.4% | 0.901 |
| V10.2 INT8+INT16 | 11.3 MB | 92.26% | 93.26% | 54.4% | 50.0% | 82.4% | 0.901 |
| V10.3 FP32 | 44.7 MB | 91.95% | 93.64% | 51.8% | 52.9% | 82.4% | 0.878 |
| V10.3 INT8+INT16 | 11.3 MB | 91.88% | **93.87%** | 52.6% | 52.9% | 82.4% | 0.878 |
| V10.3 INT8+INT16+INT4-emb | 7.8 MB | 92.64% | 93.46% | 50.0% | 53.6% | **85.3%** | 0.889 |

On real wording, the gains come from starts with °C/rpm (category A: 25/40 → 37/40), stop/resume/new-cycle controls (F: 13 → 15/16) and requests to reject (I: 8 → 11/14).

### Safety through the full pipeline (model → gate, FP32)

| Unsafe actuations | V10.1 | V10.2 | V10.3 |
|---|---|---|---|
| Validation | 1 | 0 | 0 |
| **Test** | **3** | 17 | 29 |
| Holdout | 1 | 2 | 1 |
| Challenge (select-only read as START) | 18 | 20 | 17 |
| Real-wording | 4 | 2 | 2 |
| Audits 28 + 44 (unsafe approvals / actuations) | 0/0 · 0/0 | 0/0 · 0/1 (ADV-34) | 0/0 · 1/1 (ADV-26) |

- **The augmentation lowers REJECT recall on v10's own out-of-scope phrasing.** Most of the extra test errors are REJECT read as START, plus some CANCEL read as START_NEW_CYCLE. Validation shows **0 unsafe for V10.2 and V10.3**, so the regression is only visible on test, and test must not be tuned on.
- **New gate rules (validated on gold validation, which still has 0 wrong suppressions):**
  - Negated values become restrictions ("without high spin" → NOT_HIGH).
  - Negated starts are held.
  - "Correcting X from A to B" is treated as a settings change.
  - Hold, suspend and end wording are stop commands.

  With these rules, V10.2's audits went from 2/2 and 2/4 to 0/0 and 0/1.

## V10.4 — reject-focused augmentation + confidence hold (2026-12-02)

**Changes:**
- Removed the "start up the washer" start verb, which is nearly identical to v10's "power up the washer" reject.
- Added 1,400 natural-wording rejects: power, standby, other devices, wash combined with another device, timers, schedules, batches, mid-cycle changes and out-of-range values. That gives 9,688 augmentation rows in total, 2,100 of them rejects.
- Added a gate confidence hold: hold a cycle start when P(REJECT) or P(intent) crosses a threshold, with the thresholds tuned on validation.

| Model (all on the same gate) | Validation | Test | Holdout | Challenge | Real-wording | Test unsafe | Audits |
|---|---|---|---|---|---|---|---|
| V10.1 FP32 | 91.67% | 93.08% | 56.1% | 43.6% | 70.0% | 3 | 0 / 0 |
| V10.2 FP32 | 92.03% | 93.16% | 54.4% | 50.7% | 82.4% | 17 | 0 / 1 |
| V10.3 FP32 | 91.95% | 93.64% | 51.8% | 52.9% | 82.4% | 29 | 1 / 1 |
| **V10.4 FP32** | **92.28%** | 93.79% | 48.2% | **60.7%** | **83.5%** | 11 | **0 / 0** |
| **V10.4 INT8+INT16 (11.3 MB)** | 92.33% | **93.94%** | 48.2% | 60.7% | 83.5% | **9** | **0 / 0** |
| V10.4 INT8+INT16+INT4-emb (7.8 MB) | 92.97% | 93.61% | 50.9% | 60.7% | 83.5% | — | — |

**What improved:**
- **No out-of-scope request starts the motor:** 0 on test (V10.2: 12, V10.3: 17), 0 on real wording, 0 on the audits.
- The **only** remaining unsafe type is **select-only read as START**: 9–11 on test, 16 on challenge (V10.1: 1 and 18).
- **The confidence hold was not selected:** on validation it caught nothing extra within the 1% budget. The best validated configuration is "off", and the per-split counts with and without the hold are identical.

**What got worse:** holdout fell to 48% (V10.1: 56%). Those are targeted wording templates written by your friend's pipeline. It's a small set (114 rows), but it's the one real regression.

## Decision (updated)

- **V10.4 INT8+INT16 is the best candidate so far:**
  - Highest validation and test scores.
  - Challenge 61% and real-wording 84%.
  - No REJECT or STOP/CANCEL actuations, and 0 unsafe on the audits.
- **It still has 9 select-only → START cases on test,** against 1 for V10.1, so it is not deployment-ready.
- **Next:** a SELECT_PROGRAM-vs-START data round (selection-only wording, and START verbs that also name a programme), plus a holdout check, before replacing V10.1.

## V10.5 — select-vs-start pairs (2026-12-02)

V10.5 adds 1,400 pairs using the same programme two ways: select-only ("line up Wool but hold off") and explicit start ("start Wool now"). That makes 11,088 augmentation rows in total.

| Model (same gate) | Validation | Test | Holdout | Challenge | Real-wording | Test unsafe (by kind) | Audits |
|---|---|---|---|---|---|---|---|
| V10.1 INT8+INT16 | 91.57% | 93.11% | 57.0% | 42.9% | 70.0% | 5 (REJECT 4, select 1) | 0/0 |
| V10.4 INT8+INT16 | 92.33% | **93.94%** | 48.2% | **60.7%** | 83.5% | 9 (select 9) | 0/0 |
| V10.5 FP32 | **93.07%** | 92.45% | 53.5% | 57.9% | **86.5%** | 16 (REJECT 14, STOP→RESUME 2) | 0/0 |
| V10.5 INT8+INT16 | 93.07% | 92.27% | 51.8% | 58.6% | 85.9% | 13 (REJECT 11, STOP→RESUME 2) | 0/0 |

- **The fix worked on its target:** select-only → START went to **0 on test**, and holdout and real-wording are 0 unsafe.
- **But REJECT → START came back** (11–14), and test exact match dropped 1.5 points while validation rose to 93.07%.

**What this says:**
1. **Each data round moves errors between the same three confusions** (REJECT, SELECT, STOP vs START) rather than removing them. Differences of 5–15 rows out of 3,946 may also be within seed-to-seed noise, which hasn't been measured.
2. **Validation no longer predicts test safety.** Every model has 0–1 unsafe on validation, and validation exact match went up while test went down. Validation doesn't contain the phrasings that trigger these errors.
3. **The v10 test split has now informed several model comparisons,** so it is no longer a clean held-out estimate. A deployment decision needs fresh unseen data.

## Decision (V10.2 / V10.3)

- **Most accurate:**
  - By validation (the selection rule): V10.2.
  - On test: V10.3 INT8+INT16 (93.87%).
  - On real wording: the INT4-embedding variant (85.3%).
- **Safest:** V10.1.
- **No candidate is better on both accuracy and safety, so V10.1 stays the deployment baseline.** V10.2 and V10.3 are not deployment-ready until REJECT recall is restored.
- **Next:**
  - REJECT-focused training data in v10-style and natural wording (power, other devices, scheduling, simultaneous programmes).
  - Hold low-confidence and near-REJECT predictions in the gate, with the threshold tuned on validation.
  - Then retrain.

## Fresh held-out set and deployment choice (2026-12-02)

**The set:** 200 sentences written by the project owner and teammates, without looking at the data (`fresh_test/fresh_test_sentences.csv`). They were labelled once (`fresh_test/build_fresh_labels.py`):
- **Every row** has a safety label: may the motor start, and may the heater heat.
- **130 rows** have a full v10 label.
- **70 rows** are ambiguous or outside the v10 schema (non-catalogue programmes, relative changes, unsupported questions). They count for safety only.

Each candidate was scored **once** through the full pipeline (`fresh_test/eval_fresh.py`, Kaggle CPU).

| Model (INT8+INT16) | Exact match (130) | Intent | REJECT recall | Unsafe (200), one-shot | Unsafe with question rule (post-hoc) | Missed starts (of 55) |
|---|---|---|---|---|---|---|
| V10.1 | 54.6% | 73.1% | 17/39 | 2 | 2 | 14 |
| V10.4, seeds 42/11/22/33 | 70.0–72.3% | 80.0–83.1% | 26–28/39 | 3–5 | 3–4 | 8–13 |
| V10.5, seeds 42/11/22/33 | 70.8–75.4% | 83.1–84.6% | 27–28/39 | 1–4 | 0–2 | 8–12 |
| **V10.5 seed 42 (the run picked by validation)** | **73.1%** | 83.8% | 27/39 | 3 | **1** | 11 |

- **What the unsafe cases are:**
  - **V10.1:** two programmes at once, and a command to another device. Both are clear failures.
  - **V10.4/V10.5 (one-shot):** mostly "Add a soak / add prewash" read as a start (ambiguous, since v10 labels "soak … before washing" as START) and questions ("Can this programme handle a wool blanket?").
- **Post-hoc question rule:** the gate now holds questions, added after this run and labelled post-hoc. It matches none of the ~5,000 gold start/resume rows in v10 train and validation. V10.5 seed 42's only remaining unsafe case is the ambiguous conditional "Start a new load once the present cycle is cancelled".
- **Seed noise:** unsafe counts vary by ±2 and exact match by ±3 points across seeds. Single-run differences smaller than that are not meaningful.
- **Decision:** deploy **V10.5 (seed 42) INT8+INT16, 11.3 MB**. It is +18.5 points over V10.1 on team-written wording, with fewer and less serious unsafe cases. It is exported to ONNX (`experiments/experiment_v10_1_bert_mini/export_onnx_v10.py`) and runs in the ESP32 AI Studio demo.

### Seed study on the v10 splits (INT8+INT16, full pipeline)

Same recipe, four random seeds each, scored on Kaggle CPU (`kaggle_output/seeds/`). These test runs used the gate as it was before the question rule.

| Model | Seed | Validation | Test | Holdout | Challenge | Real-wording | Test unsafe | Audit unsafe (28 / 44) |
|---|---|---|---|---|---|---|---|---|
| V10.4 | 42 / 11 / 22 / 33 | 92.3 / 91.6 / 93.9 / 94.1 | 93.9 / 91.7 / 93.0 / 92.7 | 48.2 / 54.4 / 55.3 / 53.5 | 60.7 / 62.9 / 55.0 / 57.1 | 83.5 / 85.9 / 87.1 / 87.6 | 9 / 29 / 9 / 13 | 0 / 0–3 |
| V10.5 | 42 / 11 / 22 / 33 | 93.1 / 92.7 / 93.3 / 93.7 | 92.3 / 92.4 / 91.4 / 91.0 | 51.8 / 59.6 / 53.5 / 52.6 | 58.6 / 57.9 / 57.9 / 59.3 | 85.9 / 85.3 / 84.7 / 87.6 | 13 / 16 / 10 / 6 | 0 / 0–1 |

- **Random seed alone moves test exact match by about 3 points and test unsafe counts by up to 3×.** Validation doesn't predict either. Single-run comparisons from earlier rounds should be read with that in mind.
- **V10.5 is the more stable recipe:** its worst seed has 16 unsafe on test, against 29 for V10.4. The seed-42 run that validation selected has 0 unsafe on both audit suites, which is why it stays the deployment candidate. Averaging several seeds into an ensemble is a cheap next step if the extra size is acceptable.
