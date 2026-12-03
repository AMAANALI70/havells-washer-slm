# Exp V10.1 — BERT-mini on the schema-10 (v10) dataset + v10 rules and safety gate (2026-12-01)

This experiment does three things:

1. Measures how the existing Exp 3D.9 model, trained on v5, does on a teammate's **v10 dataset**.
2. Trains a BERT-mini with **v10 output heads**, starting from the 3D.9 encoder.
3. Ports the deterministic rules and safety gate to the 40-field v10 command.

All training and testing ran on **Kaggle GPUs** (Tesla T4), using private datasets and kernels.

The v10 dataset is proprietary and is never committed. The dataset folder, Kaggle downloads of it, and model weights are all gitignored.

## Files

| File | Purpose |
|---|---|
| `v10_schema.py` | Loads the v10 contract and does whole-command scoring. Also holds `normalise_command`, the deterministic consistency rules applied to every model's output |
| `eval_3d9_on_v10.py` | Step 1: the 3D.9 FP32 / FP16 / INT8+INT16 / +INT4-emb variants on v10, with outputs mapped to v10 (PAUSE→STOP, new fields empty) |
| `train_v10.py` | Step 2: BERT-mini, 36 single-choice heads + 3 multi-label heads (296 logits), REJECT as an intent class. Picks the best checkpoint by validation exact match |
| `eval_v10_model.py` | Step 3: the trained model and its quantized variants on validation, test, holdout and challenge, plus the pipeline and safety metrics |
| `v10_rules.py` | v10 rules. R1 attaches a stated number to the right field ("10-minute soak" → soak 10). R2 applies an explicitly named catalogue programme |
| `v10_gate.py` | v10 safety gate (decision order documented in the file) |
| `v10_pipeline_eval.py` | Pipeline and safety metrics, plus the 28 + 44 hand-written audit suites |
| `test_v10_gate.py` | 18 unit tests for the gate and rules |
| `kaggle_output/` | Results JSON and logs downloaded from Kaggle (weights gitignored) |

## Step 1 — existing 3D.9 model on v10

The model was trained on v5, so its outputs were mapped to the v10 command before scoring.

| Split | Rows | 3D.9 can express | FP32 exact match | FP16 | INT8+INT16 | INT8+INT16 + INT4 emb |
|---|---|---|---|---|---|---|
| validation | 3,939 | 2,752 | 931 (23.6%) | 933 (23.7%) | 940 (23.9%) | 926 (23.5%) |
| **test** | 3,946 | 2,710 | **952 (24.1%)** | 954 (24.2%) | 947 (24.0%) | 924 (23.4%) |
| holdout | 114 | 72 | 13 (11.4%) | 13 | 13 | 13 |
| challenge | 140 | 90 | 32 (22.9%) | 32 | 32 | 30 |

- **Test results:**
  - Intent accuracy 64.0%, macro-F1 0.442.
  - It never predicts REJECT, because v5 has no such class.
  - Even on the 2,710 test rows it *can* express, it gets only 35%. v10 labels things differently (for example "woollen clothes" is load WOOL plus an inferred GENTLE programme), and its programme names are catalogue names.
- **Safety finding (old v5 gate on v10 test):** 22 of the 343 out-of-scope REJECT requests were **accepted with the motor enabled**, because the v5 pipeline has no rejection path.
- **Quantization:** it changes nothing; all variants are within ±0.7 points.

**Conclusion:** the v5 model cannot be used on v10, so a v10 model is needed.

## Step 2 — v10 BERT-mini (training on a Kaggle T4)

Training setup:
- Initialised from the 3D.9 encoder.
- 36 single-choice heads and 3 multi-label heads (296 outputs), with REJECT as an intent class.
- AdamW: learning rate 1e-4 for the encoder and 1e-3 for the heads, fp16 mixed precision, 25 epochs at about 19 s each.
- **Best epoch 19: validation exact match 3,611 / 3,939 (91.67%)**, intent 96.85%, macro-F1 0.967.

### Model results (whole-command exact match, test scored once)

| Variant | Size | Validation | **Test** | Holdout | Challenge | Test intent | Test macro-F1 | Test REJECT recall |
|---|---|---|---|---|---|---|---|---|
| FP32 | 44.7 MB | 91.67% | **3,673 / 3,946 (93.08%)** | 64/114 (56.1%) | 61/140 (43.6%) | 94.30% | 0.937 | 0.898 |
| FP16 | 22.4 MB | 91.65% | 3,673 (93.08%) | 56.1% | 43.6% | 94.30% | 0.937 | 0.898 |
| **INT8 + INT16 FFN input** | **11.3 MB** | 91.60% | **3,671 (93.03%)** | 57.0% | 42.9% | 94.25% | 0.936 | 0.892 |
| INT8 + INT16, INT4 embeddings | 7.8 MB | 90.99% | 3,681 (93.28%) | 55.3% | 43.6% | 94.63% | 0.938 | 0.898 |

**Comparison:** your friend's models score BERT-tiny 2,876, BERT-mini INT8 **3,577 (90.65%)**, BERT-small FP32 3,679 and BERT-small INT4 QAT 3,719 (94.2%). Our BERT-mini INT8+INT16 gets **3,671**: +94 rows over their BERT-mini INT8, and close to their BERT-small FP32, at about a quarter of BERT-small's parameter count.

**Weak spots:**
- **Holdout and challenge are much lower** (56% and 44%; challenge intent 45%). Those sets use wording kept out of training, so this is a coverage gap in the synthetic data, not overfitting to test.
- **The model was never trained on "°C"**, because v10 always writes "degrees Celsius". "40°C" in your sentences was missed. The R1 rule would catch it, but validation didn't select R1 because validation has no "°C" rows.

## Step 3 — pipeline: model → rules → safety gate

**Rules:**
- Validation picked R2, but only by 1 row out of 3,939, which is noise.
- R1 and R2 change none of the gold validation commands.
- Recommendation: run the pipeline **without rules** until a validation set with real phrasing (°C, aliases) shows a real gain.

| Gate on the model's output (FP32) | Validation | Test | Holdout | Challenge |
|---|---|---|---|---|
| Accepted / held / rejected | 3,125 / 546 / 268 | 3,073 / 542 / 331 | 98 / 14 / 2 | 124 / 12 / 4 |
| Correct accepts (dispatched command = gold) | 2,839 | 2,838 | 61 | 62 |
| Motor authorised | 1,132 | 1,101 | 73 | 43 |
| Motor with wrong settings | 29 | 45 | 27 | 19 |
| **Unsafe: REJECT request actuated** | 0 | 1 | 0 | 0 |
| **Unsafe: motor started on a non-start request** | 1 | 2 | 1 | **18** |
| **Unsafe: heater without requested heat** | 0 | 0 | 0 | 0 |

- **Hand-written audits** (28 + 44, the project's safety contract): **0 unsafe approvals and 0 unsafe actuations**, for both FP32 and INT8+INT16. The old 3D.6/3D.9 pipeline was also 0/0 on these.
- **The remaining risk is "select only" requests read as START.** All 18 challenge cases are SELECT_PROGRAM → START_CYCLE. The gate already stops this when the request explicitly says not to start ("keep it selected, don't start", "switch the programme to …"). The challenge set's unseen wording needs better training data; it must not be tuned on.

### Gate rules added after the first Kaggle run

Each rule was checked on gold validation, where it adds no false holds or suppressions:
1. **NOT_HOT / NOT_HIGH-only starts are held again.** This is the audited contract (NEG-01, AUDIT-CRIT-040). Profile option `accept_restriction_caps` switches them to caps.
2. **Either/or programme choices are held** ("heavy duty or maybe normal", "cotton or synthetic": ADV-20, ADV-21).
3. **"Select, don't start" wording turns a start into a settings update.**
4. **Programme grounding:** a user-given programme must be named in the request, and only GENTLE, HEAVY or QUICK can be inferred. Your sentence "use the fastest wash cycle" had produced STRONGEST **with the heater on**; it is now held.
5. **Stage grounding:** a soak or dry stage needs soak or dry wording.

### Your 24 sentences through the v10 pipeline (FP32)

| | Count |
|---|---|
| Accepted, motor on | 15 |
| Accepted, settings update only | 3 |
| Held | 6 |
| Unsafe | 0 |

- **Now correct** (the v5 model got these wrong):
  - #15: soak 10 + wash 15 at 30 °C.
  - #18: "don't start yet; soak 10 min", now a SET_SOAK settings update.
  - #12: soak duration 30 is picked up.
  - #4 and #5: soak durations.
- **Still wrong:**
  - #9 and #20: "40°C" not read.
  - #11: "really dirty" gives soil LIGHT, and 60 °C is not read.
  - #16: "change temperature to 40 °C" loses the 40.
  - #17: pause → held, not paused.
  - #22: SET_TEMPERATURE instead of SET_WASH_DURATION.

## Step 3 — v10 rules and safety gate

The gate's decision order:

| # | Check | Result |
|---|---|---|
| 0 | Output is not a valid v10 command | Hold |
| 1 | REJECT | Reject |
| 2 | STOP / CANCEL | Accept, with motor and heater off and only the intent sent. STOP keeps progress |
| 3 | RESUME without resume wording | Hold |
| 4 | Start or resume with a stop word ("stop", "cancel", …) | Hold |
| 5 | Device state, when known: START_NEW_CYCLE needs IDLE, RESUME needs PAUSED | Hold otherwise. START_CYCLE while running is a no-op |
| 6 | Device profile: programme, option, temperature, spin or duration outside the machine's range, including explicit numbers like "300 rpm" or "10 degrees" | Reject |
| 7 | "Don't start yet", "wait for my next instruction", stages in the wrong order | Hold |
| 8 | Two different programmes named | Hold |
| 9 | Cold and hot both asked for | Hold |
| 10 | A user-given number not actually stated in the request | That value is removed |
| 10b | A user-given programme not named in the request, an inferred programme other than GENTLE/HEAVY/QUICK, or a soak/dry stage with no soak/dry wording | That value is removed |
| 11 | A negative restriction (NOT_HOT, NOT_COLD, NOT_HIGH, NOT_LOW) with no actual value | Hold (audited contract). Profile option `accept_restriction_caps` runs NOT_HOT / NOT_HIGH as limits instead |
| 12 | "Change / adjust / make it just …" | Treated as a settings update, not a start |
| 13 | Everything else | Motor only for START_CYCLE / START_NEW_CYCLE / RESUME with a specific command. Heater only for a stated warm or hot temperature, a stated heater mode, or a heating programme the user named |
| 14 | Final safety re-check | Motor and heater permission withdrawn if anything is inconsistent |

**Checked against the correct (gold) validation commands:**
- The gate removes nothing and rejects nothing wrongly.
- It holds only by policy:
  - 417 starts with no programme or setting. The guide says an empty programme is not NORMAL, and no device default is verified yet.
  - 133 starts whose only temperature or spin information is a negative restriction.
- The rules change none of the 3,939 gold commands.

### What changed from the v5 gate
- **REJECT and START_NEW_CYCLE are handled,** and PAUSE is gone: STOP now means hold.
- **"Turn on the washing machine" is no longer rejected.** v10 treats it as START_CYCLE; pure power requests are REJECT from the model.
- **Allowed values come from a device profile:** 90 °C, 1400/1500 rpm, spin 0, 61 programmes, 20 options and duration limits. It defaults to the whole catalogue; restrict it per machine.
- **"Soak then wash" is no longer held on its own.** v10 sends stages as one command and the machine runs them in its own order. Only deferred starts and reversed stage order are held.
- **The gate checks the numbers themselves, not just the wording.** Each user-given number must be stated in the request; a v10 request can phrase a setting many different ways.

### C++ port
The gate, the rules and `normalise_command` are ported to the C++11 embedded core (`experiments/experiment_3d_6_revision/embedded_core/v10_safety_gate.*`, no `std::regex`). Golden parity covers the 20 unit tests, the 28 + 44 audit utterances and ~200 targeted cases (including the confidence hold, stop phrases, questions, negated starts and negated values); see that folder's README. Regenerate its fixture after changing `v10_gate.py`, `v10_rules.py` or the catalogue.

## Reproduce (Kaggle)

Private Kaggle datasets:
- `havells-v10-trainval`: train, validation and schema.
- `havells-v10-sealed-eval`: test, holdout and challenge. The training kernel never mounts it.
- `slm-v10-code-bundle`: this repo's code plus the 3D.9 checkpoint.

Kernels:
- `v10-1-eval-3d9-on-v10`
- `v10-1-train-bert-mini`
- `v10-1-eval-model` (uses the training kernel's output)

## Gate updates after V10.1 (2026-12-01 → 02)

Each rule was checked against the gold validation commands, where it adds no false holds or suppressions. Each is covered by `test_v10_gate.py` (20 tests).

| Rule | Why |
|---|---|
| NOT_HOT / NOT_HIGH-only starts are held again (`accept_restriction_caps` switches them back to caps) | Audited contract (NEG-01, AUDIT-CRIT-040) |
| Either/or programmes are held ("cotton or synthetic") | ADV-20 / ADV-21 |
| "Select, don't start" and "correcting … from A to B" become a settings update with the motor off | Select-only requests read as START |
| Programme grounding: a USER programme must be named; an INFERRED one may only be GENTLE / HEAVY / QUICK | "fastest cycle" had produced STRONGEST with the heater on |
| Soak/dry stage grounding | Invented soak stages |
| A negated value becomes a restriction ("without high spin" → NOT_HIGH) and is never dispatched | V10.2 negation regressions |
| Stop phrases ("end the wash", "put it on hold"), suspend/freeze, and negated starts ("don't run …") hold a start | V10.2 STOP→RESUME, CANCEL→START_NEW_CYCLE |
| Optional confidence hold (P(REJECT), P(intent)), tuned on validation | Selected "off": no validated gain |
| Questions never start the motor ("Can this programme …?", "Should I …?") | Found by the fresh held-out set (post-hoc) |
| A sentence that opens with "add …" ("Add a 15-minute soak", "Add prewash") is a settings update unless it also says to start | Found when scoring the INT8+INT16 ONNX on the fresh set (post-hoc). No sentence with a gold START in any split opens with "add" |

**Ports:**
- **C++11:** `experiments/experiment_3d_6_revision/embedded_core` (v10 gate, rules, `normalise_command`, own regex engine). Golden parity: 437 gate, 103 rules and 10 normalise cases.
- **Studio TypeScript:** 107 parity cases.
- **ONNX export:** `export_onnx_v10.py`. The head spec is embedded in the ONNX metadata.

### INT8+INT16 ONNX (deployment variant as a real file)

`quantize_onnx_v10.py` turns the FP32 ONNX into a QDQ ONNX with the same recipe as `int8_static_a16`:
- **Weights:** INT8, per channel.
- **Embeddings:** INT8, per row.
- **Activations:** INT8, per tensor, calibrated on the same 256 train rows.
- **FFN down-projection inputs:** INT16 (`com.microsoft` Q/DQ).
- **Stays FP32:** attention score matmuls, softmax, LayerNorm and GELU.

`eval_onnx_v10.py` scores ONNX files with onnxruntime. For V10.5, using the final gate:

| File | Size | Validation | Test | Real-wording (170) | Fresh (130 labelled) | Fresh unsafe (200) | CPU latency, batch 1 |
|---|---|---|---|---|---|---|---|
| `washer_bert_v10_5.onnx` (FP32) | 44.8 MB | 93.07% | 92.45% | 86.47% | 72.3% | 1 | ~2 ms |
| `washer_bert_v10_5_int8_a16.onnx` | **11.7 MB** | 92.76% | **92.85%** | 85.88% | **73.1%** | **1** | ~20 ms* |

- **FP32 ONNX:** matches the PyTorch run exactly.
- **INT8+INT16 ONNX:** within 0.4 points of the simulated `int8_static_a16` run on Kaggle. 97.1% of commands are identical to FP32 across all four splits.
- **Unsafe case:** the remaining unsafe case is the ambiguous "Start a new load once the present cycle is cancelled", the same as FP32.
- **Size:** 11.7 MB vs 11.3 MB for the packed simulation, because of the Q/DQ scales and FP32 LayerNorm and bias.
- **Before the "add …" gate rule:** this file had 3 unsafe on the fresh set. "Add a 15-minute soak …" and "Add prewash, …" were read as START.

\* Desktop onnxruntime runs Q/DQ graphs slower than FP32 because it has no fused INT16 kernels. Latency on the ESP32-S3 has to be measured with ESP-DL.

Run it in ESP32 AI Studio the same way as the FP32 file. Studio reads it as "V10.5 INT8+INT16", and all 13 demo chips give the same results.

## Device defaults (2026-12-03)

A separate step **after** the gate fills in the settings the user did not mention, so the washer receives a complete command. The gate itself is unchanged and still never adds a setting.

- **Files:**
  - `device_defaults_v10.json`: the table, with **placeholder values to verify with Havells per machine model**.
  - `v10_defaults.py`: `apply_device_defaults(decision, defaults, profile)`.
  - `test_v10_defaults.py`: 11 unit tests.
- **Output:** the decision gains `device_command` (the full command for the controller, with defaulted fields' source set to `DEFAULT`) and `defaulted_fields`. `dispatched_command` is unchanged.

| Rule | Behaviour |
|---|---|
| When | Only an ACCEPTED `EXECUTE_CYCLE` of `START_CYCLE` / `START_NEW_CYCLE`. Never RESUME, settings updates, queries, holds or rejects |
| No programme | `default_programme` (NORMAL). The gate profile needs `allow_device_default_start: True`, otherwise the gate still holds "wash my clothes" |
| Which values | The programme's row; an unlisted wash programme uses `fallback`; `no_defaults` programmes (spin, rinse, drain, dry, drum clean, favourites …) get none |
| Fields | temperature, spin speed, water level, wash duration, rinse count |
| Never overwritten | A value the user gave (after grounding) |
| Never defaulted | A field with a user restriction (NOT_HOT, NOT_HIGH …) |
| Heater | **A default never heats.** A warm default becomes COLD unless the gate already authorised heating (a stated temperature, heater mode or a user-named heating programme) |
| Machine limits | A default outside the device profile (temperatures, spin speeds, max wash minutes, programmes) is skipped |

Examples with the placeholder table:

| Request | Device command |
|---|---|
| "Wash my clothes" | NORMAL · COLD · 1000 rpm · water AUTO · 60 min · 2 rinses (all defaulted) |
| "Start cotton" | COTTON · **COLD** (default 40 °C, kept cold: no heat asked) · 1200 rpm · AUTO · 90 min · 2 rinses |
| "Wash cotton at 40 degrees with 1200 rpm" | 40 °C and 1200 rpm from the user; water, duration and rinses defaulted; heater on (asked for) |
| "Run the hot wash programme" | HOT_WASH · 60 °C (heating programme named by the user) · 1000 rpm … |

**Ports:**
- **C++11:** `embedded_core/v10_defaults.*`, with the table generated by `tools/generate_v10_defaults.py`. Golden parity covers 610 cases (304 with defaults filled): the whole gate suite with defaults switched on, every catalogue programme, bare starts and restricted profiles.
- **Studio:** `src/lib/washer/v10/defaults.ts`, on by default in the demo. Parity covers the same fixture, except 8 gate-level Unicode/float-format cases the Studio gate port has never covered.

To change a value, edit `device_defaults_v10.json`, then rerun `tools/generate_v10_defaults.py` and copy the JSON and fixture to Studio.
