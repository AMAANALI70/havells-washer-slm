# Havells dataset lineage and recorded accuracy

Three counts refer to different things. The October 24 teacher corpus supplied **19,200 training draws from 16,177 unique requests**. Both the Qwen teacher and the original TinyStories distillation used that corpus. The later policy export contains **19,734 TRAIN rows and 319 validation rows**. The **256 requests** came from that later TRAIN split for a controlled TinyStories continuation. The historical **84.19%** belongs to the original TinyStories checkpoint on **3,946 separate evaluation requests**.

## Dataset versions

| Dataset or family | Contents and role |
| --- | --- |
| Initial supplied dataset | 12,000 TRAIN, 1,000 validation, 1,000 test. Only 79 unique target objects across 14,000 rows. The audit found 846 exact input overlaps between TRAIN and test. [Initial audit](dataset-context.md) |
| [v3](../data/data_v3), [v4](../data/data_v4_grouped), [v5](../data/data_v5_leakage_controlled) | Each has 24,000 TRAIN, 3,000 validation, and 3,000 test rows. v3 rebuilt the synthetic commands and removed exact split overlap. v4 grouped related examples. v5 tightened leakage controls. [Dataset history](dataset-context.md) |
| [v6 natural grouped](../data/data_v6_natural_grouped) | 24,000/3,000/3,000 supported examples and separate rejection supplements of 600/100/100. Earlier 30-field washer task and Gemma experiments. [v6 review](gemma-v6-review-20261017.md) |
| [v7 pilot](../data/data_v7_pilot/manifest.json) and [full v7](../data/data_v7_natural_grouped/manifest.json) | The 296-case pilot checked labels. Full v7 has 25,200/3,200/3,200 including rejections. It expands natural phrasing, corrections, explicit power versus wash, and multi-stage requests while retaining compatible v6 examples. [v7 contents](gemma-v7-dataset.md) |
| [v8 catalogue](../data/data_v8_catalogue/manifest.json) | 29,885/3,939/3,946 including 848/135/158 rejections. Catalogue-wide commands expanded the representation to 40 fields. The synthetic v8 test split is the source of the Original benchmark lineage. [v8 contents and quarantine](gemma-v8-catalogue-dataset.md) |
| v8 refinement, repair, and causal v9 | The [refinement pilot](../data/data_v8_1_refinement_pilot/manifest.json), [Gemma refinement](../data/gemma_refinement_20261021/manifest.json), [Gemma repair](../data/gemma_repair_20261021/manifest.json), and [causal v8](../data/causal_student_v8_20261022/manifest.json) and [v9](../data/causal_student_v9_manual_power_20261022/manifest.json) packs record separate experiments, review cases, and policy transitions. The v9 causal pack records the manual-power policy. |
| Schema v10 Gemma series | [Initial](../data/gemma_policy_v10_20261023/manifest.json), [run1](../data/gemma_policy_v10_20261023_run1/manifest.json), [R4](../data/gemma_policy_v10_20261023_r4/manifest.json), [R4b](../data/gemma_policy_v10_20261023_r4b/manifest.json), [R5](../data/gemma_policy_v10_20261023_r5/manifest.json), and [R6](../data/gemma_policy_v10_20261024_r6/manifest.json) record policy changes, targeted repair, and retention comparisons. V10 kept 40 fields and clarified run, hold, resume, new cycle, and manual electrical power. [Field guide](command-schema-v10-field-guide-20261023.md) |
| [October 24 final teacher corpus](../data/final_teacher_20261024/manifest.json) | 14,400 original TRAIN draws plus 4,800 contrast draws, for 19,200 draws and 16,177 unique normalized requests. The 4,800 draws come from 1,777 unique contrast examples. Qwen adapter training and TinyStories gold-answer plus probability distillation both used this corpus. Start versus select was one repair target alongside other command and policy errors. [Qwen training](final-teacher-run-20261024.md) · [Student training](washer-student-distillation-20261026.md) |
| October 26–27 TinyStories supplements | [Aligned KD](../data/student_kd_aligned_20261026/manifest.json), [KD repair](../data/student_kd_repair_20261026/manifest.json), [repair r2](../data/student_kd_repair_20261026_r2/manifest.json), [contrast packs](../data/student_repair_contrasts_20261027/manifest.json), [contrast r2](../data/student_repair_contrasts_20261027_r2/manifest.json), [span pilot](../data/student_span_pilot_20261027/manifest.json), [span r2](../data/student_span_pilot_20261027_r2/manifest.json), and [duration copy](../data/student_duration_copy_20261027/manifest.json), [copy r2](../data/student_duration_copy_20261027_r2/manifest.json), [copy r3](../data/student_duration_copy_20261027_r3/manifest.json) isolate token alignment, targeted semantic repair, or numeric extraction. The manifests distinguish training additions from diagnostics and proposed revisions. |
| October 29 onward encoder policy exports | The focused export revised labels for duration/start, dirty wording and Heavy, and delicate care. The [semantic repair r1 manifest](../model/exports/encoder_semantic_repair_20261029_r1/manifest.json) records 19,734 TRAIN and 319 validation plus separately indexed preference panels and evaluation suites. Frozen Qwen scored selected training panels. Exposure counts vary by run. [Focused export](encoder-focused-training-run-20261029.md) · [Coverage audit](encoder-targeted-kd-diagnosis-20261031.md) |
| October 31–November 4 TinyStories pilot and replay | 256 TRAIN requests from semantic repair r1. The completed pilot checked actual Qwen answers against the reference commands. The matched arms learned from the same answers, with teacher probabilities added in one arm. The later answer-only replay reused all 256 saved answers and measured 0, 16, 32 and 64 updates. [Pilot protocol](student-span-kd-pilot-20261031.md) · [Replay receipt](student-answer-replay-16-32-results-20261104.md) |

Each command row pairs a request with its reference output. Current supported commands have 40 fields covering intent, programme and load, temperature, spin, water, stage timings, options and source attribution. Unsupported requests use a separate rejection object. The field guide explains the categories and gives concrete examples. [Dataset guide](havells-command-dataset-guide.md)

## Evaluation sets and how to read the scores

| Set | What it contains |
| --- | --- |
| Original, 3,946 | Broad synthetic held-out catalogue requests. The v8 split contains 3,788 supported requests and 158 rejections. Some reports score supported requests only. |
| Original, 3,944 eligible | The later evaluation export has 3,946 rows, of which two carry policy ambiguity flags. The pilot reports the eligible exact-match count separately from its historical-reference score over all 3,946. |
| Targeted, 129 / 172 / 214 | Successive known development supplements. The denominator identifies the suite generation. They stress control, option polarity, corrections, and other hard cases. The 214-row version was also used in some checkpoint selection. |
| R4, 53 | R4b supplemental development cases, separately scored. |
| Owner, 17 / 21 / 24 | Separate user-worded development sets. The current Owner 24 export contains inputs only, so there is no whole-command accuracy against reference labels for that export. |
| Current policy, 319 | Held-out development requests under the later command meanings. |
| Numeric, 21 | Exact numeric values and attachment to the right setting. Numeric field accuracy and whole-command accuracy can differ. |
| Qwen selection panels, 768 / 214 / 396 | Original validation subset, targeted development, and natural wording development. Their weighted selection score is a separate metric. |

Whole-command accuracy requires the complete parsed command or rejection to match the reference. Field accuracy, rejection accuracy, schema validity, and teacher answer acceptance measure different outcomes. The repeatedly examined synthetic and owner sets are development evidence. [Evaluation files and scoring details](havells-command-dataset-guide.md) · [Qwen selection protocol](qwen-continuation-review-20261026.md)

## Teacher accuracy record

| Model or comparison | Recorded scores | Source |
| --- | --- | --- |
| Gemma v6 limited screen | 87/90 supported commands, 96.7%. Small screen on the earlier 30-field contract. | [Review](gemma-v6-review-20261017.md) |
| Gemma v8 base → tuned | Original 1,320/3,946 → 3,257/3,946, 33.45% → 82.54%. | [Review](gemma-v8-review-20261021.md) |
| Gemma refinement | Original 3,588/3,946, 90.93%. | [Review](gemma-refinement-review-20261021.md) |
| Gemma R2 repair | Original 3,597/3,946, 91.16%, with the original inference path. Eager attention scored 3,717/3,946, 94.20%. | [Review](gemma-repair-review-20261022.md) |
| Gemma schema-v10 repair | Original 2,743/3,946 unchanged R2, 3,682 replay control, 3,649 replay plus repair. The revised labels and prompt explain why this is a separate comparison. | [Review](gemma-policy-review-20261023.md) |
| Retained Gemma parent | Original 3,780/3,946 (95.79%), Targeted 159/214, R4 43/53, Owner 11/21. | [Review](final-teacher-review-20261025.md) |
| Qwen step 421 | Original 3,498/3,946 (88.65%), Targeted 207/214, R4 52/53, Owner 18/21. | [Review](final-teacher-review-20261025.md) |
| Qwen continuation step 1,200 | Original 3,793/3,946 (96.12%), Targeted 213/214, R4 53/53, Owner 18/21. The per-request Original retention gate failed despite the net gain. | [Review](qwen-continuation-review-20261026.md) |

## Generative student accuracy record

| Model or candidate | Original | Targeted | R4 | Owner | Source |
| --- | ---: | ---: | ---: | ---: | --- |
| Earlier causal student | 2,723/3,946 (69.01%) | 90/129 and 126/172 | — | 8/17 | [Review](causal-student-review-20261022.md) |
| TinyStories frozen parent, historical references | **3,322/3,946 (84.19%)** | **189/214 (88.32%)** | 42/53 | 14/21 | [Review](washer-kd-review-20261026.md) |
| Aligned TinyStories step 800, unselected | 3,327/3,946 (84.31%) | 201/214 | 50/53 | 17/21 | [Candidate audit](student-next-improvement-20261027.md) |
| Guarded repair | 3,246/3,946 | 183/214 | — | — | [Review](student-guarded-repair-error-review-20261027.md) |
| Duration copy candidate | 3,318/3,946 (84.09%) | 178/214 | 49/53 | 15/21 | [Review](student-duration-copy-results-20261027.md) |
| Needle student | 249/3,946 (6.31%) | 12/214 | 3/53 | — | [Review](needle-student-failure-review-20261028.md) |

| Later TinyStories evaluation | Current policy | Original eligible | Invalid current-policy outputs |
| --- | ---: | ---: | ---: |
| Frozen parent | 217/319 (68.03%) | 3,309/3,944 (83.90%) | 6 |
| Answer-only, 16 updates | 218/319 (68.34%) | 3,277/3,944 (83.09%) | 10 |
| Answer-only, 32 updates | 221/319 (69.28%) | 3,262/3,944 (82.71%) | 3 |
| Answer-only, 64 updates | 219/319 (68.65%) | 3,169/3,944 (80.35%) | 12 |
| Answer plus span probabilities, 64 updates | 221/319 (69.28%) | 3,159/3,944 (80.10%) | 14 |

The two 64-update arms tied at 180/214 Targeted, 17/21 Owner and 4/21 Numeric. All continuations in the table missed the frozen parent's Original score. The frozen parent remains the reference. [Matched pilot](havells-meeting-content.md) · [Replay results](student-answer-replay-16-32-results-20261104.md)

## Structured student accuracy record

| Experiment | Recorded result | Source |
| --- | --- | --- |
| Earlier BERT compression, 30-field task | FP32 40.30%, ordinary INT4 36.30%, quantization-aware INT4 38.83%. | [Technical review](havells-technical-review-presentation-brief.md) |
| v8 BERT | 1,208/3,788 validation and 832/3,788 test on supported requests. Including rejection, test was 878/3,946. Later matched continuation scored 38.20% FP32 and 40.50% QAT on supported test requests. | [Initial](bert-v8-colab-review-20261018.md) · [Continuation](bert-v8-continuation-review-20261018.md) |
| v8 BERT attention comparison | Supported test was 1,936/3,788 for continued QAT control and 1,918/3,788 for supervised attention. | [Review](bert-v8-attention-review-20261018.md) |
| Later structured encoder | Original 1,865/3,946 (47.26%) and Targeted 69/214. | [Review](washer-encoder-error-review-20261029.md) |
| Encoder loss and focused screens | 81/319 vs 87/319 in loss screen. 146/319 vs 148/319 in focused KD. | [Loss](encoder-loss-screen-results-20261029.md) · [Focused](encoder-focused-training-results-20261029.md) |
| Semantic replay | 150, 156, 165, and 169 out of 319 for uniform/old KD, uniform/broad KD, stratified/old KD, and stratified/broad KD respectively. | [Results](encoder-semantic-replay-results-20261030.md) |
| Option coverage and hard negatives | Coverage tied at 171/319. Hard negatives improved 171/319 to 176/319 while extra option events fell from 111 to 84. | [Coverage](encoder-option-coverage-results-20261031.md) · [Hard negatives](encoder-option-hard25-results-20261031.md) |
| Targeted option KD | Both arms scored 188/319 (58.93%). The targeted change failed its acceptance gates. | [Results](encoder-option-targeted-results-20261031.md) |

Teacher checks during the TinyStories repair runs measured training input readiness. For example, 247/256, 253/256, and finally 256/256 were accepted Qwen answers at successive gates. Only the final successful gate led to the matched student accuracy measurements above. [Full audit](student-full-teacher-audit-errors-20261102.md) · [Batch repair](student-batch-repair-stop-20261102.md) · [Successful gate](student-narrow-v2-kd-run-20261102.md)

## Supplement inventory

Counts below are physical JSONL lines. A version can contain selection copies, repeated training draws, and diagnostics, so the files should be read individually.

**causal_student_v8_20261022**

- [exclusions.jsonl](../data/causal_student_v8_20261022/exclusions.jsonl) · 5 rows
- [human_diagnostic.jsonl](../data/causal_student_v8_20261022/human_diagnostic.jsonl) · 17 rows
- [prior_targeted.jsonl](../data/causal_student_v8_20261022/prior_targeted.jsonl) · 129 rows
- [targeted.jsonl](../data/causal_student_v8_20261022/targeted.jsonl) · 172 rows
- [test.jsonl](../data/causal_student_v8_20261022/test.jsonl) · 3,946 rows
- [train.jsonl](../data/causal_student_v8_20261022/train.jsonl) · 30,637 rows
- [validation.jsonl](../data/causal_student_v8_20261022/validation.jsonl) · 3,939 rows

**causal_student_v9_manual_power_20261022**

- [human_diagnostic.jsonl](../data/causal_student_v9_manual_power_20261022/human_diagnostic.jsonl) · 17 rows
- [migration_receipt.jsonl](../data/causal_student_v9_manual_power_20261022/migration_receipt.jsonl) · 1,772 rows
- [prior_targeted.jsonl](../data/causal_student_v9_manual_power_20261022/prior_targeted.jsonl) · 129 rows
- [targeted.jsonl](../data/causal_student_v9_manual_power_20261022/targeted.jsonl) · 172 rows
- [test.jsonl](../data/causal_student_v9_manual_power_20261022/test.jsonl) · 3,946 rows
- [train.jsonl](../data/causal_student_v9_manual_power_20261022/train.jsonl) · 30,637 rows
- [validation.jsonl](../data/causal_student_v9_manual_power_20261022/validation.jsonl) · 3,939 rows

**data_v3**

- [washing_machine_synthetic_v3_test_3000.jsonl](../data/data_v3/washing_machine_synthetic_v3_test_3000.jsonl) · 3,000 rows
- [washing_machine_synthetic_v3_train_24000.jsonl](../data/data_v3/washing_machine_synthetic_v3_train_24000.jsonl) · 24,000 rows
- [washing_machine_synthetic_v3_validation_3000.jsonl](../data/data_v3/washing_machine_synthetic_v3_validation_3000.jsonl) · 3,000 rows

**data_v4_grouped**

- [washing_machine_synthetic_v4_test_3000.jsonl](../data/data_v4_grouped/washing_machine_synthetic_v4_test_3000.jsonl) · 3,000 rows
- [washing_machine_synthetic_v4_train_24000.jsonl](../data/data_v4_grouped/washing_machine_synthetic_v4_train_24000.jsonl) · 24,000 rows
- [washing_machine_synthetic_v4_validation_3000.jsonl](../data/data_v4_grouped/washing_machine_synthetic_v4_validation_3000.jsonl) · 3,000 rows

**data_v5_leakage_controlled**

- [washing_machine_synthetic_v5_test_3000.jsonl](../data/data_v5_leakage_controlled/washing_machine_synthetic_v5_test_3000.jsonl) · 3,000 rows
- [washing_machine_synthetic_v5_train_24000.jsonl](../data/data_v5_leakage_controlled/washing_machine_synthetic_v5_train_24000.jsonl) · 24,000 rows
- [washing_machine_synthetic_v5_validation_3000.jsonl](../data/data_v5_leakage_controlled/washing_machine_synthetic_v5_validation_3000.jsonl) · 3,000 rows

**data_v6_natural_grouped**

- [teacher_rejections_test_100.jsonl](../data/data_v6_natural_grouped/teacher_rejections_test_100.jsonl) · 100 rows
- [teacher_rejections_train_600.jsonl](../data/data_v6_natural_grouped/teacher_rejections_train_600.jsonl) · 600 rows
- [teacher_rejections_validation_100.jsonl](../data/data_v6_natural_grouped/teacher_rejections_validation_100.jsonl) · 100 rows
- [washing_machine_v6_test_3000.jsonl](../data/data_v6_natural_grouped/washing_machine_v6_test_3000.jsonl) · 3,000 rows
- [washing_machine_v6_train_24000.jsonl](../data/data_v6_natural_grouped/washing_machine_v6_train_24000.jsonl) · 24,000 rows
- [washing_machine_v6_validation_3000.jsonl](../data/data_v6_natural_grouped/washing_machine_v6_validation_3000.jsonl) · 3,000 rows

**data_v7_natural_grouped**

- [legacy_exclusions.jsonl](../data/data_v7_natural_grouped/legacy_exclusions.jsonl) · 887 rows
- [washing_machine_v7_test.jsonl](../data/data_v7_natural_grouped/washing_machine_v7_test.jsonl) · 3,200 rows
- [washing_machine_v7_train.jsonl](../data/data_v7_natural_grouped/washing_machine_v7_train.jsonl) · 25,200 rows
- [washing_machine_v7_validation.jsonl](../data/data_v7_natural_grouped/washing_machine_v7_validation.jsonl) · 3,200 rows

**data_v7_pilot**

- [legacy_power_exclusions.jsonl](../data/data_v7_pilot/legacy_power_exclusions.jsonl) · 590 rows
- [pilot_test.jsonl](../data/data_v7_pilot/pilot_test.jsonl) · 63 rows
- [pilot_train.jsonl](../data/data_v7_pilot/pilot_train.jsonl) · 170 rows
- [pilot_validation.jsonl](../data/data_v7_pilot/pilot_validation.jsonl) · 63 rows

**data_v8_1_refinement_pilot**

- [pilot_development.jsonl](../data/data_v8_1_refinement_pilot/pilot_development.jsonl) · 24 rows
- [pilot_train.jsonl](../data/data_v8_1_refinement_pilot/pilot_train.jsonl) · 45 rows
- [review_queue.jsonl](../data/data_v8_1_refinement_pilot/review_queue.jsonl) · 443 rows

**data_v8_catalogue**

- [migration_receipt.jsonl](../data/data_v8_catalogue/migration_receipt.jsonl) · 715 rows
- [quarantine_receipt.jsonl](../data/data_v8_catalogue/quarantine_receipt.jsonl) · 31 rows
- [washing_machine_v8_test.jsonl](../data/data_v8_catalogue/washing_machine_v8_test.jsonl) · 3,946 rows
- [washing_machine_v8_train.jsonl](../data/data_v8_catalogue/washing_machine_v8_train.jsonl) · 29,885 rows
- [washing_machine_v8_validation.jsonl](../data/data_v8_catalogue/washing_machine_v8_validation.jsonl) · 3,939 rows

**evaluation**

- [student_kd_selection_20261026.jsonl](../data/evaluation/student_kd_selection_20261026.jsonl) · 192 rows

**final_teacher_20261024**

- [original.jsonl](../data/final_teacher_20261024/original.jsonl) · 3,946 rows
- [owner_21.jsonl](../data/final_teacher_20261024/owner_21.jsonl) · 21 rows
- [r4_development.jsonl](../data/final_teacher_20261024/r4_development.jsonl) · 53 rows
- [selection_natural.jsonl](../data/final_teacher_20261024/selection_natural.jsonl) · 396 rows
- [selection_original.jsonl](../data/final_teacher_20261024/selection_original.jsonl) · 768 rows
- [selection_targeted.jsonl](../data/final_teacher_20261024/selection_targeted.jsonl) · 214 rows
- [targeted.jsonl](../data/final_teacher_20261024/targeted.jsonl) · 214 rows
- [train.jsonl](../data/final_teacher_20261024/train.jsonl) · 19,200 rows

**gemma_policy_v10_20261023**

- [exclusions.jsonl](../data/gemma_policy_v10_20261023/exclusions.jsonl) · 160 rows
- [human_diagnostic.jsonl](../data/gemma_policy_v10_20261023/human_diagnostic.jsonl) · 17 rows
- [migration_receipt.jsonl](../data/gemma_policy_v10_20261023/migration_receipt.jsonl) · 4,518 rows
- [prior_targeted.jsonl](../data/gemma_policy_v10_20261023/prior_targeted.jsonl) · 129 rows
- [supplement_development.jsonl](../data/gemma_policy_v10_20261023/supplement_development.jsonl) · 168 rows
- [supplement_train.jsonl](../data/gemma_policy_v10_20261023/supplement_train.jsonl) · 511 rows
- [targeted.jsonl](../data/gemma_policy_v10_20261023/targeted.jsonl) · 172 rows
- [test.jsonl](../data/gemma_policy_v10_20261023/test.jsonl) · 3,946 rows
- [train.jsonl](../data/gemma_policy_v10_20261023/train.jsonl) · 30,637 rows
- [validation.jsonl](../data/gemma_policy_v10_20261023/validation.jsonl) · 3,939 rows

**gemma_policy_v10_20261023_r4**

- [supplement_development.jsonl](../data/gemma_policy_v10_20261023_r4/supplement_development.jsonl) · 53 rows
- [supplement_train.jsonl](../data/gemma_policy_v10_20261023_r4/supplement_train.jsonl) · 347 rows

**gemma_policy_v10_20261023_r4b**

- [supplement_development.jsonl](../data/gemma_policy_v10_20261023_r4b/supplement_development.jsonl) · 53 rows
- [supplement_train.jsonl](../data/gemma_policy_v10_20261023_r4b/supplement_train.jsonl) · 347 rows

**gemma_policy_v10_20261023_r5**

- [supplement_train.jsonl](../data/gemma_policy_v10_20261023_r5/supplement_train.jsonl) · 97 rows

**gemma_policy_v10_20261023_run1**

- [exclusions.jsonl](../data/gemma_policy_v10_20261023_run1/exclusions.jsonl) · 48 rows
- [human_diagnostic.jsonl](../data/gemma_policy_v10_20261023_run1/human_diagnostic.jsonl) · 17 rows
- [migration_receipt.jsonl](../data/gemma_policy_v10_20261023_run1/migration_receipt.jsonl) · 4,518 rows
- [prior_targeted.jsonl](../data/gemma_policy_v10_20261023_run1/prior_targeted.jsonl) · 129 rows
- [supplement_development.jsonl](../data/gemma_policy_v10_20261023_run1/supplement_development.jsonl) · 214 rows
- [supplement_train.jsonl](../data/gemma_policy_v10_20261023_run1/supplement_train.jsonl) · 577 rows
- [targeted.jsonl](../data/gemma_policy_v10_20261023_run1/targeted.jsonl) · 172 rows
- [test.jsonl](../data/gemma_policy_v10_20261023_run1/test.jsonl) · 3,946 rows
- [train.jsonl](../data/gemma_policy_v10_20261023_run1/train.jsonl) · 30,637 rows
- [validation.jsonl](../data/gemma_policy_v10_20261023_run1/validation.jsonl) · 3,939 rows

**gemma_policy_v10_20261024_r6**

- [supplement_train.jsonl](../data/gemma_policy_v10_20261024_r6/supplement_train.jsonl) · 319 rows

**gemma_refinement_20261021**

- [development.jsonl](../data/gemma_refinement_20261021/development.jsonl) · 129 rows
- [exclusions.jsonl](../data/gemma_refinement_20261021/exclusions.jsonl) · 63 rows
- [train.jsonl](../data/gemma_refinement_20261021/train.jsonl) · 305 rows

**gemma_repair_20261021**

- [development.jsonl](../data/gemma_repair_20261021/development.jsonl) · 172 rows
- [exclusions.jsonl](../data/gemma_repair_20261021/exclusions.jsonl) · 42 rows
- [regression.jsonl](../data/gemma_repair_20261021/regression.jsonl) · 13 rows
- [train.jsonl](../data/gemma_repair_20261021/train.jsonl) · 452 rows

**student_duration_copy_20261027**

- [replay.jsonl](../data/student_duration_copy_20261027/replay.jsonl) · 18,454 rows
- [supplement.jsonl](../data/student_duration_copy_20261027/supplement.jsonl) · 801 rows
- [validation_spans.jsonl](../data/student_duration_copy_20261027/validation_spans.jsonl) · 96 rows

**student_duration_copy_20261027_r2**

- [replay.jsonl](../data/student_duration_copy_20261027_r2/replay.jsonl) · 18,908 rows
- [supplement.jsonl](../data/student_duration_copy_20261027_r2/supplement.jsonl) · 801 rows
- [validation_spans.jsonl](../data/student_duration_copy_20261027_r2/validation_spans.jsonl) · 96 rows

**student_duration_copy_20261027_r3**

- [replay.jsonl](../data/student_duration_copy_20261027_r3/replay.jsonl) · 18,945 rows
- [supplement.jsonl](../data/student_duration_copy_20261027_r3/supplement.jsonl) · 801 rows
- [validation_spans.jsonl](../data/student_duration_copy_20261027_r3/validation_spans.jsonl) · 96 rows

**student_kd_aligned_20261026**

- [numeric_diagnostic.jsonl](../data/student_kd_aligned_20261026/numeric_diagnostic.jsonl) · 21 rows
- [train_extra.jsonl](../data/student_kd_aligned_20261026/train_extra.jsonl) · 2,032 rows

**student_kd_repair_20261026**

- [train.jsonl](../data/student_kd_repair_20261026/train.jsonl) · 1,053 rows
- [validation.jsonl](../data/student_kd_repair_20261026/validation.jsonl) · 578 rows

**student_kd_repair_20261026_r2**

- [train.jsonl](../data/student_kd_repair_20261026_r2/train.jsonl) · 1,137 rows
- [validation.jsonl](../data/student_kd_repair_20261026_r2/validation.jsonl) · 626 rows

**student_repair_contrasts_20261027**

- [train.jsonl](../data/student_repair_contrasts_20261027/train.jsonl) · 32 rows
- [validation.jsonl](../data/student_repair_contrasts_20261027/validation.jsonl) · 32 rows

**student_repair_contrasts_20261027_r2**

- [train.jsonl](../data/student_repair_contrasts_20261027_r2/train.jsonl) · 32 rows
- [validation.jsonl](../data/student_repair_contrasts_20261027_r2/validation.jsonl) · 32 rows

**student_span_pilot_20261027**

- [train.jsonl](../data/student_span_pilot_20261027/train.jsonl) · 146 rows
- [validation.jsonl](../data/student_span_pilot_20261027/validation.jsonl) · 94 rows

**student_span_pilot_20261027_r2**

- [train.jsonl](../data/student_span_pilot_20261027_r2/train.jsonl) · 148 rows
- [validation.jsonl](../data/student_span_pilot_20261027_r2/validation.jsonl) · 96 rows

**v7_smoke_20261017**

- [legacy_exclusions.jsonl](../data/v7_smoke_20261017/legacy_exclusions.jsonl) · 887 rows
- [washing_machine_v7_test.jsonl](../data/v7_smoke_20261017/washing_machine_v7_test.jsonl) · 41 rows
- [washing_machine_v7_train.jsonl](../data/v7_smoke_20261017/washing_machine_v7_train.jsonl) · 238 rows
- [washing_machine_v7_validation.jsonl](../data/v7_smoke_20261017/washing_machine_v7_validation.jsonl) · 41 rows

**v8_development_20261017**

- [migration_receipt.jsonl](../data/v8_development_20261017/migration_receipt.jsonl) · 715 rows
- [quarantine_receipt.jsonl](../data/v8_development_20261017/quarantine_receipt.jsonl) · 31 rows
- [washing_machine_v8_test.jsonl](../data/v8_development_20261017/washing_machine_v8_test.jsonl) · 3,879 rows
- [washing_machine_v8_train.jsonl](../data/v8_development_20261017/washing_machine_v8_train.jsonl) · 29,757 rows
- [washing_machine_v8_validation.jsonl](../data/v8_development_20261017/washing_machine_v8_validation.jsonl) · 3,886 rows
