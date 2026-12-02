# Havells washing machine command dataset

This dataset teaches the student to turn a natural-language washing machine request into a structured command. Each JSONL line has an `id` for traceability, an `input` containing the request, and an `output` containing the expected interpretation. The command describes what the user asked for. The controller separately determines whether the connected washer can carry it out in its current state.

## Which dataset this describes

The main reference here is the [current policy export](../model/exports/encoder_semantic_repair_20261029_r1/manifest.json), which uses command schema v10. It contains 19,734 training rows and 319 development validation rows. The latest TinyStories continuation selects 256 distinct TRAIN requests from this export. The expected labels check Qwen's independently generated answers. Both student arms learn from the accepted Qwen answers, and one arm also uses the teacher's probabilities.

## Where the evaluation scores come from

Each evaluation request has a reference command where labels are available. The evaluator parses the student's answer and checks whether the whole canonical command equals that reference. A schema-valid answer with one wrong field is still a miss. A correctly predicted rejection also counts as a match. The scores below are measured on the host. [Pilot evaluator](../model/run_student_span_kd_pilot.py)

| Suite | Origin and purpose | Rows in the current export |
| --- | --- | ---: |
| [Original](../model/exports/encoder_semantic_repair_20261029_r1/evaluation/original.jsonl) | Broad synthetic test split carried forward from the original catalogue dataset through the policy export. It covers ordinary controls, programmes, settings, options, and rejections. | 3,946 total, 3,944 eligible after two policy ambiguity flags |
| [Targeted](../model/exports/encoder_semantic_repair_20261029_r1/evaluation/targeted.jsonl) | Purpose-built supplemental development requests from the schema-v10 run1 pack. They stress distinctions such as option on/off and corrections. | 214 |
| [R4 development](../model/exports/encoder_semantic_repair_20261029_r1/evaluation/r4_development.jsonl) | Separate supplemental development set from the R4b policy iteration. It measures behavior on that earlier development set. | 53 |
| [Owner 21](../model/exports/encoder_semantic_repair_20261029_r1/evaluation/owner_21.jsonl) | Owner-provided development requests with reference labels. They include natural phrasing and compound requests. | 21 |
| [Owner 24](../model/exports/encoder_semantic_repair_20261029_r1/evaluation/owner_24.jsonl) | Separate owner request set with inputs only in this export. It supports reviewing predictions. There is no reference-based accuracy to report. | 24 |
| [Numeric diagnostic](../model/exports/encoder_semantic_repair_20261029_r1/evaluation/numeric_diagnostic.jsonl) | Dedicated diagnostic from the aligned student KD preparation. It tests exact numbers and whether each number lands in the correct field, such as wash versus soak duration. | 21 |
| [Current-policy validation](../model/exports/encoder_semantic_repair_20261029_r1/validation.jsonl) | Development split of the current semantic-repair export, scored against current-policy references. | 319 |

[Suite assembly and lineage](../data/prepare_final_teacher.py) · [Numeric and owner diagnostic inputs](../data/prepare_student_span_pilot.py)

### Historical TinyStories checkpoint

These are the original development results for the selected TinyStories checkpoint after training with human-approved commands plus Qwen probability supervision. The earlier review reproduced the reported scores by independently parsing the archived raw predictions. [Historical evaluation and error counts](washer-kd-review-20261026.md)

| Suite | Whole-command matches | Accuracy |
| --- | ---: | ---: |
| Original | 3,322/3,946 | **84.19%** |
| Targeted | 189/214 | **88.32%** |
| R4 development | 42/53 | **79.25%** |
| Owner 21 | 14/21 | **66.67%** |

### Later TinyStories continuation

The completed Kaggle comparison, version 364770921, evaluated the frozen parent and two continuations from those same weights. Both continuations trained on the same 256 Qwen answers. The second also used Qwen probabilities. The table uses the results transcribed in the project review. [Project results and saved-run link](havells-meeting-content.md)

| Suite | Frozen parent | Qwen answers | Qwen answers + probabilities |
| --- | ---: | ---: | ---: |
| Current-policy validation | 217/319 (68.03%) | 219/319 (68.65%) | 221/319 (69.28%) |
| Original suite, pilot scoring | 3,309/3,944 (83.90%) | 3,169/3,944 (80.35%) | 3,159/3,944 (80.10%) |

The project review also reports that the two continuations tied on Targeted at **180/214 (84.11%)**, Owner 21 at **17/21 (80.95%)**, and Numeric at **4/21 (19.05%)**. It reports **6, 12, and 14** invalid outputs in the main comparison, in checkpoint order. Invalid outputs are counts of answers that failed parsing or validation. The parent and the continuations should be compared within the same evaluation row. The historical 84.19% and the later 83.90% use the same starting weights but different evaluation counts and scoring contexts. The earlier raw results and the later project readout establish their respective numerators.

The structured encoder's **188/319 (58.93%)** came from a separate matched encoder experiment on the current development pack. Both encoder arms scored 188. For comparison with TinyStories, the relevant TinyStories row is the 319-request current-policy validation row, with the model and run identified. [Encoder experiment results](encoder-option-targeted-results-20261031.md)

## How to read an output

A supported command has one main intent and 39 additional fields. A rejection is the separate object `{"reject": true}`, used for requests the annotation policy cannot represent, such as explicitly disconnecting electrical power. In the examples below, omitted fields are shown implicitly. Full dataset rows include every canonical field on a supported command. Null means unspecified, false means explicitly off, and 0 rpm means explicitly no spin. An empty option list leaves that polarity unspecified.

- **Action vs. setting.** “Wash for 18 minutes” requests a run with `wash_duration=18`. “Set the wash duration to 18 minutes” requests the same value with intent `SET_WASH_DURATION`.
- **Programme vs. load.** “Wash these cotton clothes on Gentle” gives `program_concept=GENTLE` and `load_type=COTTON`. “Wash these wool items carefully” gives an inferred Wool programme and an explicitly stated Wool load under the current teacher policy. A direct request for the Wool programme gives `WOOL` as the programme.
- **Final correction.** “Wash for 35 minutes, actually 18” keeps the run intent and records 18. A correction to one setting preserves independent settings. The active instruction matters more than the mere order in which words such as “enable” and “disable” appear.
- **Setting vs. restriction.** “Avoid hot water” records `NOT_HOT` without choosing a temperature. “Spin for five minutes” refers to time. “Spin at 800 rpm” refers to speed.
- **Stages vs. options.** A soak duration belongs to `soak_duration`. A named Active Soak option belongs in an option list. An explicit Active Soak timing request can carry both the stage and named option under the applicable policy. A pure toggle uses option intent and the appropriate polarity list.
- **Named labels.** “Select Power and leave the washer idle” refers to the `POWER` programme. “Save this setup to My Cycle” asks to save a favourite. “Select My Cycle” asks to select the stored programme. A programme name containing a number does not fill a separate numeric setting.
- **Compound request.** “Soak for 12 minutes, then wash for 18 minutes” records a run with `soak=true`, `soak_duration=12`, and `wash_duration=18`.

The current teacher policy treats "gently" as an expressed Gentle programme. It treats "carefully" as an inference, using Wool for careful washing of wool clothes. Dirty wording supplies heavy soil without automatically selecting the Heavy programme. These rules differ from some older field-guide examples. "Make the wash last 18 minutes" uses the run intent under this policy. Explicit setting-only wording takes the setting intent. [Frozen teacher policy](../model/exports/encoder_semantic_repair_20261029_r1/teacher-system.txt)

## Intent glossary

| Intent | What the category means | Example wording |
| --- | --- | --- |
| `START_CYCLE` | Run the wash. Start when ready, continue when paused, and avoid duplicating an already running operation. | “Start washing this load.” |
| `START_NEW_CYCLE` | Explicitly request a fresh cycle. | “Start a brand-new wash cycle.” |
| `RESUME` | Continue the same unfinished cycle. | “Resume the wash I paused.” |
| `STOP` | Pause or hold the wash while preserving progress. | “Stop the washer for now.” |
| `CANCEL` | End the current cycle. | “Cancel this wash.” |
| `SELECT_PROGRAM` | Select the named programme and leave start as a separate action. | “Select Delicate and wait.” |
| `SET_TEMPERATURE` | Change or restrict wash temperature. | “Set the temperature to 40 °C.” |
| `SET_SPIN_SPEED` | Change or restrict the spin rate in rpm or by named level. | “Set spin speed to 800 rpm.” |
| `SET_WATER_LEVEL` | Change the requested fill level. | “Set the water level to high.” |
| `SET_WASH_DURATION` | Set the wash stage time. | “Set the wash timer to 18 minutes.” |
| `SET_SOAK` | Set the soak stage or its duration. | “Set the soak stage to 12 minutes.” |
| `SET_RINSE` | Set the number of rinses. | “Set two rinses.” |
| `SET_DRY` | Configure drying, its duration, or a named drying method. | “Set drying to 20 minutes.” |
| `SET_DELAY` | Set the requested delay before a cycle. | “Set the start delay to 60 minutes.” |
| `SET_SPIN_DURATION` | Set the length of the spin stage. | “Set the spin time to five minutes.” |
| `SET_HEATER_MODE` | Set a named heater mode. | “Set the heater mode to Germ Free.” |
| `SET_CUSTOM_WASH_MODE` | Set a named custom wash mode. | “Set the custom wash mode to Gentle.” |
| `ENABLE_OPTION` | Turn a named function on. | “Enable Extra Rinse.” |
| `DISABLE_OPTION` | Turn a named function off. | “Disable Extra Rinse.” |
| `QUERY_STATUS` | Ask what state the washer is in. | “Is the washer running?” |
| `QUERY_REMAINING_TIME` | Ask how much time is left. | “How many minutes are left?” |
| `QUERY_PROGRAM` | Ask which programme is selected or running. | “Which programme is selected?” |
| `REQUEST_RELOAD` | Request an opportunity to add laundry. The controller determines whether reload is available. | “Let me add another shirt.” |
| `SAVE_FAVOURITE` | Store the current setup as a saved favourite. | “Save this setup as my favourite.” |

In this policy, ordinary “turn on the washer” means run and ordinary “turn off the washer” means hold. Explicit electrical power remains manual. The 24 intents plus rejection are the top-level outcome categories. Programmes, options, settings, and sources supply details within a command.

## Field groups (40 fields total)

| Group | Fields | Count | Meaning |
| --- | --- | ---: | --- |
| Main goal | `intent` | 1 | Requested action or query. |
| Programme and load | `program_concept`, `program_source`, `load_type`, `load_type_source`, `soil_level`, `soil_level_source`, `stain_type`, `stain_type_source` | 8 | Requested programme and descriptions of the clothes. |
| Temperature, spin and water | `temperature`, `temperature_source`, `temperature_constraint`, `spin_speed`, `spin_speed_source`, `spin_speed_constraint`, `water_level`, `water_level_source`, `water_level_constraint` | 9 | Requested settings or negative restrictions. |
| Wash stages and durations | `wash_duration`, `wash_duration_source`, `soak`, `soak_source`, `soak_duration`, `rinse_count`, `dry`, `dry_source`, `dry_duration` | 9 | Requested wash, soak, rinse and drying stages. Durations are minutes. |
| Functions and priorities | `options`, `disabled_options`, `constraints` | 3 | Named functions to enable/disable and qualitative goals. |
| Additional catalogue settings | `spin_duration`, `spin_duration_source`, `delay_duration`, `delay_duration_source`, `dry_mode`, `dry_mode_source`, `heater_mode`, `heater_mode_source`, `custom_wash_mode`, `custom_wash_mode_source` | 10 | Additional timings and named methods/modes. |

Each `*_source` field is `USER`, `INFERRED`, or `UNSPECIFIED`. `USER` means the
request expressed the value; `INFERRED` means the interpretation derived it
from a natural description; `UNSPECIFIED` accompanies a null value. Fields
without a source companion, such as `soak_duration`, still need to retain the
user's exact requested value. Unmentioned values remain null/empty after
decoding. A null programme is not a request for `NORMAL`.

## Values in the other fields

| Field | Allowed non-null values or range |
| --- | --- |
| `load_type` | `COTTON`, `SYNTHETIC`, `DELICATE`, `WOOL`, `JEANS`, `MIXED`, `BABY_CLOTHES` |
| `soil_level` | `LIGHT`, `NORMAL`, `HEAVY` |
| `stain_type` | `OIL`, `FOOD`, `DIRT`, `SWEAT` |
| `temperature` | `COLD`, `WARM`, `HOT`, or 20, 30, 40, 60, 90 °C |
| `temperature_constraint` | `NOT_HOT`, `NOT_COLD` |
| `spin_speed` | `LOW`, `MEDIUM`, `HIGH`, or 0, 400, 600, 800, 1000, 1200, 1400, 1500 rpm |
| `spin_speed_constraint` | `NOT_HIGH`, `NOT_LOW` |
| `water_level` | `LOW`, `MEDIUM`, `HIGH`, `AUTO` |
| `water_level_constraint` | No non-null value is currently supported. |
| `wash_duration`, `soak_duration`, `dry_duration`, `spin_duration`, `delay_duration` | Integer 1–1440 minutes in the representation; actual device limits may be narrower. |
| `soak`, `dry` | `true` or `false`; null if not requested. A soak/dry duration requires `true`. |
| `rinse_count` | 1, 2, or 3. |
| `dry_mode` | `AIR_DRY_SPIN`, `SWIFT_DRY`, `VENTED_DRY` |
| `heater_mode` | `STEAM`, `GERM_FREE`, `HOT`, `WARM` |
| `custom_wash_mode` | `MAX_DRY`, `EXTRA`, `MEDIUM`, `GENTLE` |
| `constraints` | Any of `cleaning_priority`, `fabric_care_priority`, `time_priority`, each with value `HIGH`. |

`temperature` and `temperature_constraint` cannot both be non-null in one
command, and likewise for `spin_speed` and `spin_speed_constraint`. A negative
restriction such as `NOT_COLD` never invents an exact temperature. The
representational duration range is not a claim that the washer accepts every
value within it.


## Reading related fields together

- Load type describes the material or kind of laundry. Soil level describes how dirty it is. Stain type identifies what caused the stain. These describe the load even when the user specifies a different programme.
- Temperature, spin speed, and water level describe heat, rotation rate, and fill level respectively. Their source fields describe where the value came from. A water level of AUTO requests automatic fill selection. The water-level constraint field is reserved and stays null.
- Soak and dry each record whether the stage was requested and how that decision was established. Their duration fields record how long the stage should last. Dry mode adds the named method and has its own source.
- Rinse count records a requested number of rinses. An Extra Rinse toggle belongs in the option lists. The option lists separately record on and off requests.
- Wash and spin duration describe stage lengths. Delay duration describes the wait before starting. Each records its own source.
- Heater mode selects the named heating treatment. Custom wash mode selects the named setting on the custom wash control. Each records its own source.
- Cleaning, fabric-care, and time priorities preserve qualitative goals. Several can coexist. A priority alone does not supply an exact temperature, speed, or duration.

## Catalogue label glossary

The descriptions below explain the category names for annotation. They describe the requested identity or advertised purpose. Cycle parameters and per-model support depend on the appliance. Each ID within a row remains independently selectable.

| Programme family | Individual programme IDs and meanings |
| --- | --- |
| Saved and downloaded | `MY_CYCLE` and `FAVOURITE` are distinct saved-programme names. `DOWNLOADED` is the downloaded programme. |
| Fabric and load | `COTTON` is the cotton programme, `COTTON_30` the named Cotton 30 programme, `SYNTHETIC` the synthetics programme, `SYNTHETIC_SARI` the synthetic sari programme, `MIXED` the mixed-load programme, `WOOL` the wool programme, `JEANS` the denim programme, `SPORTS` the sportswear programme, and `BED_LINEN` the bedding programme. |
| Baby and white laundry | `BABY_CARE` and `BABY_WEAR` are separate baby-laundry names. `WHITES` and `WHITE_CLOTHS` are separate names for white-laundry programmes. |
| Quick | `QUICK` is Quick, `QUICK_45_15` is Quick 45–15, `SWIFT_15` is Swift 15, and `SWIFT_WASH` is Swift Wash. Each is a named quick-cycle choice. |
| Everyday and automatic | `NORMAL` is Normal, `REGULAR` is Regular, `ACTIVE_PRO` is Active Pro, and `SMART_SELECT` is Smart Select. Preserve the selected name. |
| Fabric care | `DELICATE` is Delicate, `GENTLE` is Gentle, `SOFT_WASH` is Soft Wash, and `WRINKLE_FREE` is Wrinkle Free. The names indicate different fabric-care choices. |
| Strong cleaning | `HEAVY` is Heavy, `POWER` is Power, `INTENSIVE` is Intensive, `INTENSE` is Intense, `STRONG_WASH` is Strong Wash, `STRONG` is Strong, `STRONGEST` is Strongest, and `ULTRA_PLUS` is Ultra Plus. Preserve the individual named cycle. |
| Stains | `STAIN_WASH`, `STAIN_REMOVER`, and `STAIN_FREE` name distinct stain-focused programmes. |
| Heat and hygiene | `TWENTY_C` is the named 20 °C cycle, `WARM_MIX` is Warm Mix, `HOT_WASH` is Hot Wash, `STEAM_TREAT` is Steam Treat, `ANTI_BACTERIAL` is Anti Bacterial, and `GERM_FREE` is Germ Free. |
| Saving resources | `ECO_40_60` is Eco 40–60, `ECO_WASH` is Eco Wash, `ENERGY_SAVER` is Energy Saver, `POWER_SAVER` is Power Saver, `AQUA_SAVER` is Aqua Saver, and `WATER_SAVER` is Water Saver. |
| Washer cleaning | `DRUM_CLEAN`, `TUB_CLEAN`, `SELF_CLEAN`, and `DRUM_HYGIENE` are distinct washer-cleaning programmes. |
| Standalone and combined stages | `SPIN` is Spin, `RINSE` is Rinse, `RINSE_SPIN` combines rinse and spin, `DRAIN` is Drain, `DRY` is Dry, and `AIR_DRY_SPIN` is Air Dry/Spin. |

| Named option | What it refers to |
| --- | --- |
| `STEAM` | The plain Steam function. |
| `EXTRA_RINSE` | The extra rinse function. |
| `PREWASH` | A prewash before the main wash. |
| `STAIN_REMOVAL` | The named Stain Removal function. |
| `SOAK` | The ordinary named Soak function. |
| `DRUM_CLEAN` | Drum Clean when requested as a function. The same ID exists separately in the programme field. |
| `CHILD_LOCK` | The child lock control function. |
| `STEAM_HYGIENE` | The specific Steam Hygiene function. |
| `INTELLI_STEAM` | The specific Intelli Steam function. |
| `AUTO_DOSE` | Automatic detergent dosing. |
| `STAIN_MASTER` | The named Stain Master function. |
| `BOOST_WASH` | The named Boost Wash function. |
| `INSTA_WASH` | The named Insta Wash function. |
| `SHOWER_RINSE` | The named shower-style rinse function. |
| `SPECIAL_DETERGENT_MIX` | The named detergent-mixing function. |
| `WATER_SHOWER_360` | The named 360 Water Shower function. |
| `SELF_STERILIZATION_90` | The named Self Sterilization 90 function. |
| `AQUA_SAVE_WASH` | The named Aqua Save Wash function. |
| `ANTI_TANGLE` | The function aimed at reducing tangling. |
| `ACTIVE_SOAK` | The specific Active Soak function, distinct from ordinary Soak. |

The field tells you how to read a reused name. `STEAM` in `heater_mode` selects the heater mode. `STEAM` in `options` requests enabling the named function. `AIR_DRY_SPIN` in `dry_mode` specifies a drying method, while the same ID in `program_concept` identifies a programme. A dry mode requires `dry=true`.

## Observed category counts

Each row counts once by its main intent or rejection. A command can also have several settings or options, so these counts describe main goals only. Zero means the schema allows a category that has no examples in that split.

| Category | TRAIN | Validation |
| --- | ---: | ---: |
| `CANCEL` | 566 | 4 |
| `DISABLE_OPTION` | 1,048 | 23 |
| `ENABLE_OPTION` | 1,049 | 22 |
| `QUERY_PROGRAM` | 463 | 3 |
| `QUERY_REMAINING_TIME` | 459 | 3 |
| `QUERY_STATUS` | 458 | 4 |
| `REQUEST_RELOAD` | 7 | 2 |
| `RESUME` | 498 | 4 |
| `SAVE_FAVOURITE` | 7 | 2 |
| `SELECT_PROGRAM` | 1,287 | 30 |
| `SET_CUSTOM_WASH_MODE` | 29 | 2 |
| `SET_DELAY` | 48 | 2 |
| `SET_DRY` | 478 | 4 |
| `SET_HEATER_MODE` | 25 | 2 |
| `SET_RINSE` | 661 | 5 |
| `SET_SOAK` | 939 | 9 |
| `SET_SPIN_DURATION` | 13 | 2 |
| `SET_SPIN_SPEED` | 848 | 3 |
| `SET_TEMPERATURE` | 791 | 10 |
| `SET_WASH_DURATION` | 738 | 13 |
| `SET_WATER_LEVEL` | 647 | 4 |
| `START_CYCLE` | 6,445 | 136 |
| `START_NEW_CYCLE` | 41 | 3 |
| `STOP` | 643 | 10 |
| `REJECT` | 1,546 | 17 |
| **Total** | **19,734** | **319** |

[Schema v10 implementation](../data/command_contract_v10.py) · [Catalogue inventory](lloyd-catalogue-inventory.md) · [Earlier v8 dataset and lineage](gemma-v8-catalogue-dataset.md)
