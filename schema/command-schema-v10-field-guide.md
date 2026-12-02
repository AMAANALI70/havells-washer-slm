# Version-10 washing-command field guide

> Files referenced here that belong to the original working repositories are named in plain text; they are not part of this review repository.

Source of truth: `data/command_contract_v10.py`, inheriting the allowed values
and 40 canonical fields from `data/command_contract_v8.py` and
`data/command_contract.py`. This is a semantic request schema, not a list of
operations that any one machine can execute. The exact catalogue names come
from `data/lloyd_catalogue_inventory.py`.

The model's compact transport in `model/cycle_command_codec.py` emits the
intent and only non-default fields, using short keys. The decoder expands that
transport into the 40-field canonical object and validates it. A later
deterministic layer checks machine state, capability, limits and safety before
requesting a controller operation. Rejection is the separate output
`{"reject":true}`.

Canonical null/empty values are placeholders for unmentioned details, not
physical machine settings. The device-default policy
defines when the deterministic layer may apply a verified model-specific
default or an equivalent operation. It must not silently replace a requested
programme, constraint or exact setting with an incompatible default.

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

## Allowed intent categories (24 values)

| Category | Intents |
| --- | --- |
| Cycle control | `START_CYCLE`, `START_NEW_CYCLE`, `RESUME`, `STOP`, `CANCEL` |
| Programme and settings | `SELECT_PROGRAM`, `SET_TEMPERATURE`, `SET_SPIN_SPEED`, `SET_WATER_LEVEL`, `SET_WASH_DURATION`, `SET_SOAK`, `SET_RINSE`, `SET_DRY`, `SET_DELAY`, `SET_SPIN_DURATION`, `SET_HEATER_MODE`, `SET_CUSTOM_WASH_MODE` |
| Named functions | `ENABLE_OPTION`, `DISABLE_OPTION` |
| Questions | `QUERY_STATUS`, `QUERY_REMAINING_TIME`, `QUERY_PROGRAM` |
| Other requests | `REQUEST_RELOAD`, `SAVE_FAVOURITE` |

Ordinary “turn on the washing machine” means `START_CYCLE` (run the wash) in
this project. `STOP` is a hold that preserves progress. Electrical power-on
and power-off remain manual. `RESUME` explicitly requires the same unfinished
wash; `START_NEW_CYCLE` explicitly requests a fresh cycle; `CANCEL` ends a
cycle. These distinctions require verified controller state to implement.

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

## Programme vocabulary (61 IDs)

`program_concept` can be null or one of these IDs. Different names remain
distinct where equivalent behaviour has not been established:

```text
MY_CYCLE, COTTON, SYNTHETIC, MIXED, BABY_CARE, SPORTS, JEANS,
QUICK_45_15, STEAM_TREAT, ECO_40_60, TWENTY_C, WOOL, SPIN,
DRUM_CLEAN, BED_LINEN, SWIFT_15, RINSE_SPIN, SELF_CLEAN,
INTENSIVE, NORMAL, ECO_WASH, STAIN_WASH, ANTI_BACTERIAL,
QUICK, DELICATE, TUB_CLEAN, DOWNLOADED, FAVOURITE, WHITES,
ACTIVE_PRO, REGULAR, POWER, STAIN_REMOVER, WHITE_CLOTHS,
ENERGY_SAVER, WRINKLE_FREE, AQUA_SAVER, DRUM_HYGIENE, HEAVY,
POWER_SAVER, WATER_SAVER, SWIFT_WASH, SOFT_WASH, SMART_SELECT,
SYNTHETIC_SARI, COTTON_30, AIR_DRY_SPIN, GENTLE, BABY_WEAR,
STRONG_WASH, INTENSE, ULTRA_PLUS, STRONG, STRONGEST, WARM_MIX,
HOT_WASH, STAIN_FREE, GERM_FREE, RINSE, DRAIN, DRY
```

Examples of distinctions: `WOOL` and `GENTLE` are different programmes;
`QUICK`, `SWIFT_15` and `QUICK_45_15` are different names; `COTTON` and `WOOL`
can each be a programme or a load type. The user clarified that “dirty clothes”
requests a `HEAVY` wash in this project. “Wash these woollen clothes carefully”
means `load_type=WOOL` and an inferred `GENTLE` programme; it does not select
the named `WOOL` programme unless that is requested separately.

## Named options (20 IDs)

`options` and `disabled_options` are lists of distinct IDs from:

```text
STEAM, EXTRA_RINSE, PREWASH, STAIN_REMOVAL, SOAK, DRUM_CLEAN,
CHILD_LOCK, STEAM_HYGIENE, INTELLI_STEAM, AUTO_DOSE,
STAIN_MASTER, BOOST_WASH, INSTA_WASH, SHOWER_RINSE,
SPECIAL_DETERGENT_MIX, WATER_SHOWER_360, SELF_STERILIZATION_90,
AQUA_SAVE_WASH, ANTI_TANGLE, ACTIVE_SOAK
```

The same option cannot appear in both lists. These shared vocabularies cover
catalogue requests across multiple models; per-model support and execution
remain unimplemented and must be verified before use.
