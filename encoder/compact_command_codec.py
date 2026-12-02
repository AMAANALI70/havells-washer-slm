"""Lossless short targets for a future washing-machine causal Transformer.

The codec represents only fields that differ from the canonical defaults. It is
for model training and output parsing; it does not authorize hardware actions.
"""

from __future__ import annotations

import copy
import json
import statistics
from pathlib import Path


DEFAULTS = {
    "intent": None,
    "program_concept": None,
    "program_source": "UNSPECIFIED",
    "load_type": None,
    "load_type_source": "UNSPECIFIED",
    "soil_level": None,
    "soil_level_source": "UNSPECIFIED",
    "stain_type": None,
    "stain_type_source": "UNSPECIFIED",
    "temperature": None,
    "temperature_source": "UNSPECIFIED",
    "temperature_constraint": None,
    "spin_speed": None,
    "spin_speed_source": "UNSPECIFIED",
    "spin_speed_constraint": None,
    "water_level": None,
    "water_level_source": "UNSPECIFIED",
    "water_level_constraint": None,
    "wash_duration": None,
    "wash_duration_source": "UNSPECIFIED",
    "soak": None,
    "soak_source": "UNSPECIFIED",
    "soak_duration": None,
    "rinse_count": None,
    "dry": None,
    "dry_source": "UNSPECIFIED",
    "dry_duration": None,
    "options": [],
    "disabled_options": [],
    "constraints": {},
}

# Short keys reduce generated characters while retaining every canonical field.
KEYS = {
    "intent": "i",
    "program_concept": "p",
    "program_source": "ps",
    "load_type": "l",
    "load_type_source": "ls",
    "soil_level": "s",
    "soil_level_source": "ss",
    "stain_type": "st",
    "stain_type_source": "sts",
    "temperature": "t",
    "temperature_source": "ts",
    "temperature_constraint": "tc",
    "spin_speed": "r",
    "spin_speed_source": "rs",
    "spin_speed_constraint": "rc",
    "water_level": "w",
    "water_level_source": "ws",
    "water_level_constraint": "wc",
    "wash_duration": "d",
    "wash_duration_source": "ds",
    "soak": "k",
    "soak_source": "ks",
    "soak_duration": "kd",
    "rinse_count": "n",
    "dry": "y",
    "dry_source": "ys",
    "dry_duration": "yd",
    "options": "o",
    "disabled_options": "x",
    "constraints": "c",
}
REVERSE_KEYS = {short: canonical for canonical, short in KEYS.items()}
if DEFAULTS.keys() != KEYS.keys() or len(REVERSE_KEYS) != len(KEYS):
    raise RuntimeError("Compact command schema has missing or duplicate keys")


def _require_schema(command: dict) -> None:
    if not isinstance(command, dict) or command.keys() != DEFAULTS.keys():
        raise ValueError("Command must contain exactly the 30 canonical fields")
    if not isinstance(command["intent"], str) or not command["intent"]:
        raise ValueError("Command must have a nonempty intent")


def encode(command: dict) -> str:
    """Return stable compact JSON, omitting only canonical default values."""
    _require_schema(command)
    compact = {
        KEYS[name]: command[name]
        for name in DEFAULTS
        if name == "intent" or command[name] != DEFAULTS[name]
    }
    return json.dumps(compact, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def decode(text: str) -> dict:
    """Expand compact JSON to all fields; reject malformed or unknown keys.

    This validates the transport shape, not appliance capabilities or safety.
    """
    try:
        compact = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
        )
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("Malformed compact command JSON") from exc
    if not isinstance(compact, dict):
        raise ValueError("Compact command must be a JSON object")
    unknown = compact.keys() - REVERSE_KEYS.keys()
    if unknown:
        raise ValueError(f"Unknown compact command keys: {sorted(unknown)}")
    command = copy.deepcopy(DEFAULTS)
    for short, value in compact.items():
        command[REVERSE_KEYS[short]] = value
    _require_schema(command)
    return command


def audit_dataset() -> None:
    data_dir = Path(__file__).resolve().parents[1] / "data" / "data_v5_leakage_controlled"
    splits = (
        "washing_machine_synthetic_v5_train_24000.jsonl",
        "washing_machine_synthetic_v5_validation_3000.jsonl",
        "washing_machine_synthetic_v5_test_3000.jsonl",
    )
    for filename in splits:
        original_lengths = []
        compact_lengths = []
        with (data_dir / filename).open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                record = json.loads(line)
                command = record["output"]
                compact = encode(command)
                if decode(compact) != command:
                    raise ValueError(f"Round-trip mismatch: {filename}:{line_number}")
                original_lengths.append(len(json.dumps(command, separators=(",", ":"))))
                compact_lengths.append(len(compact))
        print(
            f"{filename}: {len(compact_lengths)} round-trips; "
            f"median JSON chars {statistics.median(original_lengths):.0f} -> "
            f"{statistics.median(compact_lengths):.0f}; "
            f"max compact chars {max(compact_lengths)}"
        )


def audit_rejection() -> None:
    invalid = (
        "{}",  # missing intent
        '{"i":"START_CYCLE","i":"PAUSE"}',  # duplicate key
        '{"i":"START_CYCLE","unknown":1}',  # unknown field
        '{"i":"START_CYCLE",}',  # malformed JSON
    )
    for text in invalid:
        try:
            decode(text)
        except ValueError:
            continue
        raise AssertionError(f"Invalid compact command was accepted: {text}")
    print(f"{len(invalid)} malformed or incomplete command cases rejected")


if __name__ == "__main__":
    audit_dataset()
    audit_rejection()
