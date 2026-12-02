"""Strict version-10 compact transport; old model contracts remain frozen."""
import copy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'data'))
import command_contract_v10 as contract
from catalogue_command_codec import KEYS, REVERSE
from compact_command_codec import _unique_object


def require_version(value):
    if type(value) is not int or value != 10:
        raise ValueError('Explicit schema version 10 required')


def target(command, *, schema_version=10):
    require_version(schema_version)
    contract.validate_output(command)
    if command == {'reject': True}:
        return '{"reject":true}'
    return json.dumps({KEYS[k]: v for k, v in command.items()
        if k == 'intent' or v != contract.DEFAULTS[k]}, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False)


def parse_prediction(raw, *, schema_version=10):
    require_version(schema_version)
    compact = json.loads(raw, object_pairs_hook=_unique_object,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    if isinstance(compact, dict) and set(compact) == {'reject'} and compact['reject'] is True:
        return compact
    if not isinstance(compact, dict) or set(compact) - set(REVERSE):
        raise ValueError('Unknown compact fields')
    result = copy.deepcopy(contract.DEFAULTS)
    result.update({REVERSE[k]: v for k, v in compact.items()})
    contract.validate_command(result)
    return result


def parse_handoff(raw, *, checkpoint_schema_version, expected_schema_version):
    require_version(checkpoint_schema_version)
    require_version(expected_schema_version)
    return dict(schema_version=10, command=parse_prediction(raw))
