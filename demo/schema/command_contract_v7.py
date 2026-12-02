"""V7 semantic goals. POWER_ON never implies starting a cycle or hardware I/O."""
import copy
import hashlib
import json

import command_contract as v6

SCHEMA_VERSION = 7
SCHEMA_NAME = 'washing_machine_semantic_command'
INTENTS = [*v6.INTENTS, 'POWER_ON']
DEFAULTS = copy.deepcopy(v6.DEFAULTS)
ALLOWED = copy.deepcopy(v6.ALLOWED)
ALLOWED['intent'] = INTENTS.copy()
SOURCES = v6.SOURCES.copy()
OPTIONS = v6.OPTIONS.copy()


def make_command(intent, **fields):
    command = copy.deepcopy(DEFAULTS)
    command.update(intent=intent, **fields)
    for field, source in SOURCES.items():
        if field in fields and fields[field] is not None and source not in fields:
            command[source] = 'USER'
    validate_command(command)
    return command


def validate_command(command):
    # Keep the v6 module unchanged: old runs still have their original validator.
    if not isinstance(command, dict) or set(command) != set(DEFAULTS):
        raise ValueError('Expected exactly 30 canonical v7 fields')
    for field, allowed in ALLOWED.items():
        if not any(type(command[field]) is type(value) and command[field] == value for value in allowed):
            raise ValueError(f'Invalid {field}: {command[field]!r}')
    for field, source in SOURCES.items():
        if command[source] not in ('USER', 'INFERRED', 'UNSPECIFIED'):
            raise ValueError(f'Invalid {source}')
        if (command[field] is None) != (command[source] == 'UNSPECIFIED'):
            raise ValueError(f'Inconsistent {field}/{source}')
    for field in ('wash_duration', 'soak_duration', 'dry_duration'):
        value = command[field]
        if value is not None and (type(value) is not int or not 0 < value <= 1440):
            raise ValueError(f'Invalid {field}')
    for state in ('soak', 'dry'):
        if command[state + '_duration'] is not None and command[state] is not True:
            raise ValueError(f'{state} duration without enabled {state}')
    for field in ('options', 'disabled_options'):
        value = command[field]
        if (not isinstance(value, list) or any(type(item) is not str for item in value)
                or len(value) != len(set(value)) or any(item not in OPTIONS for item in value)):
            raise ValueError(f'Invalid {field}')
    if set(command['options']) & set(command['disabled_options']):
        raise ValueError('Same option enabled and disabled')
    if not isinstance(command['constraints'], dict) or any(
        key not in ('cleaning_priority', 'fabric_care_priority', 'time_priority') or value != 'HIGH'
        for key, value in command['constraints'].items()
    ):
        raise ValueError('Invalid constraints')
    for field in ('temperature', 'spin_speed'):
        if command[field] is not None and command[field + '_constraint'] is not None:
            raise ValueError(f'{field} has a value and a negative constraint')
    if command['intent'] == 'POWER_ON' and any(
        command[field] != value for field, value in DEFAULTS.items() if field != 'intent'
    ):
        raise ValueError('POWER_ON is power-only: all non-intent fields must remain defaults')


def contract_metadata():
    return {'name': SCHEMA_NAME, 'version': SCHEMA_VERSION,
            'defaults': DEFAULTS, 'allowed': ALLOWED,
            'power_only_has_no_settings': True, 'ordered_action_plan_output': False}


def contract_sha256():
    payload = json.dumps(contract_metadata(), sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()
