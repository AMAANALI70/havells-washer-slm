"""Version 10: run/hold aliases, explicit cycle scope, manual electrical power.

The 40-field representation is unchanged. Validation is not hardware approval.
"""
import copy
import hashlib
import json

import command_contract_v8 as v8

SCHEMA_VERSION = 10
SCHEMA_NAME = v8.SCHEMA_NAME
INTENTS = [i for i in v8.INTENTS if i not in ('POWER_ON', 'POWER_OFF', 'PAUSE')]
INTENTS.append('START_NEW_CYCLE')
DEFAULTS = copy.deepcopy(v8.DEFAULTS)
ALLOWED = copy.deepcopy(v8.ALLOWED)
ALLOWED['intent'] = INTENTS.copy()
SOURCES = v8.SOURCES.copy()
PROGRAMS = v8.PROGRAMS.copy()
OPTIONS = v8.OPTIONS.copy()
CONTROL_MEANINGS = {
    'START_CYCLE': 'Run: start if ready, continue if paused, no duplicate action if running.',
    'START_NEW_CYCLE': 'Explicit new cycle: requires ready/idle state; never silently resume an old wash.',
    'RESUME': 'Explicit same unfinished cycle: requires an existing resumable cycle; never start a new one.',
    'STOP': 'Hold/pause: preserve progress; do not cut electrical power or cancel the cycle.',
    'CANCEL': 'Explicitly end/cancel the cycle; requires a documented supported controller operation.',
}


def validate_command(command):
    if not isinstance(command, dict) or command.get('intent') not in INTENTS:
        raise ValueError('Unsupported schema-10 intent')
    proxy = copy.deepcopy(command)
    if proxy['intent'] == 'START_NEW_CYCLE':
        proxy['intent'] = 'START_CYCLE'
    v8.validate_command(proxy)
    if command['intent'] in ('STOP', 'RESUME', 'CANCEL') and any(
            command[k] != default for k, default in DEFAULTS.items() if k != 'intent'):
        raise ValueError('A pure cycle control cannot carry extra wash settings')


def validate_output(command):
    if isinstance(command, dict) and set(command) == {'reject'} and command['reject'] is True:
        return
    validate_command(command)


def make_command(intent, **fields):
    result = copy.deepcopy(DEFAULTS)
    result.update(intent=intent, **fields)
    for field, source in SOURCES.items():
        if field in fields and fields[field] is not None and source not in fields:
            result[source] = 'USER'
    validate_command(result)
    return result


def contract_metadata():
    return dict(name=SCHEMA_NAME, version=10, defaults=DEFAULTS, allowed=ALLOWED,
        sources=SOURCES, options=OPTIONS, duration_unit='minutes',
        physical_power='manual_only', control_meanings=CONTROL_MEANINGS,
        ordinary_washer_on='START_CYCLE', ordinary_washer_off='STOP',
        explicit_new_and_same_cycle_requirements_preserved=True,
        no_state_is_guessed=True, hardware_authorization=False,
        inferred_programmes='Unique time/care/soil goal only; explicit programmes override inference.',
        conflicting_implicit_goals='Retain independent constraints without inventing a programme priority.',
        catalogue_capability_approval='Separate deterministic layer; shared vocabulary is not universal support.')


def contract_sha256():
    return hashlib.sha256(json.dumps(contract_metadata(), sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def complex_group(command):
    return v8.complex_group(command)
