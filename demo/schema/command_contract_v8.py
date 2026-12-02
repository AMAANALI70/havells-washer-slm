"""Catalogue-wide request semantics. Validation never approves a machine action."""
import copy
import hashlib
import json

import command_contract_v7 as v7
from lloyd_catalogue_inventory import PROGRAMMES, FUNCTIONS

SCHEMA_VERSION = 8
SCHEMA_NAME = 'washing_machine_semantic_command'
INTENTS = [*v7.INTENTS, 'POWER_OFF', 'REQUEST_RELOAD', 'SAVE_FAVOURITE', 'SET_DELAY', 'SET_SPIN_DURATION',
           'SET_HEATER_MODE', 'SET_CUSTOM_WASH_MODE']
PROGRAMS = list(dict.fromkeys([*PROGRAMMES, *v7.ALLOWED['program_concept'][1:]]))
OPTIONS = list(dict.fromkeys([*v7.OPTIONS, *FUNCTIONS, 'ACTIVE_SOAK']))
DEFAULTS = copy.deepcopy(v7.DEFAULTS)
DEFAULTS.update(spin_duration=None, spin_duration_source='UNSPECIFIED',
                delay_duration=None, delay_duration_source='UNSPECIFIED',
                dry_mode=None, dry_mode_source='UNSPECIFIED',
                heater_mode=None, heater_mode_source='UNSPECIFIED',
                custom_wash_mode=None, custom_wash_mode_source='UNSPECIFIED')
SOURCES = {**v7.SOURCES, 'spin_duration': 'spin_duration_source',
           'delay_duration': 'delay_duration_source', 'dry_mode': 'dry_mode_source',
           'heater_mode':'heater_mode_source','custom_wash_mode':'custom_wash_mode_source'}
ALLOWED = copy.deepcopy(v7.ALLOWED)
ALLOWED.update(intent=INTENTS, program_concept=[None,*PROGRAMS],
               temperature=[None,'COLD','WARM','HOT',20,30,40,60,90],
               spin_speed=[None,'LOW','MEDIUM','HIGH',0,400,600,800,1000,1200,1400,1500],
               dry_mode=[None,'AIR_DRY_SPIN','SWIFT_DRY','VENTED_DRY'],
               heater_mode=[None,'STEAM','GERM_FREE','HOT','WARM'],
               custom_wash_mode=[None,'MAX_DRY','EXTRA','MEDIUM','GENTLE'])


def validate_command(command):
    if not isinstance(command,dict) or set(command) != set(DEFAULTS):
        raise ValueError('Expected exactly 40 canonical v8 fields')
    for field,allowed in ALLOWED.items():
        if not any(type(command[field]) is type(value) and command[field] == value for value in allowed):
            raise ValueError(f'Invalid {field}: {command[field]!r}')
    for field,source in SOURCES.items():
        if command[source] not in ('USER','INFERRED','UNSPECIFIED'):
            raise ValueError(f'Invalid {source}')
        if (command[field] is None) != (command[source] == 'UNSPECIFIED'):
            raise ValueError(f'Inconsistent {field}/{source}')
    for field in ('wash_duration','soak_duration','dry_duration','spin_duration','delay_duration'):
        value=command[field]
        if value is not None and (type(value) is not int or not 0 < value <= 1440):
            raise ValueError(f'Invalid {field}; minutes must be 1..1440 under this representation')
    for state in ('soak','dry'):
        if command[state+'_duration'] is not None and command[state] is not True:
            raise ValueError(f'{state} duration without enabled {state}')
    if command['dry_mode'] is not None and command['dry'] is not True:
        raise ValueError('Dry mode requires an explicit drying request')
    for field in ('options','disabled_options'):
        value=command[field]
        if (not isinstance(value,list) or any(type(item) is not str for item in value)
                or len(value)!=len(set(value)) or any(item not in OPTIONS for item in value)):
            raise ValueError(f'Invalid {field}')
    if set(command['options']) & set(command['disabled_options']):
        raise ValueError('Same function enabled and disabled')
    if not isinstance(command['constraints'],dict) or any(
        key not in ('cleaning_priority','fabric_care_priority','time_priority') or value!='HIGH'
        for key,value in command['constraints'].items()):
        raise ValueError('Invalid constraints')
    for field in ('temperature','spin_speed'):
        if command[field] is not None and command[field+'_constraint'] is not None:
            raise ValueError(f'{field} has a value and a negative constraint')
    if command['intent'] in ('POWER_ON','POWER_OFF','REQUEST_RELOAD') and any(
        command[field] != value for field,value in DEFAULTS.items() if field!='intent'):
        raise ValueError('Power/reload goals cannot carry extra wash operations')
    if command['intent']=='SET_DELAY' and command['delay_duration'] is None:
        raise ValueError('SET_DELAY requires a duration')
    if command['intent']=='SET_SPIN_DURATION' and command['spin_duration'] is None:
        raise ValueError('SET_SPIN_DURATION requires a duration')
    for intent,field in [('SET_HEATER_MODE','heater_mode'),('SET_CUSTOM_WASH_MODE','custom_wash_mode')]:
        if command['intent']==intent and command[field] is None: raise ValueError(intent+' requires its mode')


def make_command(intent, **fields):
    command=copy.deepcopy(DEFAULTS)
    command.update(intent=intent, **fields)
    for field,source in SOURCES.items():
        if field in fields and fields[field] is not None and source not in fields:
            command[source]='USER'
    validate_command(command)
    return command


def validate_output(command):
    if isinstance(command,dict) and set(command)=={'reject'} and command['reject'] is True:
        return
    validate_command(command)


def contract_metadata():
    return dict(name=SCHEMA_NAME,version=SCHEMA_VERSION,defaults=DEFAULTS,allowed=ALLOWED,
                sources=SOURCES,options=OPTIONS,duration_unit='minutes',
                option_meaning='requested named function; controllability is not established',
                dry_meaning='method unspecified unless dry_mode/program explicitly names it; no inferred heat',
                numeric_meaning='requested values, not universal machine capability',
                ordered_action_plan_output=False,hardware_authorization=False)


def contract_sha256():
    return hashlib.sha256(json.dumps(contract_metadata(),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def complex_group(command):
    if command=={'reject':True}: return None
    features={k:v for k,v in command.items() if k!='intent' and not k.endswith('_source') and v!=DEFAULTS[k]}
    # Enabled drying plus its named method is one atomic request, like enabled
    # soaking plus its duration. The same primitive must be present in all splits.
    independent={k:v for k,v in features.items() if k not in ('soak_duration','dry_duration','dry_mode')}
    if command['soak'] is True and command['options']==['ACTIVE_SOAK']:
        independent.pop('options',None)
    if len(independent)>=2 or any(len(command[k])>1 for k in ('options','disabled_options')):
        return hashlib.sha256(json.dumps({'intent':command['intent'],**features},sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
    return None
