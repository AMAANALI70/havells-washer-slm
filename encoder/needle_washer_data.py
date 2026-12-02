"""Schema-10 Needle transport and TRAIN-only semantic alternatives.

No appliance functions are registered or executed. Alternatives are training
targets, never inference features or deterministic command reinterpretation.
"""
import copy
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'data'))
import command_contract_v10 as contract
from cycle_command_codec import target,parse_prediction

FORMAT='needle-washer-schema10-v2'
NAME='washer_command'
SYSTEM=(
    'Interpret the washer request. Return one washer_command call containing all requested and implied fields, '
    'omitting unspecified fields. Return no calls for unsupported or unrepresentable requests. '
    'Physical electrical power is manual: ordinary washer on means START_CYCLE; off/pause means STOP retaining progress. '
    'Explicit new/from beginning=START_NEW_CYCLE, same unfinished cycle=RESUME, abandoning=CANCEL. '
    'Selection only=SELECT_PROGRAM. Soak before washing=START_CYCLE with soak=true and soak_duration. '
    'Timed future pause/resume is unsupported. Preserve negation and final corrections. '
    'Keep wash,soak,spin,dry and delay minutes separate. Never invent a value. '
    'Sources: expressed=USER, implied=INFERRED. Gently=GENTLE/USER; carefully=GENTLE/INFERRED. '
    'Hurry implies QUICK and time_priority HIGH. Heavy dirt implies heavy soil and inferred HEAVY programme unless overridden. '
    'Preserve independent load and soil goals even when a programme is explicit. '
    'Option off disables the option and never stops the wash. Constraints negate values without choosing opposites.'
)


def read(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(row):
    return hashlib.sha256((row['input']+'\0'+target(row['output'])).encode()).hexdigest()


def schema():
    properties={}
    for field,default in contract.DEFAULTS.items():
        if field=='program_concept':
            # Keep all catalogue labels in the contract/data. Repeating their
            # long enum in every input exhausted the small model's context.
            properties[field]={'type':'string'}
        elif field in contract.ALLOWED:
            values=[v for v in contract.ALLOWED[field] if v is not None]
            properties[field]={'enum':values}
        elif field.endswith('_source'):
            properties[field]={'type':'string','enum':['USER','INFERRED']}
        elif field.endswith('_duration'):
            properties[field]={'type':'integer','minimum':1,'maximum':1440}
        elif field in ('options','disabled_options'):
            properties[field]={'type':'array','items':{'type':'string'},'uniqueItems':True}
        elif field=='constraints':
            properties[field]={'type':'object','properties':{k:{'enum':['HIGH']} for k in
                ('cleaning_priority','fabric_care_priority','time_priority')},'additionalProperties':False}
        elif field=='rinse_count':properties[field]={'type':'integer','minimum':1,'maximum':5}
        elif isinstance(default,bool) or field in ('soak','dry'):properties[field]={'type':'boolean'}
        else:raise ValueError('Unrepresented field: '+field)
    assert set(properties)==set(contract.DEFAULTS)
    return [dict(name=NAME,description='Propose one complete washer semantic command; never execute hardware.',
        parameters=dict(type='object',properties=properties,required=['intent'],additionalProperties=False))]


def calls(command):
    contract.validate_output(command)
    if command=={'reject':True}:return []
    return [dict(name=NAME,arguments={k:v for k,v in command.items() if v!=contract.DEFAULTS[k]})]


def parse_calls(value):
    if value==[]:return {'reject':True}
    if not isinstance(value,list) or len(value)!=1 or not isinstance(value[0],dict):
        raise ValueError('Exactly one semantic proposal or explicit empty-call rejection required')
    call=value[0]
    if set(call)!={'name','arguments'} or call['name']!=NAME or not isinstance(call['arguments'],dict):
        raise ValueError('Unknown tool/arguments')
    arguments=call['arguments']
    if 'intent' not in arguments or set(arguments)-set(contract.DEFAULTS):raise ValueError('Unknown or missing field')
    command=copy.deepcopy(contract.DEFAULTS);command.update(arguments);contract.validate_command(command)
    return command


def example(text,command):
    return dict(query=text,system=SYSTEM,tools=schema(),answers=calls(command))


def alternatives(command):
    """Four distinct valid command events, including gold at index zero."""
    result=[copy.deepcopy(command)]
    def add(c):
        try:contract.validate_output(c)
        except (ValueError,TypeError,KeyError):return
        if c not in result:result.append(c)
    if command!={'reject':True}:
        intent=command['intent']
        if intent in ('ENABLE_OPTION','DISABLE_OPTION'):
            c=copy.deepcopy(command);c['intent']='DISABLE_OPTION' if intent=='ENABLE_OPTION' else 'ENABLE_OPTION'
            c['options'],c['disabled_options']=c['disabled_options'],c['options'];add(c)
        if intent in ('START_CYCLE','SELECT_PROGRAM'):
            c=copy.deepcopy(command);c['intent']='SELECT_PROGRAM' if intent=='START_CYCLE' else 'START_CYCLE';add(c)
        for field in ('wash_duration','soak_duration','spin_speed','temperature','program_concept','load_type'):
            if command[field] is None:continue
            c=copy.deepcopy(command)
            if type(c[field]) is int:
                if field.endswith('_duration'):c[field]=c[field]+1 if c[field]<1440 else c[field]-1
                else:
                    c[field]=next(v for v in contract.ALLOWED[field] if type(v) is int and v!=c[field])
            else:
                c[field]=None
                if field in contract.SOURCES:c[contract.SOURCES[field]]='UNSPECIFIED'
            add(c)
        if command['wash_duration'] is not None and command['soak_duration'] is not None:
            c=copy.deepcopy(command);c['wash_duration'],c['soak_duration']=c['soak_duration'],c['wash_duration'];add(c)
    add({'reject':True})
    for intent in ('START_CYCLE','STOP','RESUME','CANCEL'):add(contract.make_command(intent))
    assert len(result)>=4
    return result[:4]


def train_rows():
    paths=['data/student_duration_copy_20261027_r3/replay.jsonl',
        'data/student_duration_copy_20261027_r3/supplement.jsonl',
        'data/student_repair_contrasts_20261027_r2/train.jsonl']
    rows=[];seen=set()
    for name in paths:
        for row in read(ROOT/name):
            key=identity(row)
            if key in seen:continue
            seen.add(key);rows.append(dict(id=row['id'],input=row['input'],output=row['output']))
    return rows


def teacher_panel(rows,limit=2048,seed=20261027):
    # Round-robin intent strata so small control/rejection classes are present.
    pools={}
    for row in rows:pools.setdefault(row['output'].get('intent','REJECT'),[]).append(row)
    rng=random.Random(seed)
    for pool in pools.values():rng.shuffle(pool)
    out=[]
    while len(out)<limit and any(pools.values()):
        for key in sorted(pools):
            if pools[key]:out.append(pools[key].pop())
            if len(out)==limit:break
    return out


def validation_rows():
    groups={
        'retention':read(ROOT/'data/evaluation/student_kd_selection_20261026.jsonl'),
        'repair':read(ROOT/'data/student_kd_repair_20261026_r2/validation.jsonl')[::10],
        'contrasts':read(ROOT/'data/student_repair_contrasts_20261027_r2/validation.jsonl'),
        'spans':read(ROOT/'data/student_duration_copy_20261027_r3/validation_spans.jsonl')[::3]}
    return groups
