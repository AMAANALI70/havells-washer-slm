"""Versioned semantic contract and audit helpers; never authorize hardware."""
import copy
import hashlib
import json
import re
import unicodedata

INTENTS = ['START_CYCLE', 'SELECT_PROGRAM', 'SET_TEMPERATURE', 'SET_SPIN_SPEED',
           'SET_WATER_LEVEL', 'SET_WASH_DURATION', 'SET_SOAK', 'SET_RINSE', 'SET_DRY',
           'ENABLE_OPTION', 'DISABLE_OPTION', 'PAUSE', 'RESUME', 'STOP', 'CANCEL',
           'QUERY_STATUS', 'QUERY_REMAINING_TIME', 'QUERY_PROGRAM']
PROGRAMS = ['NORMAL','QUICK','COTTON','SYNTHETIC','DELICATE','GENTLE','WOOL','JEANS',
            'MIXED','HEAVY','RINSE','SPIN','DRAIN','DRY','DRUM_CLEAN']
LOADS = ['COTTON','SYNTHETIC','DELICATE','WOOL','JEANS','MIXED','BABY_CLOTHES']
OPTIONS = ['STEAM','EXTRA_RINSE','PREWASH','STAIN_REMOVAL','SOAK','DRUM_CLEAN','CHILD_LOCK']
DEFAULTS = {'intent':None,'program_concept':None,'program_source':'UNSPECIFIED',
    'load_type':None,'load_type_source':'UNSPECIFIED','soil_level':None,'soil_level_source':'UNSPECIFIED',
    'stain_type':None,'stain_type_source':'UNSPECIFIED','temperature':None,'temperature_source':'UNSPECIFIED',
    'temperature_constraint':None,'spin_speed':None,'spin_speed_source':'UNSPECIFIED','spin_speed_constraint':None,
    'water_level':None,'water_level_source':'UNSPECIFIED','water_level_constraint':None,
    'wash_duration':None,'wash_duration_source':'UNSPECIFIED','soak':None,'soak_source':'UNSPECIFIED',
    'soak_duration':None,'rinse_count':None,'dry':None,'dry_source':'UNSPECIFIED','dry_duration':None,
    'options':[],'disabled_options':[],'constraints':{}}
ALLOWED = {'intent':INTENTS,'program_concept':[None]+PROGRAMS,'load_type':[None]+LOADS,
    'soil_level':[None,'LIGHT','NORMAL','HEAVY'],'stain_type':[None,'OIL','FOOD','DIRT','SWEAT'],
    'temperature':[None,'COLD','WARM',20,30,40,60],'temperature_constraint':[None,'NOT_HOT','NOT_COLD'],
    'spin_speed':[None,'LOW','MEDIUM','HIGH',400,600,800,1000,1200],
    'spin_speed_constraint':[None,'NOT_HIGH','NOT_LOW'],'water_level':[None,'LOW','MEDIUM','HIGH','AUTO'],
    'water_level_constraint':[None],'soak':[None,True,False],'dry':[None,True,False],
    'rinse_count':[None,1,2,3]}
SOURCES = {'program_concept':'program_source','load_type':'load_type_source','soil_level':'soil_level_source',
           'stain_type':'stain_type_source','temperature':'temperature_source','spin_speed':'spin_speed_source',
           'water_level':'water_level_source','wash_duration':'wash_duration_source','soak':'soak_source','dry':'dry_source'}
NUMBER_WORDS = {1:'one',2:'two',3:'three',5:'five',10:'ten',15:'fifteen',20:'twenty',25:'twenty five',
                30:'thirty',40:'forty',45:'forty five',60:'sixty',90:'ninety',400:'four hundred',
                600:'six hundred',800:'eight hundred',1000:'one thousand',1200:'twelve hundred'}

def stable(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)

def fingerprint(value):
    return hashlib.sha256(stable(value).encode()).hexdigest()

def normalize(text):
    text=unicodedata.normalize('NFKC',text).casefold().replace('’',"'")
    text=re.sub(r"\b(?:don't|dont)\b",'do not',text)
    text=re.sub(r'[^\w\s]',' ',text)
    return ' '.join(text.split())

def delexicalize(text):
    text=normalize(text)
    for word in sorted(NUMBER_WORDS.values(),key=len,reverse=True):
        text=re.sub(r'\b'+word+r'\b','NUM',text)
    return re.sub(r'\b\d+\b','NUM',text).casefold()

def core_delexicalize(text):
    text=delexicalize(text)
    # A change in courtesy/filler alone must never make an evaluation example new.
    text=re.sub(r'\b(?:thank you|if possible|for this load|for this cycle|for today|this time|for me|on the machine|please|thanks|hey|okay|well|um|listen|right)\b',' ',text)
    return ' '.join(text.split())

def make_command(intent, **fields):
    result=copy.deepcopy(DEFAULTS)
    result.update(intent=intent,**fields)
    for field,source in SOURCES.items():
        if field in fields and fields[field] is not None and source not in fields:
            result[source]='USER'
    validate_command(result)
    return result

def validate_command(command):
    if not isinstance(command,dict) or set(command)!=set(DEFAULTS):
        raise ValueError('Expected exactly 30 canonical fields')
    for field,allowed in ALLOWED.items():
        if not any(type(command[field]) is type(v) and command[field]==v for v in allowed):
            raise ValueError(f'Invalid {field}: {command[field]!r}')
    for field,source in SOURCES.items():
        if command[source] not in ('USER','INFERRED','UNSPECIFIED'):
            raise ValueError(f'Invalid {source}')
        if (command[field] is None) != (command[source]=='UNSPECIFIED'):
            raise ValueError(f'Inconsistent {field}/{source}')
    for field in ('wash_duration','soak_duration','dry_duration'):
        v=command[field]
        if v is not None and (type(v) is not int or v<=0 or v>1440):
            raise ValueError(f'Invalid {field}')
    for state in ('soak','dry'):
        if command[state+'_duration'] is not None and command[state] is not True:
            raise ValueError(f'{state} duration without enabled {state}')
    for field in ('options','disabled_options'):
        v=command[field]
        if not isinstance(v,list) or len(v)!=len(set(v)) or any(x not in OPTIONS for x in v):
            raise ValueError(f'Invalid {field}')
    if set(command['options']) & set(command['disabled_options']):
        raise ValueError('Same option enabled and disabled')
    constraints=command['constraints']
    if not isinstance(constraints,dict) or any(k not in ('cleaning_priority','fabric_care_priority','time_priority')
            or v!='HIGH' for k,v in constraints.items()):
        raise ValueError('Invalid constraints')
    for field in ('temperature','spin_speed'):
        if command[field] is not None and command[field+'_constraint'] is not None:
            raise ValueError(f'{field} contains both a value and a negative constraint')

def semantic_features(command):
    return {k:v for k,v in command.items() if k!='intent' and not k.endswith('_source') and v!=DEFAULTS[k]}

def complex_group(command):
    features=semantic_features(command)
    # Enabling soak/dry and specifying its duration is one finite setting,
    # not two independent operations. Keep such atomic labels in every split.
    independent={k:v for k,v in features.items() if k not in ('soak_duration','dry_duration')}
    if len(independent)>=2 or any(len(command[k])>1 for k in ('options','disabled_options')):
        return fingerprint({'intent':command['intent'],**features})
    return None
