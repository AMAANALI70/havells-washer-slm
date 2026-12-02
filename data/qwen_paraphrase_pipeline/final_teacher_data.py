"""Pinned prompt, completion-only tokenization and final-run dataset checks."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'data'))
import command_contract_v10 as contract
from catalogue_command_codec import KEYS
from cycle_command_codec import target, parse_prediction

MODEL = 'Qwen/Qwen3-4B-Instruct-2507'
REVISION = 'cdbee75f17c01a7cc42f958dc650907174af0554'
DATA = ROOT/'data/final_teacher_20261024'
SYSTEM = (
    'Parse the washer request into schema-10 compact JSON only. Omit unspecified/default fields. '
    'Reject the whole unsupported, electrical-power or unrepresentable request with {"reject":true}. '
    'Physical power is manual. Ordinary washer on/start/continue=START_CYCLE; off/stop/pause=STOP retaining progress. '
    'Explicit new/from-beginning=START_NEW_CYCLE; a specific unfinished cycle=RESUME; abandoning it=CANCEL. '
    'Option off is not cycle stop. Programme selection alone=SELECT_PROGRAM. '
    'Soak then wash=START_CYCLE with soak and duration; soak setting alone=SET_SOAK. Timed automatic resume is unsupported. '
    'Preserve explicit programme, load, soil, all settings, negation and the final correction. '
    'Keep soak/wash/spin/delay durations separate. Never invent values. '
    'Sources: expressed=USER, implied=INFERRED. Gently explicitly means GENTLE/USER; carefully implies GENTLE/INFERRED. '
    'Hurry implies QUICK and time_priority HIGH; heavy dirt implies HEAVY soil and, without another programme, inferred HEAVY. '
    'Explicit quickly/gently or programme overrides inference, while retaining load and soil. '
    'Conflicting implicit goals retain independent constraints without invented programme precedence. '
    'Temperature values: COLD,WARM,HOT,20,30,40,60,90. Spin values: LOW,MEDIUM,HIGH,0,400,600,800,1000,1200,1400,1500. '
    'Durations are integer minutes 1..1440. Constraints negate a value rather than choosing its opposite. '
    'Compact keys: '+ ';'.join(f'{short}={name}' for name,short in KEYS.items()) + '. '
    'constraints may contain cleaning_priority,fabric_care_priority,time_priority, each HIGH. '
    'Temperature constraints: NOT_COLD,NOT_HOT; spin constraints: NOT_LOW,NOT_HIGH. '
    'Use the learned catalogue codes. No command authorizes hardware execution.'
)

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''): digest.update(chunk)
    return digest.hexdigest()

def read(path):
    return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]

def messages(text):
    return [dict(role='system',content=SYSTEM),dict(role='user',content=text)]

def prompt_ids(tokenizer,text):
    return tokenizer.apply_chat_template(messages(text),add_generation_prompt=True,return_dict=True)['input_ids']

def encode(tokenizer,row,max_length):
    contract.validate_output(row['output'])
    prefix=prompt_ids(tokenizer,row['input'])
    rendered_prefix=tokenizer.apply_chat_template(messages(row['input']),add_generation_prompt=True,tokenize=False)
    rendered_full=tokenizer.apply_chat_template(messages(row['input'])+[
        dict(role='assistant',content=target(row['output']))],add_generation_prompt=False,tokenize=False)
    if not rendered_full.startswith(rendered_prefix):
        raise ValueError('Chat template text prefix changed')
    # Tokenize the completion separately: joint BPE can merge the prompt's
    # final newline with the opening JSON brace, changing generation context.
    response=tokenizer.encode(target(row['output'])+tokenizer.eos_token,add_special_tokens=False)
    full=prefix+response
    if len(full)>max_length: raise ValueError(f'No truncation: {row["id"]} needs {len(full)}>{max_length}')
    return dict(input_ids=full,attention_mask=[1]*len(full),labels=[-100]*len(prefix)+full[len(prefix):])

def check_data():
    manifest=json.loads((DATA/'manifest.json').read_text())
    if manifest['contract_sha256']!=contract.contract_sha256(): raise ValueError('Wrong contract')
    for name,digest in manifest['files'].items():
        if sha(DATA/name)!=digest: raise ValueError('Changed final dataset: '+name)
    return manifest

if __name__=='__main__':
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'models/final_teacher_tokenizer',local_files_only=True)
    manifest=check_data(); report={}
    for name in manifest['counts']:
        rows=read(DATA/name)
        examples=[encode(tokenizer,row,2048) for row in rows]
        lengths=[len(x['input_ids']) for x in examples]
        response=[sum(v!=-100 for v in x['labels']) for x in examples]
        report[name]=dict(rows=len(rows),max_tokens=max(lengths),max_completion=max(response))
        print(json.dumps(dict(event='token_preflight',file=name,**report[name])),flush=True)
        if any(parse_prediction(target(row['output']))!=row['output'] for row in rows):
            raise ValueError('Transport round trip failed')
    result=dict(model=MODEL,revision=REVISION,prompt_sha256=hashlib.sha256(SYSTEM.encode()).hexdigest(),
                silent_truncation=False,files=report)
    destination=ROOT/'model/exports/final_teacher_preflight_20261024.json'
    destination.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))
