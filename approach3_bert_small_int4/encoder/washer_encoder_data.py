"""Schema-10 encoder targets; request features never receive gold or metadata.

Duration candidates normalize quantities only. Their semantic roles are learned.
Unrepresentable gold durations are reported, not replaced or silently dropped.
"""
import copy
import hashlib
import json
from pathlib import Path

from needle_washer_data import ROOT,contract,train_rows,validation_rows,identity
from duration_span_candidates import duration_candidates

FORMAT='washer-encoder-feasibility-v2-joint-sources'
DURATIONS=('wash_duration','soak_duration','dry_duration','spin_duration','delay_duration')
PRIORITIES=('cleaning_priority','fabric_care_priority','time_priority')
BACKBONE=ROOT/'models/bert-tiny'
REVISION='6f75de8b60a9f8a2fdf7b69cbd86d9e64bcb3837'
EXPECTED_BACKBONE={
    'config.json':'cf3179684f7c360dd6185962d480e7d426ceb8fe49f5db7b64bdc15dba0b8798',
    'vocab.txt':'07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3',
    'pytorch_model.bin':'dab2c2bddcfb48ea430ef63fd76d46d67d704487844d967256a50dd7d7fd0a66'}


def key(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def domains():
    result={}
    paired_sources={source for field,source in contract.SOURCES.items() if field not in DURATIONS}
    duration_sources={source for field,source in contract.SOURCES.items() if field in DURATIONS}
    for field in contract.DEFAULTS:
        if field in DURATIONS or field in ('options','disabled_options','constraints') or field in paired_sources:continue
        if field=='intent':values=[*contract.INTENTS,'REJECT']
        elif field in duration_sources:values=['USER','INFERRED']
        elif field in contract.ALLOWED:values=contract.ALLOWED[field]
        elif field.endswith('_source'):values=['UNSPECIFIED','USER','INFERRED']
        elif field in ('soak','dry'):values=[None,False,True]
        elif field=='rinse_count':values=[None,1,2,3,4,5]
        else:raise ValueError('Missing head: '+field)
        if field in contract.SOURCES:
            values=[dict(value=None,source='UNSPECIFIED')]+[
                dict(value=value,source=source) for value in values if value is not None for source in ('USER','INFERRED')]
        result[field]=copy.deepcopy(values)
    assert represented_fields(result)==set(contract.DEFAULTS)
    return result


def represented_fields(domain_map):
    return set(domain_map)|set(DURATIONS)|set(contract.SOURCES.values())|{'options','disabled_options','constraints'}


def default_class(field):
    if field in contract.SOURCES or field in {contract.SOURCES[k] for k in DURATIONS if k in contract.SOURCES}:return 0
    return domains()[field].index(contract.DEFAULTS[field])


def manifest(max_length=128):
    files={name:digest(BACKBONE/name) for name in EXPECTED_BACKBONE}
    if files!=EXPECTED_BACKBONE:raise ValueError('Pretrained backbone identity mismatch')
    return dict(format=FORMAT,schema_version=10,contract_sha256=contract.contract_sha256(),
        backbone='prajjwal1/bert-tiny',revision=REVISION,max_length=max_length,
        backbone_files=files,
        domains=domains(),durations=list(DURATIONS),options=list(contract.OPTIONS),priorities=list(PRIORITIES),
        numeric_roles='learned candidate selection, no role heuristics',hardware_approval=False)


def tokenizer():
    # Explicit backend avoids Transformers5 silently ignoring vocab_file and
    # constructing a five-token vocabulary. Preserve pretrained token IDs.
    from tokenizers import Tokenizer,models,normalizers,pre_tokenizers,processors,decoders
    from transformers import PreTrainedTokenizerFast
    vocab={word:i for i,word in enumerate((BACKBONE/'vocab.txt').read_text(encoding='utf-8').splitlines())}
    backend=Tokenizer(models.WordPiece(vocab,unk_token='[UNK]'))
    backend.normalizer=normalizers.BertNormalizer(lowercase=True)
    backend.pre_tokenizer=pre_tokenizers.BertPreTokenizer();backend.decoder=decoders.WordPiece(prefix='##')
    backend.post_processor=processors.TemplateProcessing(single='[CLS] $A [SEP]',
        special_tokens=[('[CLS]',vocab['[CLS]']),('[SEP]',vocab['[SEP]'])])
    tok=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='[UNK]',pad_token='[PAD]',
        cls_token='[CLS]',sep_token='[SEP]',mask_token='[MASK]',model_max_length=128)
    verify_tokenizer(tok)
    return tok


def verify_tokenizer(tok):
    vocab={word:i for i,word in enumerate((BACKBONE/'vocab.txt').read_text(encoding='utf-8').splitlines())}
    if tok.get_vocab()!=vocab or tok.vocab_size!=30522 or (tok.pad_token_id,tok.cls_token_id,tok.sep_token_id)!=(0,101,102):
        raise ValueError('Tokenizer does not match the complete pretrained vocabulary/IDs')
    expected=[101,*[vocab[w] for w in 'turn on the washing machine'.split()],102]
    if tok('turn on the washing machine')['input_ids']!=expected:raise ValueError('Known ASCII tokenizer reference mismatch')


def features(text,tok,max_length=128,max_candidates=32):
    if not isinstance(text,str) or not text.strip():raise ValueError('Nonempty request required')
    encoded=tok(text,return_offsets_mapping=True,truncation=False)
    if len(encoded['input_ids'])>max_length:
        raise ValueError(f'Input overflow: {len(encoded["input_ids"])} > {max_length}; no truncation')
    offsets=encoded.pop('offset_mapping')
    candidates=[dict(start=0,end=0,text='',minutes=None,tokens=[])]
    for span in duration_candidates(text):
        positions=[i for i,(a,b) in enumerate(offsets) if b>a and a<span['end'] and b>span['start']]
        if not positions:raise ValueError('Duration is not covered by tokenizer')
        candidates.append(dict(span,tokens=positions))
    if len(candidates)>max_candidates:raise ValueError('Duration candidate overflow; no truncation')
    return dict(input_ids=encoded['input_ids'],candidates=candidates)


def targets(command,feat):
    contract.validate_output(command)
    rejected=command=={'reject':True};gold=contract.DEFAULTS if rejected else command
    categorical={}
    duration_sources={contract.SOURCES[k] for k in DURATIONS if k in contract.SOURCES}
    for name,values in domains().items():
        if name=='intent' and rejected:value='REJECT'
        elif name in contract.SOURCES:value=dict(value=gold[name],source=gold[contract.SOURCES[name]])
        elif name in duration_sources:value=gold[name] if gold[name]!='UNSPECIFIED' else 'USER'
        else:value=gold[name]
        categorical[name]=values.index(value)
    options=[0 if rejected else (1 if option in gold['options'] else 2 if option in gold['disabled_options'] else 0)
             for option in contract.OPTIONS]
    duration=[];uncovered=[]
    for role in DURATIONS:
        matches=[i for i,c in enumerate(feat['candidates']) if c['minutes']==gold[role]]
        if not rejected and not matches:uncovered.append(role)
        duration.append(matches if not rejected else [])
    return dict(categorical=categorical,options=options,
        priorities=[int(name in gold['constraints']) for name in PRIORITIES],
        durations=duration,accepted=not rejected,uncovered=uncovered)


def assemble(categorical,option_states,priorities,duration_indices,feat):
    """Serialize raw learned decisions; invalid combinations stay failures.

    No text-to-intent rules, default programmes, state guesses, or repairs.
    """
    d=domains()
    if set(categorical)!=set(d):raise ValueError('Incomplete head predictions')
    command=copy.deepcopy(contract.DEFAULTS)
    for field,index in categorical.items():
        if not 0<=index<len(d[field]):raise ValueError('Head class out of range')
        value=d[field][index]
        if field in contract.SOURCES:
            command[field]=value['value'];command[contract.SOURCES[field]]=value['source']
        else:command[field]=value
    if command['intent']=='REJECT':return {'reject':True}
    if len(option_states)!=len(contract.OPTIONS) or any(s not in (0,1,2) for s in option_states):
        raise ValueError('Invalid option head')
    if len(priorities)!=len(PRIORITIES) or any(v not in (0,1) for v in priorities):raise ValueError('Invalid priority head')
    if len(duration_indices)!=len(DURATIONS):raise ValueError('Incomplete duration heads')
    command['options']=[o for o,s in zip(contract.OPTIONS,option_states) if s==1]
    command['disabled_options']=[o for o,s in zip(contract.OPTIONS,option_states) if s==2]
    command['constraints']={p:'HIGH' for p,v in zip(PRIORITIES,priorities) if v}
    for field,index in zip(DURATIONS,duration_indices):
        if not 0<=index<len(feat['candidates']):raise ValueError('Span index out of range')
        command[field]=feat['candidates'][index]['minutes']
        if field in contract.SOURCES and command[field] is None:command[contract.SOURCES[field]]='UNSPECIFIED'
    contract.validate_output(command)
    return command


def collate(items,device='cpu'):
    import torch
    fs=[i['features'] for i in items];length=max(len(f['input_ids']) for f in fs)
    count=max(len(f['candidates']) for f in fs)
    ids=torch.zeros(len(fs),length,dtype=torch.long,device=device)
    attention=torch.zeros_like(ids);spans=torch.zeros(len(fs),count,length,device=device)
    valid=torch.zeros(len(fs),count,dtype=torch.bool,device=device)
    for b,f in enumerate(fs):
        n=len(f['input_ids']);ids[b,:n]=torch.tensor(f['input_ids'],device=device);attention[b,:n]=1
        for c,span in enumerate(f['candidates']):
            valid[b,c]=True
            if span['tokens']:spans[b,c,span['tokens']]=1
    return dict(input_ids=ids,attention_mask=attention,span_mask=spans,candidate_mask=valid)


def prepared_rows(rows,tok,max_length=128):
    result=[]
    for row in rows:
        f=features(row['input'],tok,max_length);t=targets(row['output'],f)
        result.append(dict(id=row['id'],input=row['input'],output=row['output'],features=f,targets=t))
    return result


def audit(tok,max_length=128):
    train=train_rows();groups=validation_rows();train_text={r['input'].strip().casefold() for r in train}
    result=dict(manifest=manifest(max_length),training_rows=len(train),
        tokenizer_vocab_size=tok.vocab_size,tokenizer_reference_ids=tok('turn on the washing machine')['input_ids'],groups={})
    for name,rows in [('train',train),*groups.items()]:
        report=dict(rows=len(rows),overflow=[],uncovered=[],max_tokens=0,max_candidates=0,accepted=0,rejected=0)
        for row in rows:
            if name!='train' and row['input'].strip().casefold() in train_text:raise ValueError('TRAIN/validation overlap')
            report['max_tokens']=max(report['max_tokens'],len(tok(row['input'],truncation=False)['input_ids']))
            try:f=features(row['input'],tok,max_length)
            except ValueError as exc:
                report['overflow'].append(dict(id=row['id'],error=str(exc)));continue
            t=targets(row['output'],f)
            report['max_candidates']=max(report['max_candidates'],len(f['candidates']))
            report['accepted' if t['accepted'] else 'rejected']+=1
            if t['uncovered']:report['uncovered'].append(dict(id=row['id'],fields=t['uncovered'],input=row['input']))
        report['ready']=not report['overflow'] and not report['uncovered'];result['groups'][name]=report
    result['data_ready']=all(g['ready'] for g in result['groups'].values())
    return result
