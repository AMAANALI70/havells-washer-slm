"""One pretrained encoder with schema heads and learned numeric role selection.

Host feasibility only. No model is qualified and no hardware runtime is added.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import BertModel
from washer_encoder_data import BACKBONE,DURATIONS,PRIORITIES,domains,default_class,contract,assemble


class WasherEncoder(nn.Module):
    def __init__(self,encoder):
        super().__init__();self.encoder=encoder;h=encoder.config.hidden_size
        self.summary=nn.Sequential(nn.Linear(2*h,h),nn.Tanh())
        self.fields=nn.ModuleDict({k:nn.Linear(h,len(v)) for k,v in domains().items()})
        self.options=nn.Linear(h,len(contract.OPTIONS)*3)
        self.priorities=nn.Linear(h,len(PRIORITIES)*2)
        self.span=nn.Linear(h,h,bias=False);self.context=nn.Linear(h,h,bias=False)
        self.roles=nn.Parameter(torch.zeros(len(DURATIONS),h));nn.init.normal_(self.roles,std=.02)
        self.pointer=nn.Linear(h,1,bias=False);self.absent=nn.Linear(h,len(DURATIONS))

    @classmethod
    def pretrained(cls):
        from washer_encoder_data import manifest
        manifest()  # Exact local pretrained files; never random fallback/download.
        return cls(BertModel.from_pretrained(BACKBONE,local_files_only=True))

    def forward(self,input_ids,attention_mask,span_mask,candidate_mask):
        hidden=self.encoder(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state
        mean=(hidden*attention_mask.unsqueeze(-1)).sum(1)/attention_mask.sum(1,keepdim=True)
        pooled=self.summary(torch.cat([hidden[:,0],mean],-1))
        return self.decode_features(hidden,pooled,span_mask,candidate_mask)

    def decode_features(self,hidden,pooled,span_mask,candidate_mask):
        span=torch.einsum('bcl,blh->bch',span_mask,hidden)/span_mask.sum(-1,keepdim=True).clamp_min(1)
        joint=self.span(span)[:,None,:,:]+self.context(pooled)[:,None,None,:]+self.roles[None,:,None,:]
        pointer=self.pointer(torch.tanh(joint)).squeeze(-1)
        # Candidate zero is learned absence, not a real token or a guessed value.
        pointer=torch.cat([self.absent(pooled).unsqueeze(-1),pointer[:,:,1:]],-1)
        pointer=pointer.masked_fill(~candidate_mask[:,None,:],-1e9)
        return dict(categorical={k:head(pooled) for k,head in self.fields.items()},
            options=self.options(pooled).reshape(-1,len(contract.OPTIONS),3),
            priorities=self.priorities(pooled).reshape(-1,len(PRIORITIES),2),durations=pointer)


def presence_mean(losses,present,present_weight=None):
    """Historical batch balance, or opt-in fixed TRAIN-weighted mean."""
    if present_weight is None:
        groups=[losses[mask].mean() for mask in (present,~present) if mask.any()]
        return torch.stack(groups).mean()
    weight=torch.as_tensor(present_weight,device=losses.device,dtype=losses.dtype)
    weights=torch.where(present,weight,torch.ones_like(losses))
    return (weights*losses).sum()/weights.sum()


def gold_loss(output,items,presence_weights=None):
    device=output['durations'].device
    accepted=torch.tensor([i['targets']['accepted'] for i in items],device=device)
    def balanced(logits,target,present,weight=None):
        # Equalize requested and unspecified fields inside this batch. A cheap
        # all-default prediction must not dominate rare explicit field targets.
        losses=F.cross_entropy(logits,target,reduction='none')
        return presence_mean(losses,present,weight)
    terms=[];intent=None
    for field,logits in output['categorical'].items():
        target=torch.tensor([i['targets']['categorical'][field] for i in items],device=device)
        keep=torch.ones_like(accepted) if field=='intent' else accepted
        for role in DURATIONS:
            if contract.SOURCES.get(role)==field:
                keep=keep&torch.tensor([i['output'].get(role) is not None for i in items],device=device)
        if field=='intent':intent=F.cross_entropy(logits,target)
        elif keep.any():
            default=default_class(field)
            weight=None if presence_weights is None else presence_weights['categorical'][field]['present_weight']
            terms.append(balanced(logits[keep],target[keep],target[keep]!=default,weight))
    # Intent is its own task, rather than one diluted term among32 heads.
    groups=[intent]
    if terms:groups.append(torch.stack(terms).mean())
    if accepted.any():
        for name in ('options','priorities'):
            target=torch.tensor([i['targets'][name] for i in items],device=device)
            flat=target[accepted].flatten()
            weight=None
            if presence_weights is not None:
                names=contract.OPTIONS if name=='options' else PRIORITIES
                weight=torch.tensor([presence_weights[name][n]['present_weight'] for n in names],device=device)
                weight=weight.repeat(target[accepted].shape[0])
            groups.append(balanced(output[name][accepted].flatten(0,1),flat,flat!=0,weight))
        duration_terms=[]
        logp=output['durations'].log_softmax(-1)
        for b,item in enumerate(items):
            if not item['targets']['accepted']:continue
            if item['targets']['uncovered']:raise ValueError('Uncovered numeric gold; data audit must pass')
            for r,matches in enumerate(item['targets']['durations']):
                # Equal-valued occurrences are marginalized, never assigned by first/last position.
                duration_terms.append(-torch.logsumexp(logp[b,r,matches],0))
        if duration_terms:groups.append(torch.stack(duration_terms).mean())
    return torch.stack(groups).mean()


def command_log_probability(output,index,command,feat):
    """Semantic event score for real-teacher candidate KD across tokenizers.

    This is a factorized structured model, not vocabulary-token KL. Unavailable
    numeric values cannot be invented; such candidate sets must be excluded and
    counted explicitly before distillation.
    """
    from washer_encoder_data import targets
    t=targets(command,feat)
    if t['uncovered']:raise ValueError('Teacher candidate not representable by input spans')
    terms=[output['categorical']['intent'][index].log_softmax(-1)[t['categorical']['intent']]]
    # REJECT is the entire observable event: assemble() ignores every other
    # head when that intent wins, and gold_loss masks those heads for rejection.
    # Summing arbitrary default-field scores would teach a different event.
    if command=={'reject':True}:return terms[0]
    for field,logits in output['categorical'].items():
        if field=='intent':continue
        if any(contract.SOURCES.get(role)==field and command.get(role) is None for role in DURATIONS):continue
        terms.append(logits[index].log_softmax(-1)[t['categorical'][field]])
    for name in ('options','priorities'):
        logp=output[name][index].log_softmax(-1)
        terms.append(logp.gather(-1,torch.tensor(t[name],device=logp.device).unsqueeze(-1)).sum())
    logp=output['durations'][index].log_softmax(-1)
    for role,matches in enumerate(t['durations']):
        terms.append(torch.logsumexp(logp[role,matches if t['accepted'] else [0]],0))
    return torch.stack(terms).sum()


def semantic_distillation_loss(output,index,candidates,probabilities,feat,temperature=2.):
    if temperature<=0:raise ValueError('Invalid KD temperature')
    if any(c=={'reject':True} for c in candidates):
        raise ValueError('Mixed rejection/accepted KD events are blocked; prepare verified accepted-only preference panels')
    teacher=torch.as_tensor(probabilities,device=output['durations'].device,dtype=torch.float32)
    if (len(candidates)<2 or len(teacher)!=len(candidates) or not torch.isfinite(teacher).all()
            or (teacher<0).any() or abs(float(teacher.sum())-1)>1e-5):raise ValueError('Invalid actual teacher distribution')
    scores=torch.stack([command_log_probability(output,index,c,feat) for c in candidates])
    return F.kl_div(F.log_softmax(scores/temperature,0),teacher,reduction='sum')*temperature**2


def predictions(output,items,*,option_margin=0.):
    if not math.isfinite(option_margin) or option_margin<0:
        raise ValueError('Option margin must be finite and nonnegative')
    categorical={k:v.argmax(-1).detach().cpu().tolist() for k,v in output['categorical'].items()}
    option_scores=output['options']
    option_states=option_scores.argmax(-1)
    filtered_options=None
    if option_margin:
        confidence=option_scores[...,1:].amax(-1)-option_scores[...,0]
        filtered_options=option_states.masked_fill(confidence<=option_margin,0).detach().cpu().tolist()
    options=option_states.detach().cpu().tolist()
    priorities=output['priorities'].argmax(-1).detach().cpu().tolist()
    durations=output['durations'].argmax(-1).detach().cpu().tolist()
    result=[]
    for b,item in enumerate(items):
        try:
            value=assemble({k:v[b] for k,v in categorical.items()},options[b],priorities[b],durations[b],item['features'])
            # Apply confidence filtering only to a command that passed validation.
            if filtered_options is not None and value!={'reject':True} and filtered_options[b]!=options[b]:
                value['options']=[name for name,state in zip(contract.OPTIONS,filtered_options[b]) if state==1]
                value['disabled_options']=[name for name,state in zip(contract.OPTIONS,filtered_options[b]) if state==2]
            result.append(dict(predicted=value,error=None,valid=True))
        except (ValueError,TypeError,IndexError) as exc:
            result.append(dict(predicted=None,error=str(exc),valid=False,
                raw_decisions=dict(categorical={k:v[b] for k,v in categorical.items()},
                    options=options[b],priorities=priorities[b],duration_indices=durations[b],
                    duration_candidate_minutes=[c['minutes'] for c in item['features']['candidates']])))
    return result
