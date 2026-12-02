"""Versioned gold loss: only the option absence aggregation changes."""
import torch
from torch.nn import functional as F
from washer_encoder import presence_mean
from washer_encoder_data import DURATIONS,PRIORITIES,contract,default_class
from encoder_option_hard_negative_loss import option_loss,option_terms


def gold_loss(output,items,hard_fraction=.25,return_details=False):
    assert hard_fraction in (0,.25)
    presence_weights=None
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
            if name=='options':
                target=torch.tensor([i['targets']['options'] for i in items],device=device)
                groups.append(option_loss(output['options'],target,accepted,hard_fraction=hard_fraction,top_k=2))
                continue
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
    result=torch.stack(groups).mean()
    if not return_details:return result
    target=torch.tensor([i['targets']['options'] for i in items],device=device)
    requested,absent,hard=option_terms(output['options'],target,accepted,top_k=2)
    return result,dict(requested=requested,absent=absent,hard_absent=hard,groups=len(groups),
        requested_events=int(((target!=0)&accepted[:,None]).sum()),absent_events=int(((target==0)&accepted[:,None]).sum()))

