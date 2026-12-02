"""Separate loss proposal, not connected to any trainer or decoder.

Preserve requested-state supervision and reallocate part of the existing
absent-state budget toward the worst unrequested options for each request.
"""
import torch
from torch.nn import functional as F


def option_terms(logits,target,accepted=None,top_k=2):
    if logits.ndim!=3 or logits.shape[-1]!=3 or target.shape!=logits.shape[:2]:
        raise ValueError('Expected per-request absent/on/off targets and logits')
    if top_k<1 or not isinstance(top_k,int):raise ValueError('Positive integer hard-negative budget required')
    if accepted is None:accepted=torch.ones(len(target),dtype=torch.bool,device=logits.device)
    if accepted.shape!=(len(target),):raise ValueError('Wrong accepted-request mask')
    losses=F.cross_entropy(logits.flatten(0,1),target.flatten(),reduction='none').reshape(target.shape)
    positive=(target!=0)&accepted[:,None];negative=(target==0)&accepted[:,None]
    requested=losses[positive].mean() if positive.any() else None
    absent=losses[negative].mean() if negative.any() else None
    # Selection is piecewise constant. Never select a requested or rejected slot.
    scores=losses.detach().masked_fill(~negative,float('-inf'))
    selected=scores.topk(min(top_k,target.shape[1]),dim=1).indices
    picked=losses.gather(1,selected);keep=negative.gather(1,selected)
    counts=keep.sum(1);has=counts!=0
    hard=((picked*keep).sum(1)[has]/counts[has]).mean() if has.any() else None
    return requested,absent,hard


def option_loss(logits,target,accepted=None,hard_fraction=.5,top_k=2):
    if not 0<=hard_fraction<=1:raise ValueError('Convex negative-budget fraction required')
    requested,absent,hard=option_terms(logits,target,accepted,top_k)
    groups=[]
    if requested is not None:groups.append(requested)
    if absent is not None:groups.append((1-hard_fraction)*absent+hard_fraction*hard)
    return torch.stack(groups).mean() if groups else logits.sum()*0
