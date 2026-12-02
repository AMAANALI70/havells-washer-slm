"""One bounded custom-student run: gold supervision plus cached semantic KD."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time


def write(path,value):
    temporary=path.with_suffix(path.suffix+'.part')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');temporary.replace(path)


def rank(metric):
    return (metric['correct'],-sum(metric['critical'].values()),-metric['invalid'])


def stop_for_stagnation(stale):return stale>=3


def evaluation_items(rows,tok):
    from washer_encoder_data import features
    return [dict(id=r['id'],input=r['input'],output=r.get('output'),features=features(r['input'],tok)) for r in rows]


def metrics(results):
    counts=dict(cases=len(results),correct=0,invalid=0,
        critical=dict(false_accept=0,opposite_cycle=0,opposite_option=0,unrequested_start=0,wrong_explicit_scope=0))
    run={'START_CYCLE','START_NEW_CYCLE','RESUME'}
    for item in results:
        gold,pred=item.get('expected'),item['predicted']
        counts['invalid']+=not item['valid']
        if gold is None:continue
        counts['correct']+=pred==gold
        if pred is None:continue
        a,b=gold.get('intent'),pred.get('intent');critical=counts['critical']
        critical['false_accept']+=gold=={'reject':True} and pred!=gold
        critical['opposite_cycle']+=(a=='STOP' and b in run) or (a in run and b=='STOP')
        critical['opposite_option']+={a,b}=={'ENABLE_OPTION','DISABLE_OPTION'}
        critical['unrequested_start']+=a is not None and a not in run and b in run
        critical['wrong_explicit_scope']+=a in ('START_NEW_CYCLE','RESUME','CANCEL') and a!=b
    return counts


def worker(args):
    started=time.monotonic();sys.path.insert(0,str(args.project_root/'model'))
    import numpy as np
    import torch
    from safetensors.torch import save_file,load_file
    from washer_encoder import WasherEncoder,gold_loss,semantic_distillation_loss,predictions
    from washer_encoder_data import tokenizer,prepared_rows,train_rows,validation_rows,collate,manifest,digest
    # read() belongs to the unchanged data transport, not model inputs.
    from needle_washer_data import read
    from washer_encoder_teacher import load_preferences
    if not torch.cuda.is_available():raise ValueError('CUDA required; no silent CPU fallback')
    torch.manual_seed(20261028);torch.set_num_threads(2);tok=tokenizer()
    raw=train_rows();validation_raw=validation_rows();train_text={r['input'].strip().casefold() for r in raw}
    if any(r['input'].strip().casefold() in train_text for rows in validation_raw.values() for r in rows):
        raise ValueError('TRAIN/validation overlap')
    rows=prepared_rows(raw,tok);groups={k:prepared_rows(v,tok) for k,v in validation_raw.items()}
    if any(r['targets']['uncovered'] for r in rows+sum(groups.values(),[])):raise ValueError('Uncovered duration gold')
    preferences,teacher=load_preferences(args.teacher_cache,rows);lookup={r['id']:r for r in rows}
    model=WasherEncoder.pretrained().to('cuda')
    optimizer=torch.optim.AdamW([dict(params=model.encoder.parameters(),lr=3e-4),
        dict(params=[p for n,p in model.named_parameters() if not n.startswith('encoder.')],lr=2e-3)],weight_decay=.01)
    total=3*math.ceil(len(rows)/32)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:
        min((step+1)/50,1.)*max(.1,.5*(1+math.cos(math.pi*max(0,step-50)/max(1,total-50)))))
    report=dict(status='training',schema_version=10,manifest=manifest(),teacher=teacher,
        total_updates=total,history=[],selected_step=0,qualified=False,epochs=3,
        optimizer_updates=0,hardware_approval=False,fp32_master_and_compute=True,
        full_training_started=True,quantized_runtime_parity='pending',time_cap_seconds=args.max_seconds)
    def emit(event,**values):print(json.dumps(dict(event=event,**values),allow_nan=False),flush=True)
    def evaluate(items,path):
        model.eval();out=[]
        with torch.inference_mode():
            for offset in range(0,len(items),32):
                batch=items[offset:offset+32]
                for row,pred in zip(batch,predictions(model(**collate(batch,'cuda')),batch)):
                    out.append(dict(id=row['id'],input=row['input'],expected=row.get('output'),**pred,hardware_approval=False))
                if time.monotonic()-started>args.worker_seconds-5:raise TimeoutError('Evaluation budget reached')
        path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in out),encoding='utf-8')
        return metrics(out)
    def validate(step):
        t=time.monotonic();summaries={k:evaluate(v,args.output/f'validation-{step:06d}-{k}.jsonl') for k,v in groups.items()}
        metric=dict(cases=sum(v['cases'] for v in summaries.values()),correct=sum(v['correct'] for v in summaries.values()),
            invalid=sum(v['invalid'] for v in summaries.values()),
            critical={k:sum(v['critical'][k] for v in summaries.values()) for k in next(iter(summaries.values()))['critical']})
        entry=dict(step=step,groups=summaries,seconds=time.monotonic()-t,**metric)
        report['history'].append(entry);emit('validation_complete',**entry);return entry
    def weights(path):
        temporary=path.with_suffix('.part')
        save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},str(temporary))
        temporary.replace(path)
    def checkpoint(step):
        temporary=args.output/'latest-training-state.pt.part'
        torch.save(dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),step=step,kd_weight=alpha,manifest=report['manifest']),temporary)
        temporary.replace(args.output/'latest-training-state.pt');emit('checkpoint_saved',step=step)
    best=validate(0);weights(args.output/'best.safetensors');stale=0;alpha=None;durations=[];step=0
    write(args.output/'training_report.json',report)
    emit('full_training_started',train_rows=len(rows),validation_rows=best['cases'],total_updates=total,
         parameters=sum(p.numel() for p in model.parameters()),gpu=torch.cuda.get_device_name(0))
    rng=np.random.default_rng(20261028);stop_reason='epochs_complete'
    for epoch in range(3):
        order=rng.permutation(len(rows))
        for offset in range(0,len(rows),32):
            if time.monotonic()-started>args.worker_seconds-90:
                stop_reason='time_reserve_reached';break
            items=[rows[int(i)] for i in order[offset:offset+32]]
            record=preferences[step%len(preferences)];kd_item=lookup[record['id']]
            model.train();optimizer.zero_grad(set_to_none=True);torch.cuda.synchronize();t=time.monotonic()
            ce=gold_loss(model(**collate(items,'cuda')),items)
            kd=semantic_distillation_loss(model(**collate([kd_item],'cuda')),0,
                record['candidates'],record['probabilities'],kd_item['features'])
            if alpha is None:
                parameters=[p for p in model.parameters() if p.requires_grad]
                def norm(loss):
                    values=torch.autograd.grad(loss,parameters,retain_graph=True,allow_unused=True)
                    return float(torch.linalg.vector_norm(torch.stack([g.detach().norm() for g in values if g is not None])))
                a,b=norm(ce),norm(kd)
                if not 0<a<float('inf') or not 0<b<float('inf'):raise ValueError('Real CE/KD gradient gate failed')
                alpha=min(.3,.25*a/b);report['kd_weight']=alpha
                emit('actual_kd_gradient_passed',gold_norm=a,kd_norm=b,kd_weight=alpha)
            loss=ce+alpha*kd
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss; optimizer update blocked')
            loss.backward();gradient=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(gradient):raise ValueError('Nonfinite gradient; optimizer update blocked')
            optimizer.step();scheduler.step();torch.cuda.synchronize();step+=1
            durations.append(time.monotonic()-t);report['optimizer_updates']=step
            if step==1 or step%25==0:
                event=dict(step=step,total=total,epoch=epoch+1,ce=float(ce.detach()),kd=float(kd.detach()),
                    gradient_norm=float(gradient),update_seconds=durations[-1],elapsed_seconds=time.monotonic()-started)
                emit('train',**event);write(args.output/'progress.json',event)
            if step==25 or step%200==0:checkpoint(step)
            if step%200==0 or offset+32>=len(rows):
                entry=validate(step)
                complete_command_improved=entry['correct']>best['correct']
                if rank(entry)>rank(best):
                    best=entry;weights(args.output/'best.safetensors');report['selected_step']=step
                stale=0 if complete_command_improved else stale+1
                report['stale_validation_checks']=stale;write(args.output/'training_report.json',report)
                if stop_for_stagnation(stale):stop_reason='validation_stagnation';break
        if stop_reason!='epochs_complete':break
    checkpoint(step);report['stop_reason']=stop_reason
    model.load_state_dict(load_file(str(args.output/'best.safetensors')));model.eval()
    report['selected_weights_sha256']=digest(args.output/'best.safetensors')
    # Verify entire encoder+heads reload together before final diagnostics.
    check=rows[:8]
    with torch.inference_mode():reference=model(**collate(check,'cuda'))
    model.load_state_dict(load_file(str(args.output/'best.safetensors')))
    with torch.inference_mode():restored=model(**collate(check,'cuda'))
    tensors=lambda out:[*out['categorical'].values(),out['options'],out['priorities'],out['durations']]
    error=max(float((a-b).abs().max()) for a,b in zip(tensors(reference),tensors(restored)))
    if error!=0:raise ValueError('FP32 reload parity failed')
    report['fp32_reload_max_error']=error;report['post_selection']={}
    for name in ('original','targeted','r4_development','owner_21','numeric_diagnostic','owner_24'):
        items=evaluation_items(read(args.evaluation_root/(name+'.jsonl')),tok)
        result=evaluate(items,args.output/(name+'.predictions.jsonl'))
        if name=='owner_24':result['correct']=None
        report['post_selection'][name]=result;emit('post_selection',suite=name,**result)
        write(args.output/'training_report.json',report)
    report.update(status='complete',seconds=time.monotonic()-started,
        steady_update_seconds=float(np.median(durations[5:] if len(durations)>5 else durations)),
        peak_cuda_bytes=torch.cuda.max_memory_allocated(),parent_retained=True,
        exceeds_recorded_parent_original=report['post_selection']['original']['correct']>3322,
        retains_recorded_parent_targeted=report['post_selection']['targeted']['correct']>=189)
    write(args.output/'training_report.json',report);emit('full_training_complete',
        selected_step=report['selected_step'],updates=step,stop_reason=stop_reason,seconds=report['seconds'],qualified=False)
    return 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root',type=Path,required=True);p.add_argument('--teacher-cache',type=Path,required=True)
    p.add_argument('--evaluation-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-seconds',type=int,default=720);p.add_argument('--worker-seconds',type=int,default=680)
    p.add_argument('--worker',action='store_true');args=p.parse_args()
    if not 120<=args.max_seconds<=720 or not 100<=args.worker_seconds<=args.max_seconds-10:
        raise ValueError('Full run budget cap exceeded')
    if args.worker:return worker(args)
    args.output.mkdir(parents=True,exist_ok=False)
    environment=dict(os.environ,CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    command=[sys.executable,str(Path(__file__).resolve()),'--worker','--project-root',str(args.project_root),
        '--teacher-cache',str(args.teacher_cache),'--evaluation-root',str(args.evaluation_root),'--output',str(args.output),
        '--max-seconds',str(args.max_seconds),'--worker-seconds',str(args.worker_seconds)]
    timed_out=threading.Event()
    with (args.output/'console.log').open('w',encoding='utf-8') as log:
        with subprocess.Popen(command,env=environment,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as process:
            def timeout():timed_out.set();process.kill()
            timer=threading.Timer(args.max_seconds,timeout);timer.daemon=True;timer.start()
            try:
                for line in process.stdout:log.write(line);log.flush();print(line,end='',flush=True)
                result=process.wait()
            finally:timer.cancel()
    write(args.output/'exit.json',dict(returncode=result,timed_out=timed_out.is_set()))
    return result


if __name__=='__main__':sys.exit(main())
