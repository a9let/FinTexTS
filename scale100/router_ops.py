"""Frozen 100-stock Q1 pool, full-batch A/C fits and trajectory-derived B."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import torch

from scale100 import common as c
import mean_router_experiment as m
from forecasting_task.mean_router import fit_router,validate_cache,fit_scaler,subset,Router
from forecasting_task.mean_router_protocol import PROTOCOL,BASE_SHA,BASE_DATASET_SHA256


def manifest(request):
    rows=[r for r in request['records'] if r['series']=='q1']
    seeds=request.get('seeds',c.SEEDS)
    expected={(task['kind'],task['cell'],task['ticker'],task['seed']) for task in c.tasks(request['output'],request['names'])
              if task['series']=='q1' and task['seed'] in seeds}
    keys=[(r['kind'],r['cell'],r['ticker'],r['seed']) for r in rows]
    if len(keys)!=len(expected) or set(keys)!=expected or any(r['state']!='reusable' for r in rows):
        raise ValueError('The complete exact Q1 expert/baseline pool is required')
    tasks=[]
    for row in rows:
        for name,digest in row['source_artifacts'].items():
            if c.sha256(Path(row['source_output'])/name)!=digest: raise ValueError('Q1 source changed after audit')
        tasks.append(row['verified_task'])
    for ticker in request['names']:
        for seed in seeds:
            stock=[r for r in tasks if r['ticker']==ticker and r['seed']==seed]
            reference=stock[0]
            for other in stock[1:]:
                epochs=min(len(reference['train_batch_orders']),len(other['train_batch_orders']))
                if (reference['evidence']!=other['evidence'] or reference['initial']['film_sha256']!=other['initial']['film_sha256']
                        or reference['train_batch_orders'][:epochs]!=other['train_batch_orders'][:epochs]):
                    raise ValueError('Q1 experts differ in data, windows, scaler, common initialization or batch order')
    root=Path(request['output'])/'q1/FiLM'
    value=dict(protocol=PROTOCOL,backbone='FiLM',base_sha=BASE_SHA,source_sha=request['implementation_sha'],tasks=tasks,
               cohort=c.read(request['cohort_file']),cohort_sha256=c.sha256(request['cohort_file']),
               expert_order=list(m.CONFIGS),test_previously_inspected=True)
    c.pin(root/'expert_manifest.json',value)
    inventory=c.read(Path(request['output'])/'inventory.json')
    c.pin(root/'data_audit.json',dict(base_sha=BASE_SHA,actual_dataset_sha256=BASE_DATASET_SHA256,
        records=[dict(ticker=r['ticker'],evidence=r['evidence'],current_policy_verification=r['status']) for r in inventory['records']]))
    return value


def check_pool(cache,manifest,root,seed,test=False):
    validate_cache(cache)
    names=manifest['cohort']['tickers']; order=manifest['expert_order']
    if order!=list(m.CONFIGS): raise ValueError('Canonical expert axis differs')
    selected=[r for r in manifest['tasks'] if r['seed']==seed]
    expected=dict(manifest_sha256=c.sha256(root/'expert_manifest.json'),
        checkpoints={r['checkpoint']:r['checkpoint_sha256'] for r in selected},split='test' if test else 'val',backbone='FiLM',seed=seed,
        cohort=dict(tickers=names,cohort_sha256=manifest['cohort_sha256']),expert_order=order)
    if cache['source']!=expected or list(cache['source']['checkpoints'])!=list(expected['checkpoints']):
        raise ValueError('Cache source/cohort/expert/checkpoint order differs')
    if set(cache['ticker'].tolist())!=set(range(len(names))): raise ValueError('Cache is missing stocks, including IDs above ten')
    offset=0
    for ticker_id,ticker in enumerate(names):
        indices=torch.where(cache['ticker']==ticker_id)[0]
        if not torch.equal(indices,torch.arange(offset,offset+len(indices))): raise ValueError('Cache ticker blocks are out of order')
        offset+=len(indices)
        proof=next(r for r in selected if r['ticker']==ticker)['evidence']['windows']['test' if test else 'val']
        dates=[cache['dates'][i] for i in indices]; targets=[cache['target_dates'][i] for i in indices]
        if dates!=sorted(set(dates)) or any(not (d<t[0]<t[1]<t[2]) for d,t in zip(dates,targets)):
            raise ValueError('Cache dates/targets are duplicated, unordered or not future targets')
        actual={
            'dates_sha256':hashlib.sha256(('\n'.join(dates)+'\n').encode()).hexdigest(),
            'target_dates_sha256':hashlib.sha256(''.join('|'.join(t)+'\n' for t in targets).encode()).hexdigest(),
            'targets_sha256':hashlib.sha256(cache['targets'][indices].numpy().astype('<f4').tobytes()).hexdigest(),
            'inputs_sha256':hashlib.sha256(cache['inputs'][indices].numpy().astype('<f4').tobytes()).hexdigest()}
        if proof['windows']!=len(indices) or any(proof[k]!=v for k,v in actual.items()):
            raise ValueError('Cache normalized inputs, targets or dates differ from expert proof')
        if not test:
            q1=[i for i in indices.tolist() if all('2022-01-01'<=d<'2022-04-01' for d in cache['target_dates'][i])]
            for k,cell in enumerate(order):
                task=next(r for r in selected if r['ticker']==ticker and r['cell']==cell)
                error=(cache['predictions'][q1,k]-cache['targets'][q1]).square().mean().item()
                if not np.isclose(error,task['q1_mse'],rtol=1e-4,atol=1e-6): raise ValueError('Q1 cache expert column/metric differs')
            baseline=next(r for r in selected if r['ticker']==ticker and r['kind']=='controls')
            actual=(cache['baseline'][q1]-cache['targets'][q1]).square().mean().item()
            if not np.isclose(actual,baseline['q1_mse'],rtol=1e-4,atol=1e-6): raise ValueError('Q1 baseline cache metric differs')
    torch.testing.assert_close(cache['persistence'],cache['inputs'][:,-1:].expand(-1,3,-1),rtol=0,atol=0)
    return cache


def cache(request):
    value=manifest(request); root=Path(request['output'])/'q1/FiLM'
    args=SimpleNamespace(output=root,expert_manifest=root/'expert_manifest.json',backbone='FiLM',
                         data=Path(request['data']),inference_batch_size=32)
    from forecasting_task.models import FiLM
    FiLM.device=torch.device('cpu')
    outputs=[]
    for seed in request.get('seeds',c.SEEDS):
        for test in (False,):
            actual=m.create_cache(args,seed,test=test)
            check_pool(actual,value,root,seed,test)
            path=m.cache_path(args,seed,test); outputs.append(dict(path=str(path),sha256=c.sha256(path)))
    return outputs


def fit(request):
    task=request['task']; root=Path(request['output'])/'q1/FiLM'
    selected=c.read(root/'expert_manifest.json'); seed=task['seed']
    pool=check_pool(torch.load(root/'cache'/f'seed{seed}_validation.pt',weights_only=True),selected,root,seed)
    settings=task['config']
    fit_router(pool,Path(task['output']),task['cell'],seed,lr=.001,epochs=settings['updates'],patience=settings['patience'],
        batch_size=128,regularization=.001,resume=request.get('resume',False),include_initial=settings['include_initial'],
        provenance=dict(implementation_sha=request['implementation_sha'],cohort_sha256=selected['cohort_sha256'],
                        expert_manifest_sha256=c.sha256(root/'expert_manifest.json')))
    return dict(task,state='reusable',reason='Router completion verified against full frozen cohort cache',
                artifacts={name:c.sha256(Path(task['output'])/name) for name in ('completed.json','best_checkpoint.pt','last_checkpoint.pt','summary.json','history.json')})


def derive_b(history,initial_mse):
    best=float(initial_mse); wait=0; chosen=0; stop=0
    for row in history:
        step=row['epoch']
        if step==0: continue
        if step!=stop+1: raise ValueError('B requires a complete consecutive A trajectory')
        stop=step
        if row['router_validation_mse']<best:
            best=row['router_validation_mse']; chosen=step; wait=0
        else: wait+=1
        if wait>=20 or step==200: break
    if wait<20 and stop<200: raise ValueError('A prefix does not cover the B stop; B is unconfirmed')
    return dict(best_step=chosen,best_q4_mse=best,stop_step=stop,patience=20,max_updates=200,include_initial=True)


def b_state(output,mode,seed,pool):
    from router_budget_source import compare_history
    aroot=Path(output)/'router/A'/mode/f'seed{seed}'; croot=Path(output)/'router/C'/mode/f'seed{seed}'
    a=torch.load(aroot/'best_checkpoint.pt',weights_only=True); alast=torch.load(aroot/'last_checkpoint.pt',weights_only=True)
    current=torch.load(croot/'last_checkpoint.pt',weights_only=True)
    proof=compare_history(alast['history'],current['history'])
    left={r['epoch']:r for r in alast['history']}; right={r['epoch']:r for r in current['history'] if r['epoch']>0}
    for step in sorted(set(left)&set(right)):
        if not left[step].get('step_state_sha256') or left[step]['step_state_sha256']!=right[step].get('step_state_sha256'):
            raise ValueError('A/C model, optimizer and batch-generator prefix fingerprints differ')
    mu,sigma=fit_scaler(subset(pool,'2022-04-01','2022-10-01')['features'])
    q4=subset(pool,'2022-10-01','2023-01-01'); initial=Router(mode).eval()
    from forecasting_task.mean_router import equal_ticker_mse
    with torch.no_grad(): metric=equal_ticker_mse(initial(q4['predictions'],(q4['features']-mu)/sigma),q4['targets'],q4['ticker']).item()
    choice=derive_b(alast['history'],metric)
    if choice['best_step']==0:
        state=dict(model=initial.state_dict(),scaler_mean=mu,scaler_scale=sigma,epoch=0,best=metric)
    elif choice['best_step']==a['epoch']: state=a
    else: raise ValueError('Selected B parameters are not available in the validated A prefix')
    return state,dict(choice,trajectory=proof,verification='full_gradient_trajectory_fingerprints_and_B_stopping_simulation')


if __name__=='__main__':
    request=c.read(sys.argv[1])
    c.atomic(sys.argv[2],cache(request) if request['action']=='cache' else fit(request))
