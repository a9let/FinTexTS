"""Preserved Q1 runner, plus explicit full-2022 reproduction of the historical baseline."""
from pathlib import Path
from types import SimpleNamespace
import sys
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from scale100 import common as c
import mean_router_experiment as m
from forecasting_task import run
from forecasting_task.mean_router_protocol import evidence, full_evidence, MatchedBaseline, PROTOCOL, assignments
from forecasting_task.models.GroupText import build_text_model
from forecasting_task.data_provider.context_novelty import gate_batch_inputs
from scale100.predictions import window_dates


def training_proof(saved,last,task,data):
    args=SimpleNamespace(**saved['args'])
    if args.used_col_prefixes!=list(c.GROUPS): raise ValueError('Saved group order differs')
    if last.get('scheduler_state_dict','missing') is not None or saved.get('scheduler_state_dict','missing') is not None:
        raise ValueError('Expert protocol has no scheduler')
    ds=m.datasets(args,data)
    history=last['history']
    if [r['epoch'] for r in history]!=list(range(1,last['epoch']+1)): raise ValueError('Expert history is incomplete')
    orders,generator=m.grid.replay_orders(len(ds['train']),32,task['seed'],last['epoch'],last['epoch'])
    if orders!=[r['train_batch_order'] for r in history] or not torch.equal(generator,last['rng']['generator']):
        raise ValueError('Expert TRAIN order/generator replay differs')
    if not {'torch','cuda','python','numpy','generator'}.issubset(last['rng']): raise ValueError('Incomplete resume RNG state')
    if any(group['lr']!=.001 or group.get('weight_decay',0)!=0 for group in last['optimizer_state_dict']['param_groups']):
        raise ValueError('Expert Adam settings differ')
    from forecasting_task.models import FiLM
    previous=FiLM.device; FiLM.device=torch.device('cpu')
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(task['seed']); model=run.FiLM(args)
            baseline=task['kind'] in ('controls','baseline')
            text=MatchedBaseline(3) if baseline else build_text_model(args.text_model_config,args.group_weight_mode)
            initial=(dict(film_sha256=m.state_fingerprint(model),joint_head_sha256=m.state_fingerprint(text)) if baseline
                     else m.grid.common_initialization(model,text))
            if initial!=saved['args']['common_initialization']:
                raise ValueError('Seeded common FiLM/text head/gate initialization differs')
    finally: FiLM.device=previous


def verify(task,data,sha,epochs=50):
    output=Path(task['output']); baseline=task['series']=='full'
    if not baseline:
        result=m.verify_completed(task,sha,data,epochs)
        saved=torch.load(output/'best_checkpoint.pt',map_location='cpu',weights_only=False)
        c.model_contract(saved['args'])
        last=torch.load(output/'last_checkpoint.pt',map_location='cpu',weights_only=False)
        if yaml.safe_load((output/'args.yaml').read_text(encoding='utf-8'))!=saved['args']:
            raise ValueError('Q1 args/checkpoint differ')
        training_proof(saved,last,task,data)
        return result
    marker=c.read(output/'completed.json')
    names={'best_checkpoint.pt','last_checkpoint.pt','summary.json','history.jsonl','args.yaml'}
    if set(marker['artifacts'])!=names: raise ValueError('Incomplete full baseline completion marker')
    for name,digest in marker['artifacts'].items():
        if c.sha256(output/name)!=digest: raise ValueError('Full baseline artifact changed: '+name)
    saved=torch.load(output/'best_checkpoint.pt',map_location='cpu',weights_only=False)
    args=saved['args']
    c.model_contract(args)
    if yaml.safe_load((output/'args.yaml').read_text(encoding='utf-8'))!=args:
        raise ValueError('Baseline args/checkpoint differ')
    expected={**m.shared.SETTINGS,**task['config'],'selection_protocol':'full_validation_control',
              'matched_original_baseline':True,'num_epoch':epochs,'seed':task['seed'],'code_commit':sha}
    expected.pop('text_temporal_pool',None)
    if any(args.get(k)!=v for k,v in expected.items()): raise ValueError('Full baseline protocol/config differs')
    datasets=m.datasets(SimpleNamespace(**args),data)
    proof=full_evidence(datasets)
    if 'assignments' in saved['evidence']:
        # Backward verification of the previous full-baseline metadata format.
        proof=evidence(datasets); proof['protocol']='full_validation_control'
    if saved['evidence']!=proof or saved['scaler']!=proof['scaler'] or marker['signature']!=saved['signature']:
        raise ValueError('Full baseline data/scaler/signature differs')
    last=torch.load(output/'last_checkpoint.pt',map_location='cpu',weights_only=False)
    selected=min(last['history'],key=lambda r:r['expert_selection_mse'])
    if (selected['epoch']!=saved['epoch'] or selected['expert_selection_mse']!=saved['best_mse']
            or (last['epoch']!=epochs and last['patience_counter']<10)):
        raise ValueError('Full baseline validation checkpoint or completion differs')
    training_proof(saved,last,task,data)
    return dict(task,checkpoint=str(output/'best_checkpoint.pt'),checkpoint_sha256=c.sha256(output/'best_checkpoint.pt'),
                source_sha=sha,evidence=proof,initial=args['common_initialization'],q1_mse=None,
                train_batch_orders=[row['train_batch_order'] for row in last['history']])


@torch.no_grad()
def replay(task,data,path):
    from scale100.predictions import cached
    splits=('val',) if task['series']=='q1' else ('val','test')
    existing=cached(path,task['checkpoint_sha256'],task['evidence']['windows'],splits)
    if existing is not None: return existing
    saved=torch.load(task['checkpoint'],map_location='cpu',weights_only=False)
    args=SimpleNamespace(**saved['args']); result={}
    from forecasting_task.models import FiLM
    previous=FiLM.device; FiLM.device=torch.device('cpu')
    try:
        with torch.random.fork_rng(devices=[]):
            film=run.FiLM(args).eval()
            baseline=task['kind'] in ('controls','baseline')
            text=(MatchedBaseline(3) if baseline else build_text_model(args.text_model_config,args.group_weight_mode)).eval()
        film.load_state_dict(saved['model_state_dict'],strict=True); text.load_state_dict(saved['text_model_state_dict'],strict=True)
        datasets=m.datasets(args,data)
        for split in splits:
            values={k:[] for k in ('inputs','predictions','targets','components')}
            ds=datasets[split]
            for batch in DataLoader(ds,batch_size=32,shuffle=False):
                x,e,xm,ym,decoder,y=run._prepare_batch(batch,torch.device('cpu'),3,16)
                financial=film(x,xm,decoder,ym)
                metadata=gate_batch_inputs(batch[6],e,torch.device('cpu'),use_window=True)
                if baseline:
                    prediction=text(financial,x[:,-1],e[:,-1],**metadata)
                    pooled=metadata['baseline_embedding']; present=(pooled.abs().sum(-1)>=1e-6)[:,None,None]
                    anchor=.1*x[:,-1:].expand(-1,3,-1)*present
                    components=torch.stack((.9*financial,anchor,prediction-.9*financial-anchor),1)
                else:
                    prediction,detail=text(financial,x[:,-1],e[:,-1],price_window=x,return_details=True,**metadata)
                    components=torch.cat((.9*financial[:,None],(.1*x[:,-1:].expand(-1,3,-1))[:,None],
                        detail['contributions'][...,None].expand(-1,-1,-1,4)),1)
                torch.testing.assert_close(components.sum(1),prediction,rtol=1e-5,atol=1e-6)
                for key,value in (('inputs',x),('predictions',prediction),('targets',y),('components',components)):
                    values[key].append(value)
            payload={key:torch.cat(value) for key,value in values.items()}; payload.update(window_dates(ds))
            if split=='val':
                selected=assignments(ds)[0]['expert_selection'] if task['series']=='q1' else list(range(len(ds)))
                metric=(payload['predictions'][selected]-payload['targets'][selected]).square().mean().item()
                if not np.isclose(metric,saved['best_mse'],rtol=1e-4,atol=1e-6):
                    raise ValueError(f'Checkpoint selection MSE replay differs: {metric} / {saved["best_mse"]}')
            result[split]=payload
    finally: FiLM.device=previous
    result['source']=dict(source_sha=task['source_sha'],checkpoint=task['checkpoint'],checkpoint_sha256=task['checkpoint_sha256'],
                         selection_protocol=args.selection_protocol,initialization=task['initial'],evidence=task['evidence'])
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp'); torch.save(result,temporary); temporary.replace(path)
    return result


def candidates(request,task):
    output=Path(task['output'])
    if output.exists(): return [output]
    roots=request['roots']
    if task['series']=='full':
        return [Path(roots['baseline_root'])/'full/baseline'/task['ticker']/f'seed{task["seed"]}'/'output']
    paths=[]
    for name in ('q1_root','budget_root'):
        root=Path(roots[name]); paths.append(root/task['kind']/task['cell']/task['ticker']/f'seed{task["seed"]}'/'output')
        if (root/'expert_manifest.json').exists():
            for old in c.read(root/'expert_manifest.json').get('tasks',[]):
                if all(old.get(k)==task[k] for k in ('kind','cell','ticker','seed')):
                    paths.append(Path(old['output']))
    return list(dict.fromkeys(paths))


def historical_baseline_observation(output,data,task,saved):
    """Describe actual legacy settings/scaler/test evidence without promoting partial val."""
    args=saved.get('args',{})
    if not args and (output/'args.yaml').exists(): args=yaml.safe_load((output/'args.yaml').read_text(encoding='utf-8'))
    fields=[key for key in m.shared.SETTINGS if key not in ('group_gate','fusion_mode')]+['d_model','dropout','num_epoch','used_col_prefixes']
    result=dict(source_output=str(output),source_sha=args.get('code_commit'),checkpoint_sha256=c.sha256(output/'best_checkpoint.pt'),
        settings={key:args.get(key) for key in fields},validation_verification='partial',
        settings_differences={key:dict(saved=args.get(key),expected=value) for key,value in m.shared.SETTINGS.items()
                              if key not in ('group_gate','fusion_mode') and args.get(key)!=value})
    try:
        config=SimpleNamespace(**{**m.shared.SETTINGS,**args,'data_path':task['ticker']+'.parquet','text_window':20,
                                  'used_col_prefixes':list(c.GROUPS),'matched_original_baseline':True})
        ds=m.datasets(config,data)
        for name in ('mean','scale','var'):
            actual=getattr(ds['train'].scaler,name+'_')
            if not np.allclose(actual,saved['scaler_'+name],rtol=1e-7,atol=1e-9): raise ValueError('Historical scaler differs: '+name)
        result['scaler_verification']='matches_current_train_only_scaler'
        if (output/'test_io.pt').exists():
            from forecasting_task.window_evidence import window_evidence,check_saved_test_windows
            check_saved_test_windows(output/'test_io.pt',window_evidence(ds['test']))
            io=torch.load(output/'test_io.pt',map_location='cpu',weights_only=False)
            error=torch.as_tensor(io['outputs'])-torch.as_tensor(io['ground_truths'])
            mse=float(error.double().square().mean()); mae=float(error.double().abs().mean())
            summary=c.read(output/'summary.json')
            if not np.isclose(mse,summary['best_test_mse'],rtol=1e-4,atol=1e-6): raise ValueError('Historical test MSE differs')
            result.update(test_window_verification='matches_saved_normalized_inputs_targets',test_mse=mse,test_mae=mae)
        result['reason']='Historical validation source/window/TRAIN initialization fingerprints are insufficient; not reused as a fully matched control'
    except (OSError,ValueError,TypeError,KeyError,RuntimeError) as error:
        result.update(verification='partial_or_mismatch',reason=str(error))
    return result


def audit_tasks(request):
    rows=[]
    for task in request['tasks']:
        row=dict(task,state='needs_fit',reason='No compatible completed source found',source_output=None)
        for source in candidates(request,task):
            if not source.exists(): continue
            current=source==Path(task['output'])
            try:
                if current and not (source/'completed.json').exists():
                    row.update(reason='Incomplete expert preserved; --resume restores last checkpoint'); break
                saved=torch.load(source/'best_checkpoint.pt',map_location='cpu',weights_only=False)
                if task['series']=='full' and saved.get('args',{}).get('selection_protocol')!='full_validation_control':
                    row.update(reason='Historical baseline has partial validation provenance; reproduce db35a2d joint-head baseline with full-2022 selection',
                               historical_source=str(source),historical_verification='partial',
                               historical_baseline=historical_baseline_observation(source,Path(request['data']),task,saved))
                    # Preserve and describe the old baseline, never promote partial evidence.
                    continue
                sha=saved['args']['code_commit']
                if sha not in (*c.SOURCE_SHAS.values(),request['implementation_sha']):
                    raise ValueError('Unrecognized expert source SHA')
                verified=verify(dict(task,output=str(source)),Path(request['data']),sha)
                path=Path(request['output'])/'predictions'/(task['id'].replace('/','__')+'.pt')
                replay(verified,Path(request['data']),path)
                row.update(state='reusable',reason='Protocol, saved fingerprints, scaler and selected metric replay verified',
                    source_output=str(source),source_sha=sha,checkpoint_sha256=verified['checkpoint_sha256'],
                    verified_task=verified,predictions=str(path),predictions_sha256=c.sha256(path),
                    source_artifacts={name:c.sha256(source/name) for name in ('best_checkpoint.pt','last_checkpoint.pt','summary.json','history.jsonl','args.yaml')})
                break
            except (OSError,ValueError,TypeError,KeyError,RuntimeError) as error:
                row.update(state='blocked' if current else 'needs_fit',reason=f'Source rejected: {type(error).__name__}: {error}',
                           source_output=str(source))
        rows.append(row)
        if row['source_output'] or row['state']=='blocked':
            print(f'AUDIT {task["id"]} {row["state"]}: {row["reason"]}',flush=True)
    return rows


def train(request):
    if not torch.cuda.is_available(): raise ValueError('CUDA unavailable')
    torch.empty(1,device='cuda')
    task=request['task']; output=Path(task['output']); epochs=request.get('epochs',50)
    protocol='temporally_separated' if task['series']=='q1' else 'full_validation_control'
    output.parent.mkdir(parents=True,exist_ok=True)
    command=m.shared.training_command(m.grid.MODE,task['ticker'],task['seed'],epochs,request['implementation_sha'],
        Path(request['data']),output,dict(task['config']))
    command+=['--selection_protocol',protocol]
    if task['kind'] in ('baseline','controls'): command+=['--matched_original_baseline']
    if request.get('resume'): command+=['--protocol_resume']
    start=time.monotonic()
    status=m.subprocess.call(command,cwd=c.ROOT)
    if status: raise RuntimeError(f'Expert runner exited {status}')
    verified=verify(task,Path(request['data']),request['implementation_sha'],epochs)
    path=Path(request['output'])/'predictions'/(task['id'].replace('/','__')+'.pt')
    replay(verified,Path(request['data']),path)
    return dict(task,state='reusable',reason='New fit verified',source_output=task['output'],
        source_sha=request['implementation_sha'],checkpoint_sha256=verified['checkpoint_sha256'],verified_task=verified,
        predictions=str(path),predictions_sha256=c.sha256(path),wall_seconds=time.monotonic()-start,
        source_artifacts={name:c.sha256(output/name) for name in ('best_checkpoint.pt','last_checkpoint.pt','summary.json','history.jsonl','args.yaml')})


if __name__=='__main__':
    request=c.read(sys.argv[1])
    c.atomic(sys.argv[2],audit_tasks(request) if request['action']=='audit' else train(request))
