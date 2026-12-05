"""Small shared experiment entry point around existing FiLM, batch and epoch code."""
import contextlib
import copy
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from film10 import common as c
from film10.data import datasets,evidence
from forecasting_task import run
from forecasting_task.experiment_evidence import state_fingerprint
from forecasting_task.mean_router_protocol import capture_rng,restore_rng
from forecasting_task.models import FiLM
from forecasting_task.models.NewsPriceAttention import build_text
from run_group_memory_queue import queue_lock


@contextlib.contextmanager
def execution_device(device):
    previous=FiLM.device; FiLM.device=torch.device(device)
    try: yield
    finally: FiLM.device=previous


def atomic_save(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp'); torch.save(value,temporary); c.replace(temporary,path)


def initialization(model,text):
    result=dict(film_sha256=state_fingerprint(model),text_parameters=sum(p.numel() for p in text.parameters()),
                film_parameters=sum(p.numel() for p in model.parameters()))
    if hasattr(text,'group_mlps'): result['heads_sha256']=state_fingerprint(text.group_mlps)
    else: result['joint_head_sha256']=state_fingerprint(text.layers)
    if hasattr(text,'cross_attention'):
        result.update(value_sha256=state_fingerprint(text.cross_attention.value),
            query_sha256=state_fingerprint(text.cross_attention.query),key_sha256=state_fingerprint(text.cross_attention.key),
            qkv_sha256=state_fingerprint(text.cross_attention))
    return result


def models(config,seed,device):
    run.set_seed(seed)
    # FiLM first, unchanged dispatch and args. Text never changes its initialization.
    model=run.FiLM(SimpleNamespace(**config)).to(device)
    text=build_text(config).to(device)
    return model,text,initialization(model,text)


def signature(task,proof):
    return dict(protocol=c.PROTOCOL,ticker=task['ticker'],seed=task['seed'],config=task['config'],
                evidence=proof,computation_hashes=c.computation_hashes(),base_sha=c.BASE_SHA)


def validate_completed(task,data=None,recheck_data=True):
    output=Path(task['output']); marker=c.read(output/'completed.json')
    if marker['task_id']!=task['id']: raise ValueError('Task identity differs')
    required={'args.yaml','history.jsonl','best_checkpoint.pt','last_checkpoint.pt','summary.json',
              'validation_io.pt','test_io.pt','validation_attention.npz','test_attention.npz',
              'validation_group_diagnostics.csv','query_sensitivity.csv'}
    if set(marker['artifacts'])!=required: raise ValueError('Completion artifact set differs')
    for name,digest in marker['artifacts'].items():
        path=output/name
        if not path.is_file() or not path.stat().st_size or c.sha256(path)!=digest: raise ValueError('Missing/changed completed artifact: '+str(path))
    summary=c.read(output/'summary.json'); args=yaml.safe_load((output/'args.yaml').read_text(encoding='utf-8'))
    if summary['task']!=task or args['scientific_config']!=task['config'] or args['sampling_policy']!='independent_train_generator':
        raise ValueError('Completed scientific settings/shuffle differ')
    if summary['signature']!=marker['signature']: raise ValueError('Completion signature differs')
    if marker['signature']['computation_hashes']!=c.computation_hashes(): raise ValueError('Training code differs; output preserved')
    best=torch.load(output/'best_checkpoint.pt',map_location='cpu',weights_only=True)
    last=torch.load(output/'last_checkpoint.pt',map_location='cpu',weights_only=True)
    if best['args']!=args or best['signature']!=marker['signature'] or last['signature']!=marker['signature']:
        raise ValueError('Checkpoint/config/signature differs')
    history=[json.loads(line) for line in (output/'history.jsonl').read_text(encoding='utf-8').splitlines()]
    if history!=last['history'] or len(history)!=last['epoch']: raise ValueError('History/last checkpoint differ')
    selected=min(history,key=lambda r:r['val_mse'])
    if best['epoch']!=selected['epoch'] or summary['best_epoch']!=best['epoch'] or summary['best_val_mse']!=selected['val_mse']:
        raise ValueError('Checkpoint selection is not the first minimum validation epoch')
    for metric,value in best['metrics'].items():
        if selected[metric]!=value: raise ValueError('Best-checkpoint metrics do not belong to selected validation epoch')
    for split in ('val','test'):
        for metric in ('mse','mae'):
            name=split+'_'+metric
            if not np.isclose(summary[name],best['metrics'][name],rtol=1e-4,atol=1e-6):
                raise ValueError('Summary evaluation does not correspond to the best validation checkpoint')
    if last['epoch']!=task['config']['num_epoch'] and last['patience_counter']<task['config']['patience']:
        raise ValueError('Run has not completed its budget or early stopping')
    if last.get('scheduler_state_dict','missing') is not None: raise ValueError('Unexpected scheduler')
    if not {'python','numpy','torch','cuda','generator'}<=set(last['rng']): raise ValueError('Incomplete resume RNG')
    if recheck_data:
        ds,_=datasets(task['config'],data,task['ticker'])
        if evidence(ds)!=marker['signature']['evidence']: raise ValueError('Completed source/scaler/windows changed')
    return summary


def selected_checkpoint(last):
    best=last['selected']
    return dict(best,args=last['args'],signature=last['signature'],initialization=last['initialization'],
        initial_generator_state=last['initial_generator_state'],implementation_sha=last['implementation_sha'],
        provenance=last['provenance'],checkpoint_kind='best_full_validation')


def fit(task,data,implementation,resume=False,device='cuda:0'):
    output=Path(task['output']); output.parent.mkdir(parents=True,exist_ok=True)
    if task['config']['run_type']!='synthetic' and torch.device(device).type!='cuda': raise ValueError('Real fits require explicitly available CUDA')
    with queue_lock(output.parent/'task.lock'):
        return _fit(task,Path(data),implementation,resume,torch.device(device))


def _fit(task,data,implementation,resume,device):
    c.verify_base()
    if (Path(task['output'])/'completed.json').exists():
        summary=validate_completed(task,data); print('REUSE',task['id'],flush=True); return summary
    output=Path(task['output']); existed=output.exists() and any(output.iterdir())
    if existed and (not resume or not (output/'last_checkpoint.pt').exists()):
        raise ValueError(f'Incomplete output preserved: {output}; use --resume with a valid last checkpoint or a new --results path')
    output.mkdir(parents=True,exist_ok=True)
    cfg=task['config']; ds,loaders=datasets(cfg,data,task['ticker']); proof=evidence(ds)
    expected=signature(task,proof)
    with execution_device(device):
        model,text,initial=models(cfg,task['seed'],device)
        generator=run._configure_gate_sampling(loaders['train'],task['seed'])
        initial_generator_state=generator.get_state().clone()
        optimizer=torch.optim.Adam(list(model.parameters())+list(text.parameters()),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
        provenance=dict(implementation_sha=implementation,base_sha=c.BASE_SHA,historical_sha=c.HISTORICAL_SHA,
            computation_hashes=c.computation_hashes(),variant=c.read(c.ROOT/'film10/variant.json'),
            package_sha256=os.environ.get('FILM10_PACKAGE_SHA256'),cohort_file=str(c.COHORT),
            cohort_sha256=c.sha256(c.COHORT),model_source=str(Path(FiLM.__file__).resolve()),runner_source=str(Path(run.__file__).resolve()))
        args=dict(cfg,scientific_config=cfg,seed=task['seed'],ticker=task['ticker'],data_path=task['ticker']+'.parquet',
            root_path=str(data),logdir=str(output),code_commit=implementation,protocol=c.PROTOCOL,
            initial_generator_sha256=hashlib.sha256(initial_generator_state.numpy().tobytes()).hexdigest(),
            common_initialization=initial,provenance=provenance,scaler=proof['scaler'],split_policy=proof['split_policy'])
        history=[]; best_score=float('inf'); patience=0; selected=None; first=1; steps=0
        if existed:
            saved=torch.load(output/'last_checkpoint.pt',map_location='cpu',weights_only=False)
            if saved['signature']!=expected: raise ValueError('Resume data/settings/computational code mismatch; original output preserved')
            if saved['initialization']!=initial or not torch.equal(saved['initial_generator_state'],initial_generator_state):
                raise ValueError('Initial model/sampling state changed')
            if saved.get('scheduler_state_dict','missing') is not None: raise ValueError('Unexpected scheduler on resume')
            model.load_state_dict(saved['model_state_dict']); text.load_state_dict(saved['text_model_state_dict'])
            optimizer.load_state_dict(saved['optimizer_state_dict']); restore_rng(saved['rng'],generator)
            args=saved['args']; provenance=saved['provenance']; implementation=saved['implementation_sha']
            history=saved['history']; best_score=saved['best_mse']; patience=saved['patience_counter']
            selected=saved['selected']; first=saved['epoch']+1; steps=saved['optimizer_steps']
            last=saved
            if yaml.safe_load((output/'args.yaml').read_text(encoding='utf-8'))!=args:
                raise ValueError('Resume args.yaml differs from authoritative last checkpoint')
            if (output/'history.jsonl').exists():
                published=[json.loads(line) for line in (output/'history.jsonl').read_text(encoding='utf-8').splitlines()]
                if published!=history[:len(published)]: raise ValueError('Published history is not a prefix of last checkpoint; preserved')
            # Last is authoritative, including a best snapshot; repair a crash between atomic saves.
            atomic_save(output/'best_checkpoint.pt',selected_checkpoint(saved))
        else:
            (output/'args.yaml').write_text(yaml.safe_dump(args,sort_keys=False),encoding='utf-8')
        interface=SimpleNamespace(**cfg)
        for epoch in range(first,cfg['num_epoch']+1):
            if patience>=cfg['patience']: break
            measured={}; losses={}
            for split in ('train','val','test'):
                run.synchronize_device(device); before=time.perf_counter()
                with torch.set_grad_enabled(split=='train'):
                    mse,mae=run._run_epoch(loaders[split],ds[split],model,text,interface,device,
                        optimizer=optimizer if split=='train' else None)
                if not np.isfinite([mse,mae]).all(): raise ValueError('Nonfinite epoch loss')
                run.synchronize_device(device); measured[split+'_seconds']=time.perf_counter()-before
                losses.update({split+'_mse':mse,split+'_mae':mae})
            steps+=len(loaders['train'])
            history.append(dict(epoch=epoch,**losses,**measured,train_batch_order=loaders['train'].fintexts_batch_order,
                optimizer_steps=steps,sampling_policy='independent_train_generator'))
            if losses['val_mse']<best_score:
                best_score=losses['val_mse']; patience=0
                selected=dict(epoch=epoch,metrics=losses,
                    model_state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                    text_model_state_dict={k:v.detach().cpu().clone() for k,v in text.state_dict().items()})
            else: patience+=1
            last=dict(args=args,signature=expected,epoch=epoch,model_state_dict=model.state_dict(),text_model_state_dict=text.state_dict(),
                optimizer_state_dict=optimizer.state_dict(),scheduler_state_dict=None,rng=capture_rng(generator),
                initial_generator_state=initial_generator_state,initialization=initial,history=history,
                best_mse=best_score,patience_counter=patience,selected=selected,optimizer_steps=steps,
                implementation_sha=implementation,provenance=provenance)
            atomic_save(output/'last_checkpoint.pt',last)
            atomic_save(output/'best_checkpoint.pt',selected_checkpoint(last))
            temporary=output/'history.jsonl.tmp'
            temporary.write_text(''.join(json.dumps(row,allow_nan=False)+'\n' for row in history),encoding='utf-8')
            c.replace(temporary,output/'history.jsonl')
            print('EPOCH',task['id'],epoch,'VAL',losses['val_mse'],'BEST',selected['epoch'],'PATIENCE',patience,flush=True)
        from film10.diagnostics import finalize
        temporary=output/'history.jsonl.tmp'
        temporary.write_text(''.join(json.dumps(row,allow_nan=False)+'\n' for row in last['history']),encoding='utf-8')
        c.replace(temporary,output/'history.jsonl')
        return finalize(task,data,ds,model,text,last,device)
