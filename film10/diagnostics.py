"""Best-checkpoint replay, signed components and isolated Query perturbations."""
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from film10 import common as c
from film10.data import dates
from forecasting_task import run
from forecasting_task.data_provider.context_novelty import gate_batch_inputs

COMPONENTS=('price','anchor','joint',*c.GROUPS)


def write_csv(path,rows,fields=None):
    keys=fields or list(dict.fromkeys(k for row in rows for k in row)) or ['status','reason']
    with Path(path).open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=keys); writer.writeheader(); writer.writerows(rows)


@torch.no_grad()
def collect(ds,model,text,cfg,device):
    model.eval(); text.eval(); chunks={}; attention={}; groups=[]
    offset=0
    for batch in DataLoader(ds,batch_size=32,shuffle=False,num_workers=0,drop_last=False):
        x,e,xm,ym,decoder,y=run._prepare_batch(batch,device,3,16)
        price=model(x,xm,decoder,ym)
        metadata=gate_batch_inputs(batch[6],e,device,use_window=False)
        prediction,detail=text(price,x[:,-1],e[:,-1],price_window=x,return_details=True,**metadata)
        torch.testing.assert_close(detail['components'].sum(1),prediction,rtol=1e-5,atol=1e-6)
        for key,value in dict(inputs=x,outputs=prediction,ground_truths=y,components=detail['components'],
                               embeddings=e[:,-1],present=detail['present'],weights=detail['weights'],heads=detail['heads']).items():
            chunks.setdefault(key,[]).append(value.detach().cpu())
        for key in ('A_price','Z'):
            if key in detail: attention.setdefault(key,[]).append(detail[key].cpu())
        # Transfer once per batch; avoid thousands of individual GPU scalar synchronizations.
        cpu_detail={k:v.detach().cpu() for k,v in detail.items() if torch.is_tensor(v)}
        for i in range(len(x)):
            index=offset+i
            if cfg['mode']=='original_baseline':
                for h in range(3):
                    groups.append(dict(window_index=index,input_end_date=ds.window_end_date(index),group='joint',horizon=h+1,
                        present=bool(cpu_detail['baseline_present'][i]),coefficient=.1,
                        contribution=float(cpu_detail['components'][i,2,h,0])))
            else:
                for g,name in enumerate(c.GROUPS):
                    for h in range(3):
                        groups.append(dict(window_index=index,input_end_date=ds.window_end_date(index),group=name,horizon=h+1,
                            present=bool(cpu_detail['present'][i,g]),group_weight=float(cpu_detail['weights'][i,g]),
                            head_output=float(cpu_detail['heads'][i,g,h]),contribution=float(cpu_detail['group_contributions'][i,g,h])))
        offset+=len(x)
    value={key:torch.cat(parts) for key,parts in chunks.items()}
    value.update(dates(ds),component_names=list(COMPONENTS))
    error=(value['outputs']-value['ground_truths']).double()
    value['metrics']=dict(mse=error.square().mean().item(),mae=error.abs().mean().item(),
        horizon_mse=error.square().mean((0,2)).tolist(),horizon_mae=error.abs().mean((0,2)).tolist(),elements=error.numel())
    arrays={k:torch.cat(parts).numpy() for k,parts in attention.items()}
    arrays.update(present=value['present'].numpy(),group_weights=value['weights'].numpy(),
        signed_group_contributions=value['components'][:,3:].numpy(),components=value['components'].numpy(),
        component_names=np.asarray(COMPONENTS),input_end_dates=np.asarray(value['input_end_dates']),target_dates=np.asarray(value['target_dates']))
    if cfg['mode'] in ('gate','head'):
        w=cfg['price_attention_window']
        arrays.update(head_outputs=value['heads'].numpy(),price_dates=np.asarray([[str(d) for d in ds.row_dates[i+64-w:i+64]] for i in range(len(ds))]),
                      ages=np.linspace(1,0,w,dtype=np.float32),last_text_dates=np.asarray(value['input_end_dates']))
    return value,arrays,groups


@torch.no_grad()
def query_sensitivity(ds,model,text,cfg,device,reference):
    if cfg['mode'] not in ('gate','head'): return [dict(status='not_applicable',reason='No Query path in this model')]
    model.eval(); text.eval(); rows=[]; offset=0
    queries=reference['embeddings'].roll(1,dims=0)
    for batch in DataLoader(ds,batch_size=32,shuffle=False,num_workers=0):
        x,e,xm,ym,decoder,y=run._prepare_batch(batch,device,3,16)
        price=model(x,xm,decoder,ym)
        perturbed,detail=text(price,x[:,-1],e[:,-1],price_window=x,return_details=True,
                             query_embeddings=queries[offset:offset+len(x)].to(device))
        for i in range(len(x)):
            original=reference['outputs'][offset+i].to(device)
            rows.append(dict(window_index=offset+i,input_end_date=ds.window_end_date(offset+i),
                perturbation='Query_only_cyclic_permutation_across_validation_windows',original_head_inputs_preserved=cfg['mode']=='gate',
                original_mse=float((original-y[i]).square().mean()),query_permuted_mse=float((perturbed[i]-y[i]).square().mean()),
                output_l1=float((perturbed[i]-original).abs().sum()),
                group_weights_l1=float((detail['weights'][i]-reference['weights'][offset+i].to(device)).abs().sum())))
        offset+=len(x)
    return rows


def finalize(task,data,ds,model,text,last,device):
    from film10.training import atomic_save,selected_checkpoint
    before=time.perf_counter(); output=Path(task['output']); best=last['selected']
    model.load_state_dict(best['model_state_dict']); text.load_state_dict(best['text_model_state_dict'])
    model.eval(); text.eval(); results={}; metrics={}; group_rows=[]
    for split,name in (('val','validation'),('test','test')):
        value,arrays,table=collect(ds[split],model,text,task['config'],device)
        for metric in ('mse','mae'):
            expected=best['metrics'][split+'_'+metric]
            if not np.isclose(value['metrics'][metric],expected,rtol=1e-4,atol=1e-6):
                raise ValueError(f'{output}: selected {split} {metric} replay differs: {value["metrics"][metric]} / {expected}')
        atomic_save(output/(name+'_io.pt'),value)
        temporary=output/(name+'_attention.npz.tmp')
        with temporary.open('wb') as stream: np.savez_compressed(stream,**arrays)
        c.replace(temporary,output/(name+'_attention.npz'))
        results[split]=value; metrics[split]=value['metrics']
        if split=='val': group_rows=table
    write_csv(output/'validation_group_diagnostics.csv',group_rows)
    write_csv(output/'query_sensitivity.csv',query_sensitivity(ds['val'],model,text,task['config'],device,results['val']))
    epochs=last['history']; seconds=sum(sum(r[k] for k in ('train_seconds','val_seconds','test_seconds')) for r in epochs)
    summary=dict(task=task,signature=last['signature'],args=last['args'],provenance=last['provenance'],
        initialization=last['initialization'],sampling_policy='independent_train_generator',
        initial_generator_sha256=last['args']['initial_generator_sha256'],optimizer='Adam',scheduler=None,
        optimizer_steps=last['optimizer_steps'],best_epoch=best['epoch'],epochs_completed=last['epoch'],
        best_val_mse=best['metrics']['val_mse'],val_mse=metrics['val']['mse'],val_mae=metrics['val']['mae'],
        test_mse=metrics['test']['mse'],test_mae=metrics['test']['mae'],horizon_metrics=metrics,
        stop_reason='early_stopping' if last['patience_counter']>=task['config']['patience'] else 'epoch_budget',
        final_patience_counter=last['patience_counter'],epoch_seconds=seconds,diagnostics_seconds=time.perf_counter()-before,
        best_checkpoint=str(output/'best_checkpoint.pt'),last_checkpoint=str(output/'last_checkpoint.pt'),
        text_parameters=last['initialization']['text_parameters'],film_parameters=last['initialization']['film_parameters'],
        fixed_alpha=.1,group_weight_mode='fixed_uniform' if task['config']['mode']=='head' else
            'news_price_attention' if task['config']['mode']=='gate' else task['config']['mode'],
        test_previously_inspected=True,selection='first strictly minimal full validation 2022 MSE',
        test_used_for_selection=False)
    c.atomic(output/'summary.json',summary)
    required=('args.yaml','history.jsonl','best_checkpoint.pt','last_checkpoint.pt','summary.json','validation_io.pt','test_io.pt',
              'validation_attention.npz','test_attention.npz','validation_group_diagnostics.csv','query_sensitivity.csv')
    c.atomic(output/'completed.json',dict(task_id=task['id'],signature=last['signature'],
        artifacts={name:c.sha256(output/name) for name in required}))
    return summary
