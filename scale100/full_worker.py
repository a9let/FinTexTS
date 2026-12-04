"""Runs in the separately preserved full-validation source tree, never the Q1 runner."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from scale100 import common as c
import mean_uniform_audit as audit
from mean_uniform_windows import load_windows
from forecasting_task import run
from forecasting_task.models.GroupText import build_text_model
from forecasting_task.gate_diagnostics import window_dates
from forecasting_task.data_provider.context_novelty import gate_batch_inputs


def inventory(request):
    """Original full datasets only: no quarter assignments or expert cache."""
    from forecasting_task.data_provider.context_novelty import get_context_novelty_dataloader
    from forecasting_task.window_evidence import window_evidence,SPLIT_POLICY
    from forecasting_task.experiment_evidence import source_data_evidence
    def datasets(ticker,window):
        return {flag:get_context_novelty_dataloader(batch_size=32,seq_len=64,label_len=16,pred_len=3,
            flag=flag,used_col_prefixes=list(c.GROUPS),root_path=request['data'],data_path=ticker+'.parquet',
            include_calendar_days=True,extended_text_window=window if window>64 else None)[0]
            for flag in ('train','val','test')}
    def proof(ds):
        return dict(split_policy=SPLIT_POLICY,windows={k:window_evidence(v) for k,v in ds.items()},
            source=source_data_evidence(ds),
            scaler={k:getattr(ds['train'].scaler,k+'_').tolist() for k in ('mean','scale','var')})
    result={}
    for ticker in request['names']:
        ds=datasets(ticker,40); reference=proof(ds); extended=datasets(ticker,80)
        if proof(extended)!=reference: raise ValueError('W80 changed original price windows, dates, scaler or targets')
        if not len(ds['train'])//32: raise ValueError('No original full TRAIN batch')
        result[ticker]=dict(evidence=reference,extended_text_evidence={s:d.extended_text_evidence() for s,d in extended.items()},
                            train_batches=len(ds['train'])//32)
    return result


def inspect(output,config,data,sha,ticker,seed,cache,epochs=50,historical=False):
    """Existing strict audit; recover absent diagnostic exports only with persisted evidence."""
    grid=audit.original
    import group_gate_audit
    previous=grid.EPOCH_LIMIT; previous_gate=group_gate_audit.EPOCH_LIMIT
    grid.EPOCH_LIMIT=epochs; group_gate_audit.EPOCH_LIMIT=epochs
    try:
        result=grid.checked_run(output.parent,config,data,sha,ticker,seed,cache,historical=historical)
        c.model_contract(result[1]['args'])
        return result,False
    except grid.AUDIT_ERRORS:
        # A missing CSV/IO can be regenerated; a changed present artifact cannot.
        missing=[name for name in grid.shared.ARTIFACTS if not (output/name).is_file()]
        if not missing or set(missing)-{'test_io.pt','validation_group_diagnostics.csv','validation_text_dates.csv','validation_prediction_components.csv'}:
            raise
        marker=c.read(output.parent/'completed.json')
        expected=grid.shared.expected_config(grid.MODE,ticker,seed,epochs,sha,data,config)
        if marker['config']!=expected: raise ValueError('Historical completion settings differ')
        for name,digest in marker['artifact_sha256'].items():
            if (output/name).exists() and c.sha256(output/name)!=digest:
                raise ValueError('Present source artifact digest mismatch: '+name)
        saved=torch.load(output/'best_checkpoint.pt',map_location='cpu',weights_only=True)
        args=saved['args']; summary=c.read(output/'summary.json')
        c.model_contract(args)
        if yaml.safe_load((output/'args.yaml').read_text(encoding='utf-8'))!=args:
            raise ValueError('args.yaml/checkpoint differ')
        for key,value in {**grid.shared.SETTINGS,**config,'seed':seed,'code_commit':sha,'num_epoch':epochs}.items():
            if args.get(key)!=value: raise ValueError('Recovered source configuration differs: '+key)
        if args.get('selection_protocol','original')!='original': raise ValueError('Q1 is not a full-validation control')
        metadata=grid.prior.load_metadata(grid.prior.Run(grid.MODE,ticker,seed,output))
        _,_,scaler,split=metadata
        datasets=cache.get(ticker,args)
        for ds in datasets.values(): grid.prior.check_scalers(grid.prior.dataset_scaler(ds),scaler,str(output))
        from forecasting_task.window_evidence import window_evidence
        evidence={s:window_evidence(datasets[s]) for s in ('val','test')}
        if any(source.get('window_evidence')!=evidence for source in (args,summary,saved)):
            raise ValueError('Missing or contradictory persisted window/target/date fingerprints')
        if args.get('extended_text_evidence') and args['extended_text_evidence']!={s:ds.extended_text_evidence() for s,ds in datasets.items()}:
            raise ValueError('Extended text source differs')
        metadata=dict(args=args,scaler=scaler,split=split,evidence=evidence,datasets=datasets)
        proof,absent=grid.provenance(output,metadata)
        if absent: raise ValueError('Missing source provenance: '+str(absent))
        orders,state=grid.replay_orders(len(datasets['train']),32,seed,summary['epochs_completed'],summary['best_epoch'])
        if orders!=proof['orders'] or not torch.equal(state,saved['train_generator_state']):
            raise ValueError('TRAIN order evidence differs')
        if summary['epochs_completed']!=epochs and summary['epochs_completed']-summary['best_epoch']!=10:
            raise ValueError('Training completion/early stopping differs')
        proof.update(initialization=grid.check_initialization(args,saved,historical,datasets['val']),
                     checkpoint_sha256=c.sha256(output/'best_checkpoint.pt'))
        return (dict(output=str(output)),metadata,proof),True
    finally:
        grid.EPOCH_LIMIT=previous; group_gate_audit.EPOCH_LIMIT=previous_gate


@torch.no_grad()
def replay(inspected,path):
    row,metadata,proof=inspected; output=Path(row['output'])
    checkpoint=torch.load(output/'best_checkpoint.pt',map_location='cpu',weights_only=True)
    from scale100.predictions import cached
    existing=cached(path,proof['checkpoint_sha256'],metadata['evidence'],('val','test')) if path else None
    if existing is not None: return existing
    args=SimpleNamespace(**metadata['args'])
    result={}
    with audit.original.execution_device(torch.device('cpu')),torch.random.fork_rng(devices=[]):
        film=audit.original.film_module.Model(args).eval()
        text=build_text_model(args.text_model_config,args.group_weight_mode).eval()
        film.load_state_dict(checkpoint['model_state_dict'],strict=True); text.load_state_dict(checkpoint['text_model_state_dict'],strict=True)
        for split in ('val','test'):
            values={key:[] for key in ('inputs','predictions','targets','components','group_weights','masks')}
            ds=metadata['datasets'][split]
            for batch in DataLoader(ds,batch_size=32,shuffle=False):
                x,e,xm,ym,decoder,y=run._prepare_batch(batch,torch.device('cpu'),3,16)
                film_out=film(x,xm,decoder,ym)
                features=gate_batch_inputs(batch[6],e,torch.device('cpu'),use_window=True)
                forecast,detail=text(film_out,x[:,-1],e[:,-1],price_window=x,return_details=True,**features)
                components=torch.cat((.9*film_out[:,None],(.1*x[:,-1:].expand(-1,3,-1))[:,None],
                    detail['contributions'][...,None].expand(-1,-1,-1,4)),1)
                torch.testing.assert_close(components.sum(1),forecast,rtol=1e-5,atol=1e-6)
                for key,value in (('inputs',x),('predictions',forecast),('targets',y),('components',components),
                                  ('group_weights',detail['weights']),('masks',detail['present'])): values[key].append(value)
            payload={key:torch.cat(value) for key,value in values.items()}
            payload.update(window_dates(ds))
            error=(payload['predictions']-payload['targets']).double()
            for key,actual in (('mse',error.square().mean().item()),('mae',error.abs().mean().item())):
                reference=checkpoint['metrics'][split+'_'+key]
                if not np.isclose(actual,reference,rtol=1e-4,atol=1e-6):
                    raise ValueError(f'{output}: replay {split}_{key} {actual} != {reference}')
            result[split]=payload
    result['source']=dict(output=str(output),source_sha=args.code_commit,checkpoint_sha256=proof['checkpoint_sha256'],
                          initialization=proof['initialization'],window_evidence=metadata['evidence'])
    if path:
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
        temporary=path.with_suffix('.tmp'); torch.save(result,temporary); temporary.replace(path)
    return result


def audit_tasks(request):
    grid=audit.original; roots=SimpleNamespace(**{key:Path(value) for key,value in request['roots'].items()})
    roots.data=Path(request['data']); cache=grid.prior.ReplayCache(roots.data)
    index,verification=audit.read_index(roots.analysis_root)
    records=[]
    for task in request['tasks']:
        row=dict(task,state='needs_fit',reason='No compatible completed source found',source_output=None)
        current=Path(task['output']); source=None; historical=False; recovered=False
        try:
            if (current/'best_checkpoint.pt').exists() or current.exists():
                if not (current.parent/'completed.json').exists():
                    row.update(reason='Incomplete full attempt preserved; explicit resume starts another preserved attempt')
                    records.append(row); continue
                source=current; sha=request['implementation_sha']; config=task['config']
            elif task['kind']=='uniform':
                source=roots.uniform_root/'full'/task['cell']/task['ticker']/f'seed{task["seed"]}'/'output'
                if not source.exists(): records.append(row); continue
                sha=(roots.uniform_root/'code_commit.txt').read_text().strip(); config=task['config']
            else:
                try: source=audit.resolve_control(roots,task['config']['text_window'],task['config']['price_gate_lags'],task['ticker'],task['seed'],index)
                except (ValueError,KeyError) as error:
                    row['reason']='Historical resolver: '+str(error); records.append(row); continue
                if not source.exists(): records.append(row); continue
                saved=torch.load(source/'best_checkpoint.pt',map_location='cpu',weights_only=True)
                historical=saved['args'].get('text_family')=='xtime_group'
                config=grid.NORMAL if historical else task['config']
                sha=(grid.BASE_COMMIT if historical else
                    (roots.price_root if task['config']['text_window']<=40 else roots.extension_root).joinpath('code_commit.txt').read_text().strip())
                if historical and (task['config']['text_window']!=20 or task['config']['price_gate_lags']!=[1,5]):
                    raise ValueError('Normal-only source is valid solely for mean20/[1,5]')
            inspected,recovered=inspect(source,config,roots.data,sha,task['ticker'],task['seed'],cache)
            if sha not in (*c.SOURCE_SHAS.values(),audit.BASE_SHA,grid.BASE_COMMIT,
                            'e8a1e295eb299483564ed40491e9223241fa0dc6',request['implementation_sha']):
                raise ValueError('Unrecognized original full mean source SHA')
            if task['kind']!='uniform': audit.initialized_uniform(inspected,task['config']['text_window'])
            # Always replay checked checkpoint, preferring it to any new fitting.
            replay_path=Path(request['output'])/'predictions'/(task['id'].replace('/','__')+'.pt')
            replay(inspected,replay_path)
            row.update(state='reusable',reason='Persisted data/windows/scaler/initialization/TRAIN order and full-val selection verified; eval replay matches metrics',
                source_output=str(source),source_sha=sha,checkpoint_sha256=c.sha256(source/'best_checkpoint.pt'),
                predictions=str(replay_path),predictions_sha256=c.sha256(replay_path),recovered_diagnostics=recovered,
                source_artifacts={name:c.sha256(source/name) for name in ('best_checkpoint.pt','args.yaml','summary.json','history.jsonl')})
        except grid.AUDIT_ERRORS as error:
            row.update(state='blocked' if source==current else 'needs_fit',reason=f'Source rejected: {type(error).__name__}: {error}',
                       source_output=str(source) if source else None)
        records.append(row)
        if row['state']!='needs_fit' or row['source_output']:
            print(f'AUDIT {task["id"]} {row["state"]}: {row["reason"]}',flush=True)
    return records


def train(request):
    from run_group_memory_queue import execute
    if not torch.cuda.is_available(): raise ValueError('CUDA unavailable')
    torch.empty(1,device='cuda')
    task=request['task']; destination=Path(task['output']).parent
    # Original full runner has no mid-epoch resume. Every attempt is retained.
    if destination.exists() and not (destination/'completed.json').exists():
        if not request.get('resume'): raise ValueError('Incomplete full run requires --resume (fresh preserved attempt)')
        i=1
        while destination.with_name(destination.name+f'.interrupted-{i}').exists(): i+=1
        destination.rename(destination.with_name(destination.name+f'.interrupted-{i}'))
    marker=execute(c.FULL_CODE,Path(request['data']),request['implementation_sha'],destination,task['config'],task['ticker'],
                   task['seed'],request.get('epochs',50),['--save_window_io'],None)
    cache=audit.original.prior.ReplayCache(Path(request['data']))
    inspected,_=inspect(Path(task['output']),task['config'],Path(request['data']),request['implementation_sha'],
                        task['ticker'],task['seed'],cache,request.get('epochs',50))
    path=Path(request['output'])/'predictions'/(task['id'].replace('/','__')+'.pt')
    replay(inspected,path)
    return dict(task,state='reusable',reason='New fit verified',source_output=task['output'],
                source_sha=request['implementation_sha'],checkpoint_sha256=c.sha256(Path(task['output'])/'best_checkpoint.pt'),
                predictions=str(path),predictions_sha256=c.sha256(path),wall_seconds=marker['wall_seconds'],
                source_artifacts={name:c.sha256(Path(task['output'])/name) for name in ('best_checkpoint.pt','args.yaml','summary.json','history.jsonl')})


if __name__=='__main__':
    request=c.read(sys.argv[1])
    result={'inventory':inventory,'audit':audit_tasks,'train':train}[request['action']](request)
    c.atomic(sys.argv[2],result)
