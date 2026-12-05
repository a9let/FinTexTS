"""Sequential, resumable per-branch queue; main 30/270/270 and smoke are separate."""
import collections
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from film10 import common as c
from film10.data import check_preflight
from film10.training import fit,validate_completed
from run_group_memory_queue import queue_lock


def manifest(results,implementation,include_controls=False):
    root=Path(results)/'protocol'; root.mkdir(parents=True,exist_ok=True)
    path=root/('manifest_'+c.series()+('_with_optional_controls' if include_controls else '')+'.json')
    first=c.read(path)['initial_code_commit'] if path.exists() else implementation
    jobs=c.tasks(results,include_controls=include_controls)
    value=dict(protocol=c.PROTOCOL,series=c.series(),initial_code_commit=first,base_sha=c.BASE_SHA,
        model_type='FiLM',tickers=list(c.TICKERS),seeds=list(c.SEEDS),groups=list(c.GROUPS),channels=list(c.CHANNELS),
        windows=list(c.WINDOWS),d_qk=list(c.DIMS),primary=dict(W=20,d_qk=16),d_value=384,num_attention_heads=1,
        sampling_policy='independent_train_generator',settings=c.SETTINGS,computation_hashes=c.computation_hashes(),
        source_audit=c.read(c.ROOT/'film10/source_audit.json'),tasks=jobs,
        main_fits=sum(t['config']['run_type']=='full' for t in jobs),optional_control_fits=sum(t['config']['run_type']=='control' for t in jobs))
    c.pin(path,value)
    c.pin(root/'code_revisions'/(implementation+'.json'),dict(implementation_sha=implementation,
        variant=c.read(c.ROOT/'film10/variant.json'),computation_hashes=c.computation_hashes()))
    return value


def audit(results,data,jobs=None):
    jobs=c.tasks(results) if jobs is None else jobs; rows=[]
    for task in jobs:
        output=Path(task['output']); row=dict(id=task['id'],ticker=task['ticker'],seed=task['seed'],cell=task['cell'])
        if (output/'completed.json').exists():
            try: validate_completed(task,data); row.update(state='reusable',reason='Completed artifacts, settings and data verified')
            except Exception as error: row.update(state='blocked',reason=str(error))
        elif output.exists() and any(output.iterdir()):
            try:
                import torch
                last=torch.load(output/'last_checkpoint.pt',map_location='cpu',weights_only=True)
                from film10.data import datasets,evidence
                from film10.training import signature
                ds,_=datasets(task['config'],data,task['ticker'])
                if last['signature']!=signature(task,evidence(ds)): raise ValueError('Resume settings/data/code differ')
                row.update(state='resumable',reason='Last checkpoint present; exact state restored only by --resume')
            except Exception as error: row.update(state='blocked',reason='Incomplete output preserved: '+str(error))
        else: row.update(state='pending',reason='No previous output')
        rows.append(row)
    value=dict(protocol=c.PROTOCOL,series=c.series(),counts=dict(collections.Counter(r['state'] for r in rows)),tasks=rows)
    root=Path(results)/'protocol'; root.mkdir(parents=True,exist_ok=True)
    c.atomic(root/f'audit_{c.series()}_{time.time_ns()}.json',value)
    print('AUDIT',json.dumps(value['counts']),flush=True)
    return value


def smoke(results,data,implementation,resume,device):
    check_preflight(data,results)
    mode='original_baseline' if c.series()=='baseline' else c.series()
    task=c.task(results,mode,'AAPL',7,20,16,run_type='smoke')
    value=fit(task,data,implementation,resume,device)
    c.atomic(Path(results)/'protocol'/('smoke_'+c.series()+'.json'),
        dict(task=task,signature=value['signature'],best_val_mse=value['best_val_mse'],implementation_sha=implementation))
    print('SMOKE_OK',c.series(),'AAPL seed7 W20/d16 (baseline has no W/d)',flush=True)
    return value


def run_worker(task,data,results,implementation,resume,device,log):
    cmd=[sys.executable,'-u',str(c.ROOT/'run_film10.py'),'fit','--results',str(results),'--data',str(data),
         '--mode',task['config']['mode'],'--ticker',task['ticker'],'--seed',str(task['seed']),
         '--run-type',task['config']['run_type'],'--device',device]
    if task['config']['mode'] in ('gate','head'):
        cmd+=['--price-attention-window',str(task['config']['price_attention_window']),'--d-qk',str(task['config']['d_qk'])]
    if resume: cmd+=['--resume']
    env=dict(os.environ,CODE_COMMIT=implementation,FINTEXTS_COHORT_FILE=str(c.COHORT),
        PYTHONPATH=os.pathsep.join(map(str,(c.ROOT,c.ROOT/'forecasting_task'))),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    Path(log).parent.mkdir(parents=True,exist_ok=True)
    with Path(log).open('a',encoding='utf-8') as stream:
        result=subprocess.run(cmd,cwd=c.ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode:
        tail='\n'.join(Path(log).read_text(encoding='utf-8',errors='replace').splitlines()[-50:])
        raise RuntimeError(f'Task failed ({result.returncode}): {log}\n{tail}')
    return validate_completed(task,data)


def queue(results,data,implementation,resume=False,device='cuda:0',gpu_label='0',include_controls=False):
    results=Path(results); (results/'protocol').mkdir(parents=True,exist_ok=True)
    if not gpu_label or any(ch not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for ch in gpu_label):
        raise ValueError('Use one explicit GPU label/id, not a list')
    with queue_lock(results/'protocol'/('queue_'+c.series()+'.lock')),queue_lock(results/'protocol'/('gpu_'+gpu_label+'.lock')):
        check_preflight(data,results)
        smoke_record=c.read(results/'protocol'/('smoke_'+c.series()+'.json'))
        validate_completed(smoke_record['task'],data)
        jobs=manifest(results,implementation,include_controls)['tasks']
        observed=[]; complete=0; reused=0
        for task in jobs:
            if (Path(task['output'])/'completed.json').exists():
                validate_completed(task,data); complete+=1; reused+=1
                print('REUSE',task['id'],f'completed={complete}/{len(jobs)}',flush=True); continue
            print('START',task['id'],flush=True)
            c.atomic(results/'protocol'/('progress_'+c.series()+'.json'),dict(task=task,completed=complete,total=len(jobs),pid=os.getpid()))
            before=time.perf_counter(); log=Path(task['output']).parent/'train.log'
            try: summary=run_worker(task,data,results,implementation,resume,device,log)
            except Exception as error:
                c.atomic(results/'protocol'/('failure_'+c.series()+'.json'),dict(task=task,error=str(error),log=str(log))); raise
            elapsed=time.perf_counter()-before; observed.append(elapsed); complete+=1
            remaining=len(jobs)-complete; eta=sum(observed)/len(observed)*remaining
            print('OK',task['id'],f'completed={complete}/{len(jobs)} wall_seconds={elapsed:.1f} ETA_seconds={eta:.1f}',flush=True)
            c.atomic(results/'protocol'/('progress_'+c.series()+'.json'),dict(task=None,completed=complete,total=len(jobs),
                reused=reused,mean_observed_seconds=sum(observed)/len(observed),eta_seconds=eta,
                last_output_bytes=sum(p.stat().st_size for p in Path(task['output']).rglob('*') if p.is_file()),pid=os.getpid()))
        print(f'ALL {len(jobs)} {c.series().upper()} RUNS COMPLETED',flush=True)


def status(results):
    jobs=c.tasks(results,'all'); counts=collections.Counter(); by_series={}
    for task in jobs:
        output=Path(task['output'])
        state='completed_marker' if (output/'completed.json').is_file() else 'last_checkpoint' if (output/'last_checkpoint.pt').is_file() else 'pending'
        counts[state]+=1
        by_series.setdefault(task['series'],collections.Counter())[state]+=1
    value=dict(total=len(jobs),counts=dict(counts),series={k:dict(v) for k,v in by_series.items()},
               note='Fast status uses atomic completion markers; audit/report verify artifact checksums')
    print(json.dumps(value,indent=2)); return value
