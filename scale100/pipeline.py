"""Server stages, audited reuse ledger, completion checks, resume and progress."""
import argparse
import collections
import contextlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

from scale100 import common as c


@contextlib.contextmanager
def lock(path):
    with path.open('a+b') as handle:
        if os.name=='nt':
            import msvcrt
            handle.seek(0); msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def request(args,**kw):
    return dict(data=str(args.data),output=str(args.output),cohort_file=str(args.cohort),names=args.names,
                implementation_sha=args.sha,roots=c.old_roots(args.legacy_runs),resume=args.resume,**kw)


def planned(args):
    return c.tasks(args.output,args.names,getattr(args,'scope','all'))


def state_path(args,task):
    return args.output/'state'/(task['id'].replace('/','__')+'.json')


def rows(args):
    value={r['id']:r for r in c.read(args.output/'audit.json')['tasks']} if (args.output/'audit.json').exists() else {}
    for path in (args.output/'state').glob('*.json'):
        row=c.read(path); value[row['id']]=row
    return value


def confirmed(row):
    if row.get('state')!='reusable': return False
    for name,digest in row.get('source_artifacts',{}).items():
        if c.sha256(Path(row['source_output'])/name)!=digest: raise ValueError('Selected checkpoint/source changed: '+row['id'])
    if 'predictions' in row and c.sha256(row['predictions'])!=row['predictions_sha256']:
        raise ValueError('Replayed predictions changed: '+row['id'])
    for name,digest in row.get('artifacts',{}).items():
        if c.sha256(Path(row['output'])/name)!=digest: raise ValueError('Router artifact changed: '+row['id'])
    return True


def counts(args):
    states=rows(args); total=len(planned(args))
    tally=collections.Counter(r['state'] for r in states.values())
    reused=sum(r.get('state')=='reusable' and r.get('source_output')!=r.get('output') for r in states.values() if r['series']!='router')
    done=tally['reusable']-reused
    return dict(total=total,done=done,reused=reused,failed=tally['failed'],blocked=tally['blocked'],
                pending=total-tally['reusable'],tickers=len(args.names),
                current=c.read(args.output/'progress.json') if (args.output/'progress.json').exists() else None)


def ensure_inventory(args):
    path=args.output/'inventory.json'
    if not path.exists(): raise ValueError('Run inventory before this stage')
    inventory=c.read(path)
    if inventory['status']!='full' or inventory['cohort_sha256']!=c.sha256(args.cohort): raise ValueError('Inventory/cohort unconfirmed')
    for row in inventory['records']:
        if c.sha256(args.data/(row['ticker']+'.parquet'))!=row['parquet_sha256']: raise ValueError('Prepared data changed: '+row['ticker'])
    return inventory


def audit(args):
    ensure_inventory(args)
    for old in rows(args).values():
        if old.get('state')=='reusable': confirmed(old)
    jobs=planned(args); records=[]
    for full,module in ((True,'scale100.full_worker'),(False,'scale100.q1_worker')):
        selected=[t for t in jobs if (t['series']=='full' and t['kind']!='baseline')==full
                  and (t['series']!='router') and (full or t['series']=='q1' or t['kind']=='baseline')]
        log=args.output/'logs'/('audit_full.log' if full else 'audit_full_baseline.log' if getattr(args,'scope','all')=='full' else 'audit_q1.log')
        try:
            records+=c.worker(module,request(args,action='audit',tasks=selected),full=full,log=log)
        except Exception as error:
            records.extend(dict(t,state='blocked',reason=f'Batch audit failed; inspect {log}: {error}',source_output=None) for t in selected)
    for task in jobs:
        if task['series']=='router':
            records.append(dict(task,state='needs_fit',reason='100-stock router must be trained on the verified 100-stock cache'))
    if {r['id'] for r in records}!={r['id'] for r in jobs} or len(records)!=len(jobs):
        raise ValueError('Audit task coverage is incomplete or duplicated')
    value=dict(implementation_sha=args.sha,cohort_sha256=c.sha256(args.cohort),tasks=records,
               discovered_roots={k:dict(path=v,exists=Path(v).exists()) for k,v in c.old_roots(args.legacy_runs).items()})
    archive=args.output/'audits'/f'audit_{time.time_ns()}.json'; c.atomic(archive,value); c.atomic(args.output/'audit.json',value)
    tally=collections.Counter(r['state'] for r in records)
    print('AUDIT',json.dumps(dict(tally),sort_keys=True),'total=',len(records),flush=True)
    if tally['blocked']: raise ValueError('Blocked current artifacts; inspect audit.json; no hidden retraining')
    return value


def train(args,series):
    ensure_inventory(args)
    if not (args.output/'smoke/completed.json').exists(): raise ValueError('Successful smoke is required before main training')
    smoke=c.read(args.output/'smoke/completed.json')
    if smoke['implementation_sha']!=args.sha or smoke['inventory_sha256']!=c.sha256(args.output/'inventory.json'):
        raise ValueError('Smoke was run for different code or data')
    state=rows(args); started=time.monotonic(); elapsed=[]
    jobs=[t for t in planned(args) if t['series']==series]
    for task in jobs:
        if getattr(args,'scope','all')=='full' and task['kind']!='mean': price15_report(args,state)
        old=state.get(task['id'])
        if old is None: raise ValueError('Run audit before training')
        if confirmed(old): continue
        if old['state']=='blocked': raise ValueError('Blocked task: '+old['reason'])
        c.atomic(args.output/'progress.json',dict(stage='train-'+series,task=task['id'],pid=os.getpid(),started_unix=time.time(),
                 elapsed_seconds=time.monotonic()-started,completed=sum(r['state']=='reusable' for r in state.values())))
        print('START',task['id'],flush=True)
        before=time.monotonic()
        try:
            result=c.worker('scale100.full_worker' if series=='full' and task['kind']!='baseline' else 'scale100.q1_worker',
                request(args,action='train',task=task),full=series=='full' and task['kind']!='baseline',
                log=args.output/'logs'/(task['id'].replace('/','__')+'.log'))
            elapsed.append(time.monotonic()-before)
            result['actual_wall_seconds']=elapsed[-1]
            c.atomic(state_path(args,task),result); state[task['id']]=result
        except Exception as error:
            c.atomic(state_path(args,task),dict(task,state='failed',reason=str(error)))
            raise
        remaining=sum(not (t['id'] in state and state[t['id']]['state']=='reusable') for t in jobs)
        print('OK',task['id'],f'wall_seconds={elapsed[-1]:.1f} pending_series={remaining} ETA_seconds={sum(elapsed)/len(elapsed)*remaining:.1f}',flush=True)
        print('STATUS',json.dumps(counts(args),sort_keys=True),flush=True)


def price15_report(args,state):
    """Mandatory barrier after all price fits, also when they were reused on resume."""
    if getattr(args,'_price15_reported',False): return
    jobs=[t for t in planned(args) if t['kind']=='mean']
    if not all(t['id'] in state and confirmed(state[t['id']]) for t in jobs):
        raise ValueError('Price15 report barrier reached before all price means are verified')
    from scale100.full_reports import complete
    complete(args,state,price_only=True)
    args._price15_reported=True


def smoke(args):
    inventory=ensure_inventory(args); root=args.output/'smoke'
    signature=dict(implementation_sha=args.sha,inventory_sha256=c.sha256(args.output/'inventory.json'))
    if (root/'completed.json').exists():
        saved=c.read(root/'completed.json')
        if any(saved[k]!=v for k,v in signature.items()): raise ValueError('Smoke code/data changed')
        if c.sha256(root/'records.json')!=saved['records_sha256']: raise ValueError('Smoke records changed')
        for row in c.read(root/'records.json'): confirmed(row)
        for name,digest in saved.get('router_artifacts',{}).items():
            if c.sha256(root/name)!=digest: raise ValueError('Smoke router artifacts changed')
        print('SMOKE_OK already verified'); return
    root.mkdir(exist_ok=True)
    small=c.read(args.cohort); small.update(tickers=['NVDA'],kind='smoke',seeds=[7])
    cohort_file=root/'cohort.json'; c.pin(cohort_file,small)
    jobs=[t for t in c.tasks(root,['NVDA'],getattr(args,'scope','all')) if t.get('seed')==7 and (t['series']=='q1' or
        t['series']=='full' and t['cell'] in ('mean80_l1-5','mean80_uniform','original_baseline'))]
    records=[]; start=time.monotonic()
    for task in jobs:
        req=request(args,action='train',task=task,epochs=1); req.update(output=str(root),cohort_file=str(cohort_file),names=['NVDA'],resume=True)
        result=c.worker('scale100.full_worker' if task['series']=='full' and task['kind']!='baseline' else 'scale100.q1_worker',req,
            full=task['series']=='full' and task['kind']!='baseline',log=root/'logs'/(task['id'].replace('/','__')+'.log'))
        records.append(result)
        print('SMOKE',task['id'],'OK',flush=True)
    if getattr(args,'scope','all')=='full':
        c.pin(root/'records.json',records)
        c.pin(root/'completed.json',dict(signature,records_sha256=c.sha256(root/'records.json'),router_artifacts={}))
        seconds=time.monotonic()-start
        pending=sum(r['state']!='reusable' for r in rows(args).values())
        estimate=dict(scope='full',smoke_model_fits=len(jobs),router_fits=0,needs_full_fits=pending,
            smoke_seconds=seconds,remaining_seconds_rough_50_epochs=pending*50*seconds/len(jobs),
            note='Rough one-epoch extrapolation, not a measured 50-epoch pilot; no Q1 or expert cache')
        c.atomic(root/'estimate.json',estimate)
        print('SMOKE_OK full mean80 uniform original_baseline; no Q1/cache/router',flush=True)
        print('ESTIMATE',json.dumps(estimate),flush=True)
        return
    original=next(r for r in inventory['records'] if r['ticker']=='NVDA')
    c.pin(root/'inventory.json',dict(records=[original]))
    req=request(args,action='cache',records=records,seeds=[7]); req.update(output=str(root),cohort_file=str(cohort_file),names=['NVDA'])
    c.worker('scale100.router_ops',req,log=root/'logs/cache.log')
    for task in [r for r in c.tasks(root,['NVDA']) if r['series']=='router' and r['seed']==7]:
        task['config']=dict(task['config'],updates=2 if task['kind']=='A' else 3,patience=2 if task['kind']=='A' else 3)
        req=request(args,action='fit',task=task); req.update(output=str(root),cohort_file=str(cohort_file),names=['NVDA'],resume=True)
        c.worker('scale100.router_ops',req,log=root/'logs'/(task['id'].replace('/','__')+'.log'))
    c.pin(root/'records.json',records)
    c.pin(root/'completed.json',dict(signature,records_sha256=c.sha256(root/'records.json'),
        router_artifacts={str(p.relative_to(root)):c.sha256(p) for p in (root/'router').rglob('*') if p.is_file()}))
    sizes=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    full=sum(r.get('wall_seconds',0) for r in records if r['series']=='full')/3
    q1=sum(r.get('wall_seconds',0) for r in records if r['series']=='q1')/16
    pending=rows(args)
    full_count=sum(r['series']=='full' and r['state']!='reusable' for r in pending.values())
    q1_count=sum(r['series']=='q1' and r['state']!='reusable' for r in pending.values())
    estimate=dict(smoke_seconds=time.monotonic()-start,smoke_bytes=sizes,
        time_estimate_note='Rough cold-start wall-time bounds from one-epoch smoke; not a measured 50-epoch pilot',
        full_one_epoch_wall_seconds=full,q1_one_epoch_wall_seconds=q1,
        needs_full_fits=full_count,needs_q1_fits=q1_count,router_fits=18,
        remaining_model_seconds_rough_50_epochs=full_count*50*full+q1_count*50*q1,
        remaining_disk_rough_bytes=(full_count+q1_count)*sizes/19,free_output_bytes=shutil.disk_usage(args.output).free,
        router_time_estimate='Not extrapolated from tiny smoke: full-cohort chunk count and 200/1000 steps must be measured by first real fits')
    c.atomic(root/'estimate.json',estimate)
    print('SMOKE_OK full_W80 uniform original_baseline Q1_15_experts Q1_baseline cache A_C_routers CUDA',flush=True)
    print('ESTIMATE',json.dumps(estimate),flush=True)


def cache(args):
    ensure_inventory(args)
    state=rows(args)
    selected=[r for r in state.values() if r['series']=='q1']
    for row in selected: confirmed(row)
    return c.worker('scale100.router_ops',request(args,action='cache',records=selected),log=args.output/'logs/cache.log')


def routers(args):
    ensure_inventory(args)
    planned=[t for t in c.tasks(args.output,args.names) if t['series']=='router']
    known=rows(args); observed=[]
    for task in planned:
        c.atomic(args.output/'progress.json',dict(stage='train-router',task=task['id'],pid=os.getpid(),started_unix=time.time()))
        print('START',task['id'],flush=True)
        was_completed=(Path(task['output'])/'completed.json').exists()
        previous=known.get(task['id'],{}); accumulated=previous.get('fit_wall_seconds') or 0.
        before=time.monotonic()
        try:
            result=c.worker('scale100.router_ops',request(args,action='fit',task=task),log=args.output/'logs'/(task['id'].replace('/','__')+'.log'))
        except Exception as error:
            c.atomic(state_path(args,task),dict(task,state='failed',reason=str(error),fit_wall_seconds=accumulated+time.monotonic()-before))
            raise
        duration=time.monotonic()-before
        result['fit_wall_seconds']=previous.get('fit_wall_seconds') if was_completed else accumulated+duration
        result['verification_or_fit_wall_seconds']=duration
        if not was_completed: observed.append(duration)
        c.atomic(state_path(args,task),result)
        known[task['id']]=result
        remaining=sum(not (t['id'] in known and known[t['id']]['state']=='reusable') for t in planned)
        eta=sum(observed)/len(observed)*remaining if observed else 0.
        print('OK',task['id'],f'wall_seconds={duration:.1f} pending_router={remaining} ETA_seconds={eta:.1f}',flush=True)
        print('STATUS',json.dumps(counts(args),sort_keys=True),flush=True)


def cli(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('plan','inventory','audit','smoke','train-full','train-q1','cache','train-router','analyze','interim','queue','status','archive','prepare-missing'))
    parser.add_argument('--scope',choices=('all','full'),default='all')
    parser.add_argument('--data',type=Path,default=c.DATA); parser.add_argument('--output',type=Path)
    parser.add_argument('--legacy-runs',type=Path,default=c.RUNS); parser.add_argument('--cohort',type=Path,default=c.COHORT)
    parser.add_argument('--resume',action='store_true'); parser.add_argument('--report-name',default='final')
    parser.add_argument('--delivery-sha',default=os.environ.get('DELIVERY_SHA256','local-git-build'))
    args=parser.parse_args(argv); args.names=c.cohort(args.cohort)['tickers']
    if args.scope=='full' and args.stage in ('train-q1','cache','train-router'): parser.error('Stage excluded from full-only scope')
    args.output=args.output or (c.FULL_OUTPUT if args.scope=='full' else c.OUTPUT)
    args.output=args.output.resolve(); args.data=args.data.resolve(); args.cohort=args.cohort.resolve()
    if len(Path(args.report_name).parts)!=1 or args.report_name in ('.','..'): parser.error('report-name must be one directory name')
    for root in [args.data,*map(Path,c.old_roots(args.legacy_runs).values())]:
        if args.output==root.resolve() or root.resolve() in args.output.parents or args.output in root.resolve().parents:
            parser.error('Output must be disjoint from data and all original result directories')
    os.environ['FINTEXTS_COHORT_FILE']=str(args.cohort)
    if args.stage=='plan':
        jobs=planned(args)
        print(json.dumps(dict(scope=args.scope,tickers=len(args.names),seeds=list(c.SEEDS),counts=dict(collections.Counter(t['series'] for t in jobs)),
            kinds=dict(collections.Counter(t['kind'] for t in jobs)),queue_cells=list(c.cells()),total=len(jobs),
            smoke_expert_fits=3 if args.scope=='full' else 19,router_fits=0 if args.scope=='full' else 18,
            cohort_sha256=c.sha256(args.cohort)),indent=2)); return
    if args.stage=='status': print(json.dumps(counts(args),sort_keys=True)); return
    args.sha=c.implementation(); args.output.mkdir(parents=True,exist_ok=True)
    if args.stage=='interim':
        if args.scope!='full': parser.error('Intermediate report requires --scope full')
        from scale100.full_reports import interim
        interim(args,rows(args))
        return
    with lock(args.output/'.scale100.lock'):
        configuration=dict(scope=args.scope,implementation_sha=args.sha,delivery_sha256=args.delivery_sha,cohort_sha256=c.sha256(args.cohort),
            data=str(args.data),legacy_roots=c.old_roots(args.legacy_runs),settings=c.SETTINGS,model_contract=c.MODEL_CONTRACT,tasks=planned(args),
            source_versions=c.read(c.ROOT/'scale100/source_versions.json'))
        c.pin(args.output/'manifest.json',configuration)
        stages=(['inventory','audit','smoke','train-full','analyze'] if args.scope=='full' else
                ['inventory','audit','smoke','train-full','train-q1','cache','train-router','analyze']) if args.stage=='queue' else [args.stage]
        for stage in stages:
            c.atomic(args.output/'progress.json',dict(stage=stage,task=None,pid=os.getpid(),started_unix=time.time()))
            print('STAGE',stage,flush=True)
            if stage=='inventory':
                from scale100.inventory import run
                run(args)
            elif stage=='audit': audit(args)
            elif stage=='smoke': smoke(args)
            elif stage=='train-full': train(args,'full')
            elif stage=='train-q1': train(args,'q1')
            elif stage=='cache': cache(args)
            elif stage=='train-router': routers(args)
            elif stage=='analyze':
                ensure_inventory(args)
                if args.scope=='full':
                    from scale100.full_reports import complete
                    complete(args,rows(args))
                else:
                    from scale100.report import analyze
                    analyze(args,rows(args))
            elif stage=='archive':
                from scale100.report import archive
                print(archive(args))
            elif stage=='prepare-missing':
                from scale100.prepare import missing
                missing(args)
        c.atomic(args.output/'progress.json',dict(stage='complete' if args.stage=='queue' else 'completed_'+args.stage,
                 task=None,pid=os.getpid(),finished_unix=time.time()))
        if args.stage=='queue': print(f'ALL {len(planned(args))} MAIN SLOTS VERIFIED',flush=True)
        print('STATUS',json.dumps(counts(args),sort_keys=True),flush=True)


if __name__=='__main__': cli()
