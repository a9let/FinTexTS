"""Explicit FiLM10-only command line; never invokes the old runner parse_args/main."""
import argparse
import contextlib
import importlib
import json
import os
from pathlib import Path
import sys

from film10 import common as c


def check_imports(device,allocate=False):
    import torch,numpy,pandas,sklearn
    names=('forecasting_task.run','forecasting_task.models.FiLM','forecasting_task.models.NewsPriceAttention',
           'forecasting_task.data_provider.dataset','film10.training')
    paths={}
    for name in names:
        module=importlib.import_module(name); actual=Path(module.__file__).resolve()
        expected=c.ROOT/Path(*name.split('.')).with_suffix('.py')
        if actual!=expected.resolve(): raise ValueError(f'Import substitution: {name} came from {actual}, expected {expected}')
        paths[name]=str(actual)
    if allocate:
        if torch.device(device).type!='cuda' or not torch.cuda.is_available(): raise ValueError('Real preflight requires available CUDA')
        x=torch.empty(1024,device=device); x.fill_(1); torch.cuda.synchronize()
    value=dict(python=sys.executable,torch=torch.__version__,numpy=numpy.__version__,pandas=pandas.__version__,
        sklearn=sklearn.__version__,cuda_available=torch.cuda.is_available(),CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
        device=device,module_paths=paths,unchanged_files=c.verify_base())
    print('IMPORTS',json.dumps(value,indent=2)); return value


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('plan','preflight','audit','smoke','queue','fit','status','analyze','check-imports'))
    parser.add_argument('--results',type=Path,default=c.RESULTS); parser.add_argument('--data',type=Path,default=c.DATA)
    parser.add_argument('--all',action='store_true',help='Plan all three series (570 main fits)')
    parser.add_argument('--show-tasks',action='store_true'); parser.add_argument('--write-plan',type=Path)
    parser.add_argument('--include-controls',action='store_true',help='Explicit opt-in: at most 60 additional last-text control fits')
    parser.add_argument('--mode',choices=c.MODES+c.CONTROLS)
    parser.add_argument('--ticker',choices=c.TICKERS,default='AAPL'); parser.add_argument('--seed',type=int,choices=c.SEEDS,default=7)
    parser.add_argument('--price-attention-window',type=int,choices=c.WINDOWS,default=20)
    parser.add_argument('--d-qk',type=int,choices=c.DIMS,default=16)
    parser.add_argument('--run-type',choices=('full','smoke','synthetic','control'),default='full')
    parser.add_argument('--epochs',type=int); parser.add_argument('--num-workers',type=int)
    parser.add_argument('--device',default='cuda:0'); parser.add_argument('--gpu-label',default=os.environ.get('CUDA_VISIBLE_DEVICES','0'))
    parser.add_argument('--resume',action='store_true'); parser.add_argument('--report-name')
    args=parser.parse_args(argv); args.results=args.results.resolve(); args.data=args.data.resolve()
    if args.include_controls and c.series()!='baseline': parser.error('Optional controls belong to baseline branch')
    if args.stage in ('queue','fit','smoke') and (args.all or args.epochs is not None and args.stage!='fit'):
        parser.error('Use the branch-specific queue; custom epochs are reserved for explicit fit smoke/synthetic tasks')
    with c.cohort_environment() as inherited:
        if args.stage=='plan':
            jobs=c.tasks(args.results,'all' if args.all else None,args.include_controls)
            value=dict(protocol=c.PROTOCOL,series=c.series(),model_type='FiLM',tickers=list(c.TICKERS),seeds=list(c.SEEDS),
                inherited_FINTEXTS_COHORT_FILE=inherited,resolved_cohort=str(c.COHORT),cohort_sha256=c.sha256(c.COHORT),
                windows=list(c.WINDOWS),d_qk=list(c.DIMS),d_value=384,num_attention_heads=1,primary=dict(W=20,d=16),
                main_fits=sum(t['config']['run_type']=='full' for t in jobs),optional_control_fits=sum(t['config']['run_type']=='control' for t in jobs),
                total=len(jobs),unique_tasks=len({t['id'] for t in jobs}),
                by_series={s:sum(t['series']==s for t in jobs) for s in ('baseline','gate','head')},
                smoke_fits=3 if args.all else 1,reuse='unknown until audit',ETA='unknown until observed fits',
                tasks=jobs)
            existing=sum(Path(t['output']).exists() for t in jobs)
            value.update(existing_outputs=existing,pending_fresh=len(jobs)-existing,
                reuse='requires audit of existing outputs' if existing else 0,
                blocked='requires audit of existing outputs' if existing else 0)
            if args.write_plan: c.atomic(args.write_plan,value)
            if not args.show_tasks: value.pop('tasks')
            print(json.dumps(value,indent=2)); return
        if args.stage=='status':
            from film10.queue import status
            status(args.results); return
        implementation=c.implementation(); c.verify_base()
        if args.stage=='check-imports': check_imports(args.device); return
        if args.stage=='preflight':
            from film10.data import preflight
            check_imports(args.device,allocate=args.run_type!='synthetic')
            print('COHORT_OVERRIDE inherited=',inherited,'resolved=',list(c.TICKERS),'sha256=',c.sha256(c.COHORT))
            preflight(args.data,args.results,implementation,inherited); return
        if args.stage=='analyze':
            from film10.analysis import analyze
            analyze(args.results,args.data,args.report_name); return
        from film10 import queue
        if args.stage=='audit':
            value=queue.audit(args.results,args.data,c.tasks(args.results,include_controls=args.include_controls))
            if value['counts'].get('blocked'): raise ValueError('Blocked tasks; inspect the saved audit, outputs preserved')
        elif args.stage=='smoke': queue.smoke(args.results,args.data,implementation,args.resume,args.device)
        elif args.stage=='queue': queue.queue(args.results,args.data,implementation,args.resume,args.device,args.gpu_label,args.include_controls)
        elif args.stage=='fit':
            mode=args.mode or ('original_baseline' if c.series()=='baseline' else c.series())
            if mode not in (('original_baseline',*c.CONTROLS) if c.series()=='baseline' else (c.series(),)):
                parser.error('Requested mode does not belong to this branch')
            if mode in c.CONTROLS and args.run_type!='control' and args.run_type!='synthetic': parser.error('Controls require run_type=control or synthetic')
            task=c.task(args.results,mode,args.ticker,args.seed,args.price_attention_window,args.d_qk,args.run_type,args.epochs,args.num_workers)
            queue.fit(task,args.data,implementation,args.resume,args.device)


if __name__=='__main__': main()
