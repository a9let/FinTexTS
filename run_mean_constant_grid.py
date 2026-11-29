"""Mean windows with learned constant group coefficients; original full validation selection."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import torch

import mean_constant_audit as audit
from run_mean_uniform_grid import preserve_incomplete, verify_io as verify_uniform_io
import run_han_head_ablation_queue as shared
from run_group_memory_queue import execute,queue_lock


def jobs():
    return shared.jobs(tuple(audit.CONFIGS))


def record(path,value):
    shared.record_file(path,(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode())


def verify_io(destination):
    verify_uniform_io(destination,condition='learnable_constant')
    from mean_constant_artifacts import verify_constant_weights
    verify_constant_weights(destination/'output')


def train(args,commit):
    if not torch.cuda.is_available():
        raise ValueError('CUDA is unavailable')
    torch.empty(1,device='cuda')
    for ticker in (*shared.TICKERS,'NVDA'):
        if not (args.data/(ticker+'.parquet')).is_file():
            raise FileNotFoundError(ticker+'.parquet')
    completed = 0
    new_fits = 0
    times = []
    for area,label,ticker,seed,epochs in jobs():
        destination = args.output/area/label/ticker/f'seed{seed}'
        config = audit.CONFIGS[label]
        if destination.is_symlink():
            raise ValueError('Refuse a symlinked run destination')
        from mean_constant_artifacts import check_reuse_reference
        if check_reuse_reference(destination,config,args.data,ticker,seed):
            if area=='full': completed += 1
            print(f'REUSE {destination} completed={completed}/150 new_fits={new_fits}',flush=True)
            continue
        expected = shared.expected_config(audit.original.MODE,ticker,seed,epochs,commit,args.data,config)
        if destination.exists():
            try:
                shared.completion(destination,expected)
                verify_io(destination)
            except (OSError,ValueError,KeyError,RuntimeError) as error:
                print(f'UNCONFIRMED {destination}: {error}',flush=True)
                preserve_incomplete(destination,args.output,args.archive_incomplete)
        else:
            preserve_incomplete(destination,args.output,args.archive_incomplete)
        if not destination.exists() and area=='full' and args.reuse_root:
            from mean_constant_artifacts import reuse_candidate
            reused = reuse_candidate(args,label,ticker,seed,destination,config)
            if reused:
                completed += 1
                print(f'REUSE {destination} completed={completed}/150 new_fits={new_fits}',flush=True)
                continue
        existed = destination.exists()
        marker = execute(Path(__file__).resolve().parent,args.data,commit,destination,config,ticker,seed,
                         epochs,['--save_window_io'],None)
        verify_io(destination)
        if area=='full':
            completed += 1
            new_fits += int(not existed)
            times.append(marker['wall_seconds'])
        print(f'OK {area}/{label}/{ticker}/seed{seed} completed={completed}/150 '
              f'new_fits={new_fits} ETA_seconds={(150-completed)*np.mean(times) if times else 0:.1f}',flush=True)
    print('ALL 150 CONSTANT TASKS COMPLETED',flush=True)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('plan','audit','train','analyze','queue','export-price'))
    parser.add_argument('--data',type=Path,default=shared.DATA)
    parser.add_argument('--output',type=Path,default=audit.RESULTS)
    parser.add_argument('--price-root',type=Path,default=audit.uniform.PRICE)
    parser.add_argument('--extension-root',type=Path,default=audit.uniform.EXTENSION)
    parser.add_argument('--analysis-root',type=Path,default=audit.uniform.ANALYSIS)
    parser.add_argument('--uniform-root',type=Path,default=audit.UNIFORM)
    parser.add_argument('--reuse-root',type=Path,action='append',default=[])
    parser.add_argument('--baseline-root',type=Path,default=audit.original.RUNS/'film_compare_50ep_v1')
    parser.add_argument('--archive-incomplete',action='store_true')
    parser.add_argument('--report-name',default='final')
    args = parser.parse_args()
    args.output,args.data = args.output.resolve(),args.data.resolve()
    for root in (args.price_root,args.extension_root,args.analysis_root,args.baseline_root,args.uniform_root,*args.reuse_root):
        if (args.output==root.resolve() or root.resolve() in args.output.parents
                or args.output in root.resolve().parents):
            parser.error('Output must be separate from original control/analysis roots')
    if len(Path(args.report_name).parts)!=1 or args.report_name in ('.','..'):
        parser.error('report-name must be a single directory name')
    if args.stage=='plan':
        print(json.dumps(dict(base_sha=audit.BASE_SHA,jobs=jobs(),checks=5,full=150,configuration=audit.CONFIGS),indent=2))
        return
    args.output.mkdir(parents=True,exist_ok=True)
    with queue_lock(args.output/'.queue.lock'):
        commit = os.environ.get('CODE_COMMIT') or subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
        if len(commit)!=40 or any(c not in '0123456789abcdef' for c in commit.lower()):
            raise ValueError('CODE_COMMIT must be a full code SHA')
        if args.stage=='export-price':
            from mean_constant_artifacts import export_price
            export_price(args,commit)
            return
        if args.stage in ('audit','train','queue'):
            controls = audit.preflight(args)
            if (args.output/'manifest.json').exists():
                if audit.uniform.json_read(args.output/'controls_audit.json')!=controls:
                    raise ValueError('Pinned original controls/data changed after queue start')
            else:
                audits = args.output/'audits'
                audits.mkdir(exist_ok=True)
                i = 1
                while (audits/f'controls_{i}.json').exists():
                    i += 1
                record(audits/f'controls_{i}.json',controls)
                temporary = args.output/'controls_audit.json.tmp'
                temporary.write_text(json.dumps(controls,indent=2,ensure_ascii=False),encoding='utf-8')
                os.replace(temporary,args.output/'controls_audit.json')
            if any(row['status']!='full' for row in controls):
                raise ValueError('Some original controls are missing/incompatible; see controls_audit.json')
        if args.stage in ('train','queue'):
            shared.record_file(args.output/'code_commit.txt',(commit+'\n').encode())
            record(args.output/'manifest.json',dict(base_sha=audit.BASE_SHA,code_commit=commit,
                   settings=shared.SETTINGS,configuration=audit.CONFIGS,jobs=jobs(),data=str(args.data),
                   controls_audit_sha256=shared.file_hash(args.output/'controls_audit.json'),
                   price_root=str(args.price_root),extension_root=str(args.extension_root),
                   uniform_root=str(args.uniform_root),reuse_roots=[str(p.resolve()) for p in args.reuse_root],
                   analysis_root=str(args.analysis_root)))
            for name in ('run_context_price_mean_constant_grid.sh','run_mean_constant_grid.py','mean_constant_audit.py'):
                shared.record_file(args.output/name,(Path(__file__).resolve().parent/name).read_bytes())
            train(args,commit)
        if args.stage in ('analyze','queue'):
            from analyze_mean_constant_grid import analyze
            analyze(args,commit)


if __name__=='__main__':
    cli()
