"""Five original mean windows with fixed group coefficients; full validation selection."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import torch

import mean_uniform_audit as audit
import run_han_head_ablation_queue as shared
from run_group_memory_queue import execute,queue_lock


def jobs():
    return shared.jobs(tuple(audit.CONFIGS))


def record(path,value):
    shared.record_file(path,(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode())


def verify_io(destination, *, condition='uniform', write_digest=True):
    from forecasting_task.window_evidence import check_saved_test_windows
    output = destination/'output'
    saved = torch.load(output/'best_checkpoint.pt',map_location='cpu',weights_only=True)
    summary = json.loads((output/'summary.json').read_text())
    gates = {key:value for key,value in saved['text_model_state_dict'].items() if 'gate.' in key}
    if saved['args']['group_weight_condition']!=condition:
        raise ValueError('Unexpected group weight condition')
    if condition=='uniform' and gates:
        raise ValueError('Uniform checkpoint has an unexpected trained gate')
    if condition=='learnable_constant' and (set(gates)!={'core.gate.b'} or gates['core.gate.b'].shape!=(5,)):
        raise ValueError('Constant checkpoint must contain only five group logits')
    hashes = {}
    for split,name in (('val','validation_io.pt'),('test','test_io.pt')):
        path = output/name
        evidence = saved['args']['window_evidence'][split]
        check_saved_test_windows(path,evidence)
        # Original test_io also contains trusted NumPy inverse-scale arrays.
        payload = torch.load(path,map_location='cpu',weights_only=False)
        n = evidence['windows']
        if (len(payload.get('input_end_dates',[]))!=n or len(payload.get('target_dates',[]))!=n
                or list(payload['outputs'].shape)!=[n,3,4]):
            raise ValueError('Incomplete normalized window IO/dates')
        dates = hashlib.sha256(('\n'.join(payload['input_end_dates'])+'\n').encode()).hexdigest()
        target_dates = hashlib.sha256(''.join('|'.join(d)+'\n' for d in payload['target_dates']).encode()).hexdigest()
        if dates!=evidence['dates_sha256'] or target_dates!=evidence['target_dates_sha256']:
            raise ValueError('Saved window dates differ')
        error = (payload['outputs']-payload['ground_truths']).double()
        mse,mae = error.square().mean().item(),error.abs().mean().item()
        if not np.isclose(mse,summary['best_'+split+'_mse'],rtol=1e-5,atol=1e-7):
            raise ValueError('Window IO does not reproduce the selected checkpoint')
        if split=='test' and not np.isclose(mae,summary['best_test_mae'],rtol=1e-5,atol=1e-7):
            raise ValueError('Test MAE replay differs')
        hashes[name] = shared.file_hash(path)
    if write_digest:
        record(destination/'window_io_digest.json',hashes)
    elif (destination/'window_io_digest.json').exists():
        if json.loads((destination/'window_io_digest.json').read_text())!=hashes:
            raise ValueError('Saved window IO digest differs')
    return hashes


def preserve_incomplete(destination,results,archive):
    if not destination.exists():
        attempts = list(destination.parent.glob(destination.name+'.attempt-*'))
        if attempts and not archive:
            raise ValueError(f'Preserved interrupted attempts at {destination}; use --archive-incomplete for a fresh attempt')
        return
    if not archive:
        raise ValueError(f'Unconfirmed existing run: {destination}; inspect or use --archive-incomplete')
    if destination.is_symlink() or results.resolve() not in destination.resolve().parents:
        raise ValueError('Refuse to archive a run outside the result root')
    i = 1
    while destination.with_name(destination.name+f'.incomplete-{i}').exists():
        i += 1
    target = destination.with_name(destination.name+f'.incomplete-{i}')
    destination.rename(target)
    print(f'ARCHIVE {destination} -> {target}',flush=True)


def train(args,commit):
    if not torch.cuda.is_available():
        raise ValueError('CUDA is unavailable')
    torch.empty(1,device='cuda')
    for ticker in (*shared.TICKERS,'NVDA'):
        if not (args.data/(ticker+'.parquet')).is_file():
            raise FileNotFoundError(ticker+'.parquet')
    completed = 0
    times = []
    for area,label,ticker,seed,epochs in jobs():
        destination = args.output/area/label/ticker/f'seed{seed}'
        config = audit.CONFIGS[label]
        expected = shared.expected_config(audit.original.MODE,ticker,seed,epochs,commit,args.data,config)
        if destination.is_symlink():
            raise ValueError('Refuse a symlinked run destination')
        if destination.exists():
            try:
                shared.completion(destination,expected)
                verify_io(destination)
            except (OSError,ValueError,KeyError,RuntimeError) as error:
                print(f'UNCONFIRMED {destination}: {error}',flush=True)
                preserve_incomplete(destination,args.output,args.archive_incomplete)
        else:
            preserve_incomplete(destination,args.output,args.archive_incomplete)
        marker = execute(Path(__file__).resolve().parent,args.data,commit,destination,config,ticker,seed,
                         epochs,['--save_window_io'],None)
        verify_io(destination)
        if area=='full':
            completed += 1
            times.append(marker['wall_seconds'])
        print(f'OK {area}/{label}/{ticker}/seed{seed} completed={completed}/150 '
              f'ETA_seconds={(150-completed)*np.mean(times) if times else 0:.1f}',flush=True)
    print('ALL 150 UNIFORM FITS COMPLETED',flush=True)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('plan','audit','train','analyze','queue'))
    parser.add_argument('--data',type=Path,default=shared.DATA)
    parser.add_argument('--output',type=Path,default=audit.RESULTS)
    parser.add_argument('--price-root',type=Path,default=audit.PRICE)
    parser.add_argument('--extension-root',type=Path,default=audit.EXTENSION)
    parser.add_argument('--analysis-root',type=Path,default=audit.ANALYSIS)
    parser.add_argument('--baseline-root',type=Path,default=audit.original.RUNS/'film_compare_50ep_v1')
    parser.add_argument('--archive-incomplete',action='store_true')
    parser.add_argument('--report-name',default='final')
    args = parser.parse_args()
    args.output,args.data = args.output.resolve(),args.data.resolve()
    for root in (args.price_root,args.extension_root,args.analysis_root,args.baseline_root):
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
        if args.stage in ('audit','train','queue'):
            controls = audit.preflight(args)
            if (args.output/'manifest.json').exists():
                if audit.json_read(args.output/'controls_audit.json')!=controls:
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
                   analysis_root=str(args.analysis_root)))
            for name in ('run_context_price_mean_uniform_grid.sh','run_mean_uniform_grid.py','mean_uniform_audit.py'):
                shared.record_file(args.output/name,(Path(__file__).resolve().parent/name).read_bytes())
            train(args,commit)
        if args.stage in ('analyze','queue'):
            from analyze_mean_uniform_grid import analyze
            analyze(args,commit)


if __name__=='__main__':
    cli()
