"""Read-only combined FiLM10 analysis, complete validation pools and explicit partials."""
import collections
import itertools
import json
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from film10 import common as c
from film10.diagnostics import write_csv
from film10.selection import select,candidates,improvement,key
from film10.training import validate_completed


def io_check(output,summary):
    fingerprints={}
    from scale100.full_reports import window_digest
    for name,split in (('validation','val'),('test','test')):
        value=torch.load(output/(name+'_io.pt'),map_location='cpu',weights_only=True)
        expected=summary['signature']['evidence']['windows'][split]
        if len(value['inputs'])!=expected['windows']: raise ValueError('Window count mismatch')
        error=(value['outputs']-value['ground_truths']).double()
        if not np.isclose(error.square().mean().item(),summary[split+'_mse'],rtol=1e-4,atol=1e-6): raise ValueError('Saved IO MSE differs')
        if not np.isclose(error.abs().mean().item(),summary[split+'_mae'],rtol=1e-4,atol=1e-6): raise ValueError('Saved IO MAE differs')
        torch.testing.assert_close(value['components'].sum(1),value['outputs'],rtol=1e-5,atol=1e-6)
        fingerprints[split]=window_digest(dict(value,targets=value['ground_truths']))
    return fingerprints


def collect(results,data):
    coverage=[]; rows=[]; histories=[]; alignment={}; initialization={}; records={}
    for task in c.tasks(results,'all',include_controls=True):
        output=Path(task['output']); present=(output/'completed.json').exists()
        cov=dict(id=task['id'],ticker=task['ticker'],seed=task['seed'],mode=task['config']['mode'],
                 W=task['config']['price_attention_window'],d_qk=task['config']['d_qk'],run_type=task['config']['run_type'],state='incomplete')
        if not present:
            cov['reason']='No atomic completion marker'; coverage.append(cov); continue
        summary=validate_completed(task,data,recheck_data=False)
        fingerprints=io_check(output,summary)
        pair=(task['ticker'],task['seed']); proof=summary['signature']['evidence']
        shared=dict(evidence=proof,fingerprints=fingerprints)
        if pair in alignment and shared!=alignment[pair]: raise ValueError(f'Scaler/data/normalized inputs/targets/dates mismatch: {pair}')
        alignment[pair]=shared
        initial=summary['initialization']; previous=initialization.setdefault(pair,dict(film=initial['film_sha256'],orders=[]))
        if initial['film_sha256']!=previous['film']: raise ValueError('Common FiLM initialization mismatch')
        if 'heads_sha256' in initial:
            if 'heads_sha256' in previous and previous['heads_sha256']!=initial['heads_sha256']:
                raise ValueError('Grouped model/control head initialization mismatch')
            previous['heads_sha256']=initial['heads_sha256']
        history=[json.loads(line) for line in (output/'history.jsonl').read_text(encoding='utf-8').splitlines()]
        orders=[r['train_batch_order'] for r in history]
        common=min(len(orders),len(previous['orders']))
        if common and orders[:common]!=previous['orders'][:common]: raise ValueError('Common epoch TRAIN order mismatch')
        if len(orders)>len(previous['orders']): previous['orders']=orders
        if task['config']['mode'] in ('gate','head'):
            for field in ('heads_sha256','value_sha256'):
                if field in previous and previous[field]!=initial[field]: raise ValueError('Common heads/V initialization mismatch')
                previous[field]=initial[field]
            d=task['config']['d_qk']; field='qkv_d'+str(d)
            if field in previous and previous[field]!=initial['qkv_sha256']: raise ValueError('Common Q/K/V initialization mismatch within d')
            previous[field]=initial['qkv_sha256']
        row=dict(ticker=task['ticker'],seed=task['seed'],mode=task['config']['mode'],
            W=task['config']['price_attention_window'],d_qk=task['config']['d_qk'],
            val_mse=summary['best_val_mse'],val_mae=summary['val_mae'],test_mse=summary['test_mse'],test_mae=summary['test_mae'],
            replayed_val_mse=summary['val_mse'],best_epoch=summary['best_epoch'],epochs_completed=summary['epochs_completed'],
            text_parameters=summary['text_parameters'],film_parameters=summary['film_parameters'],
            checkpoint=str(output/'best_checkpoint.pt'),code_commit=summary['provenance']['implementation_sha'],
            source_base_sha=summary['provenance']['base_sha'],sampling_policy=summary['sampling_policy'],
            val_window_sha256=fingerprints['val'],test_window_sha256=fingerprints['test'],verification='full',
            optimizer_steps=summary['optimizer_steps'],seconds=summary['epoch_seconds'])
        rows.append(row); records[(row['ticker'],row['seed'],key(row))]=summary
        histories += [dict(ticker=row['ticker'],seed=row['seed'],mode=row['mode'],W=row['W'],d_qk=row['d_qk'],**h) for h in history]
        cov.update(state='completed',reason='Checksums, data/scaler, common initialization, orders and IO verified'); coverage.append(cov)
    return rows,coverage,histories,records


def summaries(rows,label='configuration'):
    seed_rows=[]; overall=[]
    configurations=sorted({key(r) for r in rows},key=lambda p:(p[0],p[1] or 0,p[2] or 0))
    for p in configurations:
        sample=[]
        for seed in c.SEEDS:
            subset=[r for r in rows if key(r)==p and r['seed']==seed]
            row=dict(policy=label,mode=p[0],W=p[1],d_qk=p[2],seed=seed,stocks=len(subset),expected=10,
                     status='full' if len(subset)==10 else 'incomplete')
            if subset:
                for metric in ('val_mse','val_mae','test_mse','test_mae'): row[metric]=float(np.mean([r[metric] for r in subset]))
            seed_rows.append(row); sample.append(row)
        record=dict(policy=label,mode=p[0],W=p[1],d_qk=p[2],status='full' if all(r['status']=='full' for r in sample) else 'incomplete')
        if record['status']=='full':
            for metric in ('val_mse','val_mae','test_mse','test_mae'):
                record[metric]=float(np.mean([r[metric] for r in sample]))
                record[metric+'_seed_sample_std']=float(np.std([r[metric] for r in sample],ddof=1))
        overall.append(record)
    return seed_rows,overall


def paired(rows,control='original_baseline'):
    lookup={(r['ticker'],r['seed'],key(r)):r for r in rows}; pairs=[]; aggregates=[]
    for p in sorted({key(r) for r in rows if r['mode']!=control},key=str):
        sample=[]
        for ticker,seed in itertools.product(c.TICKERS,c.SEEDS):
            a=lookup.get((ticker,seed,p)); b=lookup.get((ticker,seed,(control,None,None)))
            if a is None or b is None: continue
            row=dict(ticker=ticker,seed=seed,mode=p[0],W=p[1],d_qk=p[2],control=control)
            for metric in ('val_mse','test_mse','test_mae'):
                row[metric+'_difference']=a[metric]-b[metric]; row[metric+'_improvement_pct']=improvement(a[metric],b[metric])
                row['candidate_'+metric]=a[metric]; row['control_'+metric]=b[metric]
            pairs.append(row); sample.append(row)
        for seed in (*c.SEEDS,'all'):
            part=sample if seed=='all' else [r for r in sample if r['seed']==seed]
            if not part: continue
            record=dict(mode=p[0],W=p[1],d_qk=p[2],control=control,seed=seed,common_pairs=len(part),
                        expected=30 if seed=='all' else 10,status='full' if len(part)==(30 if seed=='all' else 10) else 'incomplete')
            for metric in ('val_mse','test_mse','test_mae'):
                a,b=(float(np.mean([r[prefix+metric] for r in part])) for prefix in ('candidate_','control_'))
                record['candidate_'+metric]=a; record['control_'+metric]=b
                record[metric+'_difference']=a-b; record[metric+'_improvement_pct']=improvement(a,b)
            if seed=='all':
                stocks=[v for t in c.TICKERS if len(v:=[r for r in part if r['ticker']==t])==3]
                for metric in ('val_mse','test_mse'):
                    differences=[np.mean([r[metric+'_difference'] for r in stock]) for stock in stocks]
                    record[metric+'_wins']=sum(v<0 for v in differences)
                    record[metric+'_ties']=sum(v==0 for v in differences)
                    record[metric+'_losses']=sum(v>0 for v in differences)
                record['stocks_all_seeds']=len(stocks)
            aggregates.append(record)
    return pairs,aggregates


def historical_controls(data,results,records):
    """Read-only audit. Missing proof stays unmatched; never repairs/retrains a legacy run."""
    root=Path(data).parents[1]/'runs'; rows=[]
    definitions=dict(price_only_last=root/'context_price_only_10_v1/full/context_price_only',
        uniform_last=root/'group_no_weights_alpha_v1/full/alpha010/blend')
    for mode,ticker,seed in itertools.product(c.CONTROLS,c.TICKERS,c.SEEDS):
        own=records.get((ticker,seed,(mode,None,None)))
        if own:
            rows.append(dict(mode=mode,ticker=ticker,seed=seed,source=own['task']['output'],status='matched',
                reasons='Explicit optional control: settings, source, scaler, windows, initialization and TRAIN order verified',
                val_mse=own['best_val_mse'],test_mse=own['test_mse'],test_mae=own['test_mae']))
            continue
        output=definitions[mode]/ticker/f'seed{seed}'/'output'
        row=dict(mode=mode,ticker=ticker,seed=seed,source=str(output),status='missing',reasons='No saved checkpoint')
        if (output/'best_checkpoint.pt').exists():
            reasons=[]
            try:
                saved=torch.load(output/'best_checkpoint.pt',map_location='cpu',weights_only=False)
                args=saved.get('args',{})
                if not args and (output/'args.yaml').exists(): args=yaml.safe_load((output/'args.yaml').read_text(encoding='utf-8'))
                for name in ('model_type','seq_len','label_len','pred_len','batch_size','num_epoch','patience','lr','e_layers'):
                    if args.get(name)!=c.SETTINGS[name]: reasons.append('setting:'+name)
                if args.get('sampling_policy')!='independent_train_generator': reasons.append('independent shuffle unconfirmed')
                if args.get('text_temporal_pool','last') not in ('last','last_matched'): reasons.append('not last-text')
                if args.get('fixed_alpha')!=.1: reasons.append('fixed alpha=0.1 unconfirmed')
                if args.get('used_col_prefixes')!=list(c.GROUPS): reasons.append('group order')
                current=records.get((ticker,seed,('original_baseline',None,None)))
                if current is None: reasons.append('new baseline not complete for this pair')
                else:
                    proof=current['signature']['evidence']; old_windows=args.get('window_evidence',saved.get('window_evidence',{}))
                    if any(old_windows.get(s)!=proof['windows'][s] for s in ('val','test')): reasons.append('complete window/date fingerprints unconfirmed')
                    if saved.get('scaler')!=proof['scaler']: reasons.append('scaler unconfirmed')
                    if args.get('common_initialization',{}).get('film_sha256')!=current['initialization']['film_sha256']: reasons.append('common FiLM initialization unconfirmed')
                    if args.get('source_data_evidence')!=proof['source']: reasons.append('TRAIN/source data fingerprint unconfirmed')
                # Legacy histories must also prove the same realized order on shared epochs.
                history=[json.loads(line) for line in (output/'history.jsonl').read_text(encoding='utf-8').splitlines()]
                if current:
                    own=[json.loads(line) for line in (Path(current['task']['output'])/'history.jsonl').read_text(encoding='utf-8').splitlines()]
                    count=min(len(history),len(own))
                    if not count or any(history[i].get('train_batch_order')!=own[i]['train_batch_order'] for i in range(count)):
                        reasons.append('TRAIN order unconfirmed/mismatch')
                    # Do not silently promote legacy hashes to a verified paired forecast.
                    for filename in ('validation_io.pt','test_io.pt'):
                        if not (output/filename).is_file(): reasons.append('normalized '+filename+' missing')
                        else:
                            legacy=torch.load(output/filename,map_location='cpu',weights_only=False)
                            ref=torch.load(Path(current['task']['output'])/filename,map_location='cpu',weights_only=True)
                            for field in ('inputs','ground_truths'):
                                if field not in legacy or not torch.equal(torch.as_tensor(legacy[field]).float(),ref[field]):
                                    reasons.append(filename+': '+field+' mismatch/unconfirmed')
                    if args.get('provenance',{}).get('computation_hashes')!=c.computation_hashes():
                        reasons.append('legacy computational revision compatibility not fully confirmed')
                row.update(status='unmatched' if reasons else 'matched',reasons='; '.join(reasons),code_commit=args.get('code_commit'))
                if (output/'summary.json').is_file():
                    observed=c.read(output/'summary.json')
                    for field in ('best_val_mse','test_mse','test_mae'):
                        if field in observed: row[field]=observed[field]
            except Exception as error: row.update(status='unmatched',reasons=str(error))
        rows.append(row)
    return rows


def analyze(results,data,report_name=None):
    results=Path(results); name=report_name or f'analysis_{time.time_ns()}'
    if Path(name).name!=name or name in ('.','..'): raise ValueError('Report name must be one directory name')
    root=results/'reports'/name
    if root.exists(): raise FileExistsError('Report preserved; choose a fresh report name')
    root.mkdir(parents=True)
    rows,coverage,histories,records=collect(results,data)
    write_csv(root/'coverage.csv',coverage); write_csv(root/'ranking_per_run.csv',rows)
    write_csv(root/'history.csv',histories)
    missing=[r for r in coverage if r['run_type']=='full' and r['state']!='completed']
    main_complete=sum(r['run_type']=='full' and r['state']=='completed' for r in coverage)
    c.atomic(root/'remaining_tasks.json',dict(missing=missing,completed=main_complete,total=570,
        optional_controls_completed=sum(r['run_type']=='control' and r['state']=='completed' for r in coverage)))
    by_seed,global_metrics=summaries(rows); write_csv(root/'seed_means.csv',by_seed); write_csv(root/'global_ranking.csv',global_metrics)
    policy=dict(protocol=c.PROTOCOL,selection='arithmetic mean full validation 2022 MSE of all three seeds',
        checkpoint='first strictly minimal full validation MSE epoch',tie_rule='d_qk, then W, then mode name',
        primary=dict(W=20,d_qk=16),test_used_for_selection=False,seed_ensembling=False,
        pools={m:[list(p) for p in candidates((m,))] for m in ('gate','head')})
    choices=[]; stability=[]; checkpoints=[]; policy_rows=[]; global_choices=[]
    pools=dict(gate=candidates(('gate',)),head=candidates(('head',)),new18=candidates())
    for label,pool in pools.items():
        for ticker in c.TICKERS:
            result=select(rows,[ticker],pool); record=dict(policy=label,ticker=ticker,**result)
            choices.append(record)
            if result['status']!='full': continue
            stability.append({k:v for k,v in record.items() if k not in ('checkpoints','ranking','candidates')})
            checkpoints.extend(dict(policy=label,**r) for r in result['checkpoints'])
            for seed in c.SEEDS:
                original=next(r for r in rows if r['ticker']==ticker and r['seed']==seed and list(key(r))==result['winner'])
                policy_rows.append(dict(original,mode=label+'_per_ticker',W=None,d_qk=None,selected_mode=original['mode'],selected_W=original['W'],selected_d=original['d_qk']))
        global_result=select(rows,list(c.TICKERS),pool)
        global_choices.append(dict(policy=label,**global_result))
        if global_result['status']=='full':
            for original in rows:
                if list(key(original))==global_result['winner']:
                    policy_rows.append(dict(original,mode=label+'_global',W=None,d_qk=None,selected_mode=original['mode'],selected_W=original['W'],selected_d=original['d_qk']))
    c.atomic(root/'selection_policy.json',policy)
    c.atomic(root/'global_selection.json',global_choices)
    for filename,table in (('selected_by_ticker_and_mode',[r for r in choices if r['policy']!='new18']),
                           ('selected_by_ticker',[r for r in choices if r['policy']=='new18']),
                           ('seed_stability',stability),('checkpoint_paths',checkpoints),('selected_per_run',policy_rows)):
        write_csv(root/(filename+'.csv'),[{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in table])
    controls=[r for r in rows if r['mode']=='original_baseline']
    pairs=[]; relative=[]
    for control in ('original_baseline',*c.CONTROLS):
        p,r=paired([*rows,*policy_rows],control); pairs+=p; relative+=r
    write_csv(root/'paired_runs.csv',pairs); write_csv(root/'paired_summary.csv',relative)
    policy_seeds,policy_summary=summaries([*controls,*policy_rows],label='validation_selected')
    write_csv(root/'policy_seed_means.csv',policy_seeds); write_csv(root/'policy_summary.csv',policy_summary)
    write_csv(root/'historical_controls.csv',historical_controls(data,results,records))
    # Curves retain the number of contributing runs at each epoch.
    curves=[]
    for mode,w,d,epoch in sorted({(r['mode'],r['W'] or 0,r['d_qk'] or 0,r['epoch']) for r in histories}):
        subset=[r for r in histories if (r['mode'],r['W'] or 0,r['d_qk'] or 0,r['epoch'])==(mode,w,d,epoch)]
        curves.append(dict(mode=mode,W=w,d_qk=d,epoch=epoch,active_runs=len(subset),
            train_mse=float(np.mean([r['train_mse'] for r in subset])),val_mse=float(np.mean([r['val_mse'] for r in subset]))))
    write_csv(root/'curve_means.csv',curves)
    plots(root,curves,global_metrics)
    full=main_complete
    lines=['# FiLM10 news-to-price attention',f'Coverage: {full}/570 main fits. Missing tasks: {len(missing)}.',
        'window_verification: full for each loaded completed run and its available paired conditions; '
        'missing runs are not verified. Data, scaler, normalized input/target/date fingerprints, common FiLM initialization '
        'and realized TRAIN order on shared epochs must match. Heads/V match across d; Q/K/V match within d.',
        'Selection: mean validation MSE over seeds 7,17,27; no voting and no test selection. '
        'Incomplete nine/18-candidate pools do not have a final winner. Exact ties: d, W, mode. '
        'Primary W20/d16 is shown independently in the complete configuration ranking.',
        'Mean/sample SD are calculated between three seed means, with equal stock weight. '
        'No cross-seed prediction ensemble. Positive improvement = 100*(baseline-candidate)/baseline; zero denominator = NA. '
        'Paired partial rows explicitly state the common pair count and must not be interpreted as full-10 results.',
        'The new original_baseline can beat the selected attention model. See baseline and selected policies together below. '
        'Historical baseline ~0.02430347 val / ~0.0153280738 test MSE / ~0.08716069 test MAE is only a partial-provenance reference, never a denominator.',
        '| Policy | Val MSE | Test MSE | Test MAE |','| --- | ---: | ---: | ---: |']
    selected=[r for r in [*global_metrics,*policy_summary] if r['status']=='full']
    for row in sorted(selected,key=lambda r:r['val_mse']):
        label=f"{row['mode']} W{row['W']} d{row['d_qk']}" if row['W'] else row['mode']
        lines.append(f"| {label} | {row['val_mse']:.8g} | {row['test_mse']:.8g} | {row['test_mae']:.8g} |")
    lines += ['','Files: ranking_per_run.csv, global_ranking.csv, seed_means.csv, selected_by_ticker*.csv, '
        'seed_stability.csv, checkpoint_paths.csv, paired_runs.csv/paired_summary.csv, curve_means.csv (active_runs). '
        'Source per-run validation_attention.npz stores A_price and group weights separately, price dates/ages and signed components. '
        'query_sensitivity.csv changes Query only and is an artificial sensitivity diagnostic, not a causal estimate.',
        'Historical last-text controls: historical_controls.csv. Missing/unmatched controls have no relative improvement. '
        'Optional matched uniform_last/price_only_last are explicit additional fits, not part of 570. '
        'Small d, concentrated attention and final test metrics alone do not establish absence/presence of overfitting. '
        'For this linear Q/K scheme rank <= min(d,5): d=16 and d=32 have the same maximum rank 5.']
    (root/'REPORT.md').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    c.atomic(root/'completed.json',dict(implementation_sha=c.implementation(),coverage=full,
        files={str(p.relative_to(root)):c.sha256(p) for p in root.rglob('*') if p.is_file()}))
    print('REPORT',root/'REPORT.md',flush=True)
    print('COVERAGE',full,'/570',flush=True)
    return root


def plots(root,curves,ranking):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig=Figure(figsize=(11,7),tight_layout=True); FigureCanvasAgg(fig); axes=fig.subplots(2,1)
    for mode in ('original_baseline','gate','head'):
        part=[r for r in curves if r['mode']==mode and (mode=='original_baseline' or (r['W'],r['d_qk'])==(20,16))]
        if not part: continue
        for metric,style in (('train_mse','--'),('val_mse','-')): axes[0].plot([r['epoch'] for r in part],[r[metric] for r in part],style,label=mode+' '+metric)
        axes[1].plot([r['epoch'] for r in part],[r['active_runs'] for r in part],label=mode)
    if axes[0].lines: axes[0].legend(fontsize=8); axes[1].legend(fontsize=8)
    axes[0].set(ylabel='Normalized MSE',title='Primary W20/d16; composition may change at late epochs')
    axes[1].set(xlabel='Epoch',ylabel='Contributing completed runs')
    fig.savefig(root/'primary_curves.png',dpi=140)
    fig=Figure(figsize=(10,4),tight_layout=True); FigureCanvasAgg(fig)
    for axis,mode in zip(fig.subplots(1,2),('gate','head')):
        matrix=np.full((3,3),np.nan)
        for i,w in enumerate(c.WINDOWS):
            for j,d in enumerate(c.DIMS):
                row=next((r for r in ranking if r['mode']==mode and r['W']==w and r['d_qk']==d and r['status']=='full'),None)
                if row: matrix[i,j]=row['val_mse']
        image=axis.imshow(np.ma.masked_invalid(matrix),aspect='auto')
        for i,j in itertools.product(range(3),range(3)): axis.text(j,i,'incomplete' if np.isnan(matrix[i,j]) else f'{matrix[i,j]:.5g}',ha='center',va='center',fontsize=8)
        axis.set(title=mode+' validation MSE',xticks=range(3),xticklabels=c.DIMS,yticks=range(3),yticklabels=c.WINDOWS,xlabel='d_qk',ylabel='W')
    fig.savefig(root/'validation_grid.png',dpi=140)
