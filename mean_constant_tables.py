"""Matched artifacts, weights, and quarter tables for the constant mean ablation."""
import csv
import itertools
import json
from pathlib import Path

import numpy as np
import torch

import mean_constant_audit as audit
from mean_constant_artifacts import resolve_constant
from mean_uniform_windows import load_windows
from forecasting_task.models.GroupText import TEXT_GROUPS


def collect_runs(args,root):
    from analyze_mean_constant_grid import definitions, METRICS
    cache = audit.original.prior.ReplayCache(args.data)
    index,verification = audit.uniform.read_index(args.analysis_root)
    rows,runs,windows,hashes = [],{},{},{}
    directory = root/'windows'; directory.mkdir()
    for name,window,lags in definitions():
        price = isinstance(lags,tuple)
        for ticker,seed in audit.original.PAIRS:
            row = dict(cell=name,window=window,lags=','.join(map(str,lags)) if price else '',
                       group_weights='price_only' if price else 'learnable_constant' if lags else 'uniform',
                       ticker=ticker,seed=seed,status='partial',reason='',output='',**dict.fromkeys(METRICS))
            rows.append(row)
            try:
                if price:
                    run = audit.uniform.inspect_control(args,window,lags,ticker,seed,cache,index,verification)
                elif lags=='constant':
                    run = resolve_constant(args,name,ticker,seed,cache)
                else:
                    run = audit.inspect_uniform(args,window,ticker,seed,cache)
                payloads = {split:load_windows(run,split) for split in ('val','test')}
                row.update(status='full',output=run[0]['output'],source_sha=run[1]['args']['code_commit'],
                           checkpoint_sha256=run[2]['checkpoint_sha256'])
                for split,payload in payloads.items():
                    for metric in ('mse','mae'):
                        row[split+'_'+metric] = float(payload[metric].mean())
                    windows[name,ticker,seed,split] = payload
                    np.savez_compressed(directory/f'{name}_{ticker}_seed{seed}_{split}.npz',
                        inputs=payload['inputs'].numpy(),outputs=payload['outputs'].numpy(),
                        ground_truths=payload['ground_truths'].numpy(),
                        input_end_dates=np.asarray(payload['input_end_dates']),target_dates=np.asarray(payload['target_dates']))
                runs[name,ticker,seed] = run
                output = Path(run[0]['output'])
                for filename in ('best_checkpoint.pt','summary.json','args.yaml','history.jsonl','test_io.pt',
                                 'validation_group_diagnostics.csv','validation_prediction_components.csv','validation_io.pt'):
                    if (output/filename).exists():
                        hashes[str(output/filename)] = audit.original.shared.file_hash(output/filename)
            except audit.original.AUDIT_ERRORS as error:
                row.update(status='partial' if isinstance(error,(OSError,KeyError)) else 'mismatch',reason=str(error))
    return rows,runs,windows,hashes,cache


def quarter_of(date):
    return str(date)[:4]+'Q'+str((int(str(date)[5:7])-1)//3+1)


def quarter_rows(windows):
    rows = []
    for (cell,ticker,seed,split),payload in sorted(windows.items()):
        dates = payload['target_dates']
        if len(dates)!=len(payload['mse']) or any(len(day)!=3 for day in dates):
            raise ValueError('Quarter analysis requires all three target dates')
        quarters = [[quarter_of(d) for d in day] for day in dates]
        boundary = np.asarray([len(set(q))!=1 for q in quarters])
        for quarter in sorted({q for day in quarters for q in day}):
            mask = np.asarray([all(q==quarter for q in day) for day in quarters])
            intersects = np.asarray([quarter in day for day in quarters])
            rows.append(dict(cell=cell,ticker=ticker,seed=seed,split=split,quarter=quarter,
                eligible_windows=int(mask.sum()),excluded_boundary_windows=int((boundary&intersects).sum()),
                split_boundary_windows=int(boundary.sum()),split_windows=len(dates),
                mse=float(payload['mse'][mask].mean()) if mask.any() else None,
                mae=float(payload['mae'][mask].mean()) if mask.any() else None))
    return rows


def quarter_pairs(quarters,comparisons,pair_status):
    from analyze_mean_constant_grid import delta, classify
    lookup = {(r['cell'],r['ticker'],r['seed'],r['split'],r['quarter']):r for r in quarters}
    periods = sorted({(r['split'],r['quarter']) for r in quarters})
    per_run,overall = [],[]
    for before,after in comparisons:
        for split,quarter in periods:
            cohort = []
            for ticker,seed in audit.original.PAIRS:
                row = dict(before=before,after=after,ticker=ticker,seed=seed,split=split,quarter=quarter,
                           status='partial',reason='Missing aligned quarter or confirmed pair')
                per_run.append(row); cohort.append(row)
                a,b = (lookup.get((cell,ticker,seed,split,quarter)) for cell in (before,after))
                if a is None or b is None or pair_status.get((before,after,ticker,seed))!='full':
                    continue
                if a['eligible_windows']!=b['eligible_windows'] or a['excluded_boundary_windows']!=b['excluded_boundary_windows']:
                    row.update(status='mismatch',reason='Quarter windows differ'); continue
                row.update(eligible_windows=a['eligible_windows'],excluded_boundary_windows=a['excluded_boundary_windows'])
                if not a['eligible_windows']:
                    row['reason']='No windows wholly within quarter'; continue
                row.update(status='full',reason='')
                for metric in ('mse','mae'):
                    row[metric+'_before'],row[metric+'_after'] = a[metric],b[metric]
                    row[metric+'_difference'],row[metric+'_delta_pct'] = b[metric]-a[metric],delta(b[metric],a[metric])
            valid = len(cohort)==30 and all(r['status']=='full' for r in cohort)
            row = dict(before=before,after=after,split=split,quarter=quarter,
                       status='full' if valid else 'mismatch' if any(r['status']=='mismatch' for r in cohort) else 'partial')
            if valid:
                for metric in ('mse','mae'):
                    a,b = (float(np.mean([r[metric+suffix] for r in cohort])) for suffix in ('_before','_after'))
                    row.update({metric+'_before':a,metric+'_after':b,metric+'_difference':b-a,metric+'_delta_pct':delta(b,a)})
                    signs = []
                    for ticker in audit.original.shared.TICKERS:
                        stock = [r for r in cohort if r['ticker']==ticker]
                        sa,sb = (float(np.mean([r[metric+suffix] for r in stock])) for suffix in ('_before','_after'))
                        signs.append(classify(sb-sa,sa))
                    for sign in ('improved','worsened','tie'):
                        row[metric+'_'+sign+'_tickers'] = signs.count(sign)
            overall.append(row)
    return per_run,overall


def extra_tables(root,rows,runs,windows,comparisons):
    from analyze_mean_constant_grid import write, paired
    from group_gate_audit import contribution_rows
    constant,price_sources = [],[]
    fields = ['cell','ticker','seed','window_index','input_end_date','group','present','weight',
              *[f'head_h{h}' for h in (1,2,3)],*[f'contribution_h{h}' for h in (1,2,3)]]
    with (root/'price_by_date.csv').open('x',encoding='utf-8-sig',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=fields); writer.writeheader()
        for (cell,ticker,seed),run in runs.items():
            args = run[1]['args']; output = Path(run[0]['output'])
            if args.get('group_weight_condition')=='learnable_constant':
                summary = json.loads((output/'summary.json').read_text())
                for group in TEXT_GROUPS:
                    item = dict(cell=cell,window=args['text_window'],ticker=ticker,seed=seed,group=group)
                    for stage in ('initial','best','final'):
                        item[stage+'_logit'] = summary[('initial_group_logits' if stage=='initial' else stage+'_group_logits')][group]
                        item[stage+'_weight'] = summary[('initial_constant_group_weights' if stage=='initial' else stage+'_group_weights')][group]
                    constant.append(item)
            elif args.get('group_weight_condition')=='price_only':
                source = dict(cell=cell,ticker=ticker,seed=seed,status='partial',reason='',path=str(output/'validation_group_diagnostics.csv'))
                price_sources.append(source)
                try:
                    contribution_rows(output,args)
                    with (output/'validation_group_diagnostics.csv').open(encoding='utf-8',newline='') as table:
                        for item in csv.DictReader(table):
                            writer.writerow(dict(cell=cell,ticker=ticker,seed=seed,**{k:item[k] for k in fields[3:]}))
                    source.update(status='saved',reason='Verified best-checkpoint validation weights, heads and signed contributions')
                except audit.original.AUDIT_ERRORS as error:
                    source.update(reason=str(error))
    # Failed/partial runs remain visible, including the need for explicit export.
    for row in rows:
        if row['group_weights']=='price_only' and (row['cell'],row['ticker'],row['seed']) not in runs:
            price_sources.append(dict(cell=row['cell'],ticker=row['ticker'],seed=row['seed'],status=row['status'],
                                      reason=row['reason']+'; opt-in export-price available; provenance is not upgraded',path=row['output']))
    spread = []
    for window,group in itertools.product(audit.WINDOWS,TEXT_GROUPS):
        selected = [r for r in constant if r['window']==window and r['group']==group]
        row = dict(window=window,group=group,runs=len(selected),status='full' if len(selected)==30 else 'partial')
        if len(selected)==30:
            values = np.asarray([r['best_weight'] for r in selected])
            row.update(mean=float(values.mean()),sample_std=float(values.std(ddof=1)),
                       minimum=float(values.min()),q25=float(np.quantile(values,.25)),median=float(np.median(values)),
                       q75=float(np.quantile(values,.75)),maximum=float(values.max()))
        spread.append(row)
    quarters = quarter_rows(windows)
    pairs = [r for a,b in comparisons for r in paired(a,b,runs,windows)]
    qrun,qoverall = quarter_pairs(quarters,comparisons,{(r['before'],r['after'],r['ticker'],r['seed']):r['status'] for r in pairs})
    for name,table in (('constant_weights',constant),('constant_weight_spread',spread),('price_diagnostic_sources',price_sources),
                       ('quarter_windows',quarters),('quarter_paired_runs',qrun),('quarter_paired_overall',qoverall)):
        write(root/(name+'.csv'),table)
    plot_weights(root,constant)


def plot_weights(root,rows):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(14,4),tight_layout=True); FigureCanvasAgg(fig)
    for axis,window in zip(fig.subplots(1,5),audit.WINDOWS):
        for index,group in enumerate(TEXT_GROUPS):
            values = [r['best_weight'] for r in rows if r['window']==window and r['group']==group]
            if values:
                axis.scatter(np.full(len(values),index),values,s=8,alpha=.6)
        axis.axhline(.2,color='gray',linestyle='--')
        axis.set(title=f'mean{window}',ylim=(0,1),xticks=range(5),xticklabels=TEXT_GROUPS)
        axis.tick_params(axis='x',rotation=70)
    fig.savefig(root/'constant_weights.png',dpi=140)
