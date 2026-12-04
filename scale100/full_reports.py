"""Full-only reports. Interim snapshots never lock or modify training state."""
import collections
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np

from scale100 import common as c
from scale100.pipeline import confirmed
from scale100.report import (write,payload,full_report,aggregate,comparisons,plot)
from scale100.statistics import improvement,sign


def signature(args,state):
    return dict(implementation_sha=args.sha,cohort_sha256=c.sha256(args.cohort),scope='full',
        sources={key:dict(checkpoint=row['checkpoint_sha256'],predictions=row['predictions_sha256'])
                 for key,row in sorted(state.items())})


def finish(root,stamp):
    c.atomic(root/'completed.json',dict(signature=stamp,files={str(p.relative_to(root)):c.sha256(p)
        for p in root.rglob('*') if p.is_file()}))
    print('REPORT',root/'REPORT.md',flush=True)


def existing(root,stamp):
    if not root.exists(): return False
    if not (root/'completed.json').exists(): raise ValueError(f'Incomplete report preserved: {root}')
    saved=c.read(root/'completed.json')
    if saved['signature']!=stamp: raise ValueError('Report inputs changed; use another --report-name')
    for name,digest in saved['files'].items():
        if c.sha256(root/name)!=digest: raise ValueError('Report file changed: '+name)
    print('SKIP verified report',root/'REPORT.md',flush=True)
    return True


def complete(args,state,price_only=False):
    jobs=[t for t in c.tasks(args.output,args.names,'full') if not price_only or t['kind']=='mean']
    selected={t['id']:state[t['id']] for t in jobs if t['id'] in state and confirmed(state[t['id']])}
    if len(selected)!=len(jobs): raise ValueError('Full report requires all selected slots to be verified')
    stamp=dict(signature(args,selected),price_only=price_only)
    root=args.output/'reports'/('price15_complete' if price_only else args.report_name)
    if existing(root,stamp): return
    root.mkdir(parents=True)
    rows=[]
    full_report(args,root,selected,rows,price_only=price_only)
    summary,seeds,tickers=aggregate(rows,args.names)
    pairs,relative=comparisons(tickers,args.names)
    for name,table in (('per_run',rows),('per_seed',seeds),('per_ticker',tickers),('summary',summary),
                       ('paired_tickers',pairs),('comparisons',relative)):
        write(root/(name+'.csv'),table)
    write(root/'coverage.csv',[dict(id=t['id'],state='reusable') for t in jobs])
    lines=['# FinTexTS full-only: '+('15 price means' if price_only else '6300 slots'),
        f'Verified slots: {len(jobs)}/{len(jobs)}. Stocks: {len(args.names)}; seeds: 7,17,27.',
        'Checkpoint and top-k selection: full validation MSE, averaged over three seeds. '
        'Per-stock and global top-1/top-2/top-3 average predictions before computing errors. '
        'No Q1 experts, expert cache or router are required or evaluated.',
        'Stocks and seeds have equal weight. Sample std is between the three seed means. '
        'Positive improvement = 100*(1-candidate/control). Test is descriptive, not selection.',
        'Same-window uniform comparisons: comparisons.csv and paired_tickers.csv. '
        'Top-k and seed stability: full_selection.json, full_winner_stability.csv, full_seed_ranks.csv. '
        'At the price15 milestone uniform/baseline are deliberately not required; those comparisons appear in the final report.',
        '| Method | Val MSE | Test MSE | Test MAE |', '| --- | ---: | ---: | ---: |']
    lookup={(r['method'],r['split'],r['period']):r for r in summary if r['cohort']=='all100' and r['status']=='full'}
    ordered=sorted((r for r in summary if r['cohort']=='all100' and r['period']=='val' and r['status']=='full'),key=lambda r:r['mse'])
    for row in ordered:
        test=lookup[(row['method'],'test','test')]
        lines.append(f"| {row['method']} | {row['mse']:.8g} | {test['mse']:.8g} | {test['mae']:.8g} |")
    (root/'REPORT.md').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    plot(root,summary)
    finish(root,stamp)


def window_digest(data):
    digest=hashlib.sha256()
    for key in ('inputs','targets'):
        value=data[key].detach().cpu().contiguous().numpy()
        digest.update(str((value.shape,str(value.dtype))).encode()); digest.update(value.tobytes())
    for key in ('input_end_dates','target_dates'):
        digest.update(json.dumps(data[key],ensure_ascii=True).encode())
    return digest.hexdigest()


def paired_metrics(metrics):
    """Every pair uses its own explicit common (ticker,seed) set; no imputation."""
    index={(r['method'],r['ticker'],r['seed'],r['split']):r for r in metrics}
    methods=[m for m in c.cells() if any(r['method']==m for r in metrics)]
    detailed=[]; summary=[]
    for candidate,control in itertools.combinations(methods,2):
        for split in ('val','test'):
            keys=sorted({(t,s) for m,t,s,f in index if m==candidate and f==split}
                        & {(t,s) for m,t,s,f in index if m==control and f==split})
            if not keys: continue
            sample=[]
            for ticker,seed in keys:
                a,b=(index[m,ticker,seed,split] for m in (candidate,control))
                if a['window_sha256']!=b['window_sha256']: raise ValueError('Common-pair normalized windows differ')
                row=dict(candidate=candidate,control=control,ticker=ticker,seed=seed,split=split,
                    candidate_mse=a['mse'],control_mse=b['mse'],candidate_mae=a['mae'],control_mae=b['mae'],
                    difference=a['mse']-b['mse'],improvement_pct=improvement(a['mse'],b['mse']))
                sample.append(row); detailed.append(row)
            def result(part,seed):
                a,b=(float(np.mean([r[k] for r in part])) for k in ('candidate_mse','control_mse'))
                return dict(candidate=candidate,control=control,split=split,seed=seed,common_pairs=len(part),
                    candidate_mse=a,control_mse=b,difference=a-b,improvement_pct=improvement(a,b))
            total=result(sample,'all'); summary.append(total)
            for seed in c.SEEDS:
                part=[r for r in sample if r['seed']==seed]
                if part: summary.append(result(part,seed))
            stocks=collections.defaultdict(list)
            for row in sample: stocks[row['ticker']].append(row)
            complete_stocks=[part for part in stocks.values() if {r['seed'] for r in part}==set(c.SEEDS)]
            outcomes=[sign(np.mean([r['candidate_mse'] for r in part]),np.mean([r['control_mse'] for r in part])) for part in complete_stocks]
            total.update(stocks_with_all_seeds=len(outcomes),wins=sum(v=='win' for v in outcomes),
                         losses=sum(v=='loss' for v in outcomes),ties=sum(v=='tie' for v in outcomes))
    return detailed,summary


def interim(args,state):
    manifest=c.read(args.output/'manifest.json')
    jobs=c.tasks(args.output,args.names,'full')
    if (manifest['implementation_sha']!=args.sha or manifest['cohort_sha256']!=c.sha256(args.cohort)
            or manifest['tasks']!=jobs): raise ValueError('Intermediate report manifest/scope differs')
    selected={t['id']:state[t['id']] for t in jobs if t['id'] in state and confirmed(state[t['id']])}
    # Distinct output per invocation; no shared pointer, ledger, source or progress writes.
    root=args.output/'reports'/f'interim_{time.time_ns()}'
    root.mkdir(parents=True)
    coverage=[]; metrics=[]; reference={}
    for cell in c.cells():
        subset=[t for t in jobs if t['cell']==cell]
        coverage.append(dict(method=cell,completed=sum(t['id'] in selected for t in subset),expected=len(subset)))
    for row in selected.values():
        data=payload(row)
        for split in ('val','test'):
            current=data[split]; digest=window_digest(current)
            key=(row['ticker'],row['seed'],split)
            if reference.setdefault(key,digest)!=digest: raise ValueError(f'Incompatible completed windows: {key}')
            error=(current['predictions']-current['targets']).double()
            metrics.append(dict(method=row['cell'],ticker=row['ticker'],seed=row['seed'],split=split,
                mse=error.square().mean().item(),mae=error.abs().mean().item(),window_sha256=digest))
    pairs,summary=paired_metrics(metrics)
    for name,table in (('coverage',coverage),('per_run',metrics),('common_pairs',pairs),('paired_summary',summary)):
        write(root/(name+'.csv'),table)
    lines=['# Full-only intermediate snapshot',f'Completed verified slots: {len(selected)}/{len(jobs)}.',
        'Only atomically published completed records are read. Active/failed/pending fits are excluded. '
        'Each comparison uses its own common (ticker, seed) pairs; incomplete coverage is not a full-100 result. '
        'Pairs with unequal normalized inputs, targets or dates fail. Selection uses validation, never test.',
        '| Method | Completed | Expected |','| --- | ---: | ---: |']
    lines += [f"| {r['method']} | {r['completed']} | {r['expected']} |" for r in coverage]
    lines += ['','| Candidate | Control | Split | Common pairs | MSE difference | Improvement % |',
              '| --- | --- | --- | ---: | ---: | ---: |']
    for row in summary:
        if row['seed']=='all':
            pct=row['improvement_pct']
            lines.append(f"| {row['candidate']} | {row['control']} | {row['split']} | {row['common_pairs']} | {row['difference']:.8g} | {pct if pct is not None else 'undefined'} |")
    lines += ['','Seed means and common-pair counts: paired_summary.csv. '
        'Wins are computed only for stocks with all three paired seeds. '
        'Different pairwise rows may cover different stocks; do not rank their raw means as one common cohort. '
        'Definitive per-stock top-k: reports/price15_complete/REPORT.md after all 4500 price slots are complete.']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    finish(root,signature(args,selected))
    return root
