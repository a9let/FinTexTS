"""Original full-validation uniform/price ablation from verified saved forecasts."""
import csv
import itertools
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

import mean_uniform_audit as audit
from mean_uniform_windows import load_windows
from analyze_context_price_mean_lag_grid import historical_references

METRICS = ('val_mse','val_mae','test_mse','test_mae')


def write(path,rows):
    fields = list(dict.fromkeys(key for row in rows for key in row)) or ['status','reason']
    with path.open('x',encoding='utf-8-sig',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def label(window,lags=None):
    return f'mean{window}_uniform' if lags is None else audit.original.cell_name(window,lags)


def definitions():
    return [(label(w),w,None) for w in audit.WINDOWS] + [
        (label(w,l),w,l) for w in audit.WINDOWS for l in audit.original.LAG_SETS]


def collect(args,root):
    cache = audit.original.prior.ReplayCache(args.data)
    index,verification = audit.read_index(args.analysis_root)
    uniform_commit = (args.output/'code_commit.txt').read_text().strip()
    rows,runs,windows,hashes = [],{},{},{}
    directory = root/'windows'
    directory.mkdir()
    for name,window,lags in definitions():
        for ticker,seed in audit.original.PAIRS:
            record = dict(cell=name,window=window,lags=','.join(map(str,lags)) if lags else '',
                          group_weights='price_only' if lags else 'uniform',ticker=ticker,seed=seed,
                          status='partial',reason='',output='',**dict.fromkeys(METRICS))
            rows.append(record)
            try:
                if lags:
                    run = audit.inspect_control(args,window,lags,ticker,seed,cache,index,verification)
                else:
                    destination = args.output/'full'/name/ticker/f'seed{seed}'
                    run = audit.original.checked_run(destination,audit.CONFIGS[name],args.data,uniform_commit,ticker,seed,cache)
                payloads = {split:load_windows(run,split) for split in ('val','test')}
                record.update(status='full',output=run[0]['output'],
                              source_sha=run[1]['args']['code_commit'],checkpoint_sha256=run[2]['checkpoint_sha256'])
                for split,payload in payloads.items():
                    for metric in ('mse','mae'):
                        record[split+'_'+metric] = float(payload[metric].mean())
                    windows[name,ticker,seed,split] = payload
                    np.savez_compressed(directory/f'{name}_{ticker}_seed{seed}_{split}.npz',
                        inputs=payload['inputs'].numpy(),outputs=payload['outputs'].numpy(),
                        ground_truths=payload['ground_truths'].numpy(),
                        input_end_dates=np.asarray(payload['input_end_dates']),
                        target_dates=np.asarray(payload['target_dates']))
                runs[name,ticker,seed] = run
                output = Path(run[0]['output'])
                for filename in ('best_checkpoint.pt','summary.json','args.yaml','test_io.pt',
                                 'validation_prediction_components.csv','validation_io.pt'):
                    if (output/filename).exists():
                        hashes[str(output/filename)] = audit.original.shared.file_hash(output/filename)
            except audit.original.AUDIT_ERRORS as error:
                record.update(status='partial' if isinstance(error,(OSError,KeyError)) else 'mismatch',reason=str(error))
    return rows,runs,windows,hashes,cache


def paired(before,after,runs,windows):
    rows = []
    for ticker,seed in audit.original.PAIRS:
        row = dict(before=before,after=after,ticker=ticker,seed=seed,status='partial',reason='')
        rows.append(row)
        try:
            a,b = runs[before,ticker,seed],runs[after,ticker,seed]
            audit.original.compare_grid_runs(a,b)
            for split in ('val','test'):
                left,right = windows[before,ticker,seed,split],windows[after,ticker,seed,split]
                for key in ('input_end_dates','target_dates'):
                    if left[key]!=right[key]:
                        raise ValueError('Paired dates differ; no window intersection is permitted')
                for key in ('inputs','ground_truths'):
                    torch.testing.assert_close(left[key],right[key],rtol=0,atol=0)
                for metric in ('mse','mae'):
                    av,bv = float(left[metric].mean()),float(right[metric].mean())
                    row[split+'_'+metric+'_before'] = av
                    row[split+'_'+metric+'_after'] = bv
            row['status'] = 'full'
        except audit.original.AUDIT_ERRORS as error:
            row.update(status='partial' if isinstance(error,KeyError) else 'mismatch',reason=str(error))
    return rows


def delta(after,before):
    return 100*(after/before-1) if before else None


def classify(value,reference):
    if abs(value)<=1e-6+1e-4*abs(reference):
        return 'tie'
    return 'improved' if value<0 else 'worsened'


def summarize_pairs(rows):
    overall,tickers,seeds = [],[],[]
    for before,after in sorted({(r['before'],r['after']) for r in rows}):
        cohort = [r for r in rows if (r['before'],r['after'])==(before,after)]
        valid = len(cohort)==len(audit.original.PAIRS) and all(r['status']=='full' for r in cohort)
        status = 'full' if valid else 'mismatch' if any(r['status']=='mismatch' for r in cohort) else 'partial'
        base = dict(before=before,after=after,status=status)
        if not valid:
            overall.append(base)
            continue
        for ticker in audit.original.shared.TICKERS:
            stock = [r for r in cohort if r['ticker']==ticker]
            item = dict(base,ticker=ticker)
            for metric in METRICS:
                av = np.mean([r[metric+'_before'] for r in stock])
                bv = np.mean([r[metric+'_after'] for r in stock])
                item[metric+'_difference'] = float(bv-av)
                item[metric+'_delta_pct'] = delta(bv,av)
                item[metric+'_sign'] = classify(bv-av,av)
                item[metric+'_improved_seeds'] = sum(classify(r[metric+'_after']-r[metric+'_before'],r[metric+'_before'])=='improved' for r in stock)
            item['val_test_direction'] = ('same' if item['val_mse_sign']==item['test_mse_sign'] else 'different')
            tickers.append(item)
        for seed in audit.original.shared.SEEDS:
            stock = [r for r in cohort if r['seed']==seed]
            item = dict(base,seed=seed)
            for metric in METRICS:
                av,bv = (float(np.mean([r[metric+suffix] for r in stock])) for suffix in ('_before','_after'))
                item[metric+'_before'],item[metric+'_after'] = av,bv
                item[metric+'_difference'],item[metric+'_delta_pct'] = bv-av,delta(bv,av)
            seeds.append(item)
        for metric in METRICS:
            av,bv = (float(np.mean([r[metric+suffix] for r in cohort])) for suffix in ('_before','_after'))
            base[metric+'_before'],base[metric+'_after'] = av,bv
            base[metric+'_difference'],base[metric+'_delta_pct'] = bv-av,delta(bv,av)
            stocks = [r for r in tickers if r['before']==before and r['after']==after]
            for sign in ('improved','worsened','tie'):
                base[metric+'_'+sign+'_tickers'] = sum(r[metric+'_sign']==sign for r in stocks)
        base['same_val_test_direction_tickers'] = sum(r['val_test_direction']=='same' for r in tickers if r['before']==before and r['after']==after)
        overall.append(base)
    return overall,tickers,seeds


def block_interval(before,after,split,windows,block,draws=2000):
    values = {}
    for ticker,seed in audit.original.PAIRS:
        a,b = windows[before,ticker,seed,split],windows[after,ticker,seed,split]
        for date,value in zip(a['input_end_dates'],b['mse']-a['mse']):
            values.setdefault((ticker,date),[]).append(float(value))
    dates = sorted({date for _,date in values})
    matrix = np.full((len(audit.original.shared.TICKERS),len(dates)),np.nan)
    for i,ticker in enumerate(audit.original.shared.TICKERS):
        for j,date in enumerate(dates):
            if (ticker,date) in values:
                if len(values[ticker,date])!=3:
                    raise ValueError('Seed/date alignment is incomplete')
                matrix[i,j] = np.mean(values[ticker,date])
    length = min(block,len(dates))
    rng = np.random.default_rng(7)
    estimates = []
    for _ in range(0,draws,100):
        n = min(100,draws-len(estimates))
        starts = rng.integers(len(dates),size=(n,int(np.ceil(len(dates)/length))))
        indices = ((starts[:,:,None]+np.arange(length))%len(dates)).reshape(n,-1)[:,:len(dates)]
        samples = np.nanmean(np.nanmean(matrix[:,indices],axis=2),axis=0)
        if not np.isfinite(samples).all():
            raise ValueError('Bootstrap has unrepresented ticker dates')
        estimates.extend(samples.tolist())
    return dict(block=block,effective_block=length,draws=draws,seed=7,
                difference=float(np.nanmean(np.nanmean(matrix,axis=1))),
                ci025=float(np.quantile(estimates,.025)),ci975=float(np.quantile(estimates,.975)))


def analyze(args,implementation_sha):
    root = args.output/'diagnostics'/args.report_name
    archive_path = root.parent/(root.name+'.zip')
    if root.exists() or archive_path.exists():
        raise FileExistsError('Report/archive exists; choose another --report-name')
    root.mkdir(parents=True)
    rows,runs,windows,hashes,cache = collect(args,root)
    cells,by_ticker,by_seed = [],[],[]
    for name,window,lags in definitions():
        selected = [r for r in rows if r['cell']==name]
        valid = len(selected)==len(audit.original.PAIRS) and all(r['status']=='full' for r in selected)
        status = 'full' if valid else 'mismatch' if any(r['status']=='mismatch' for r in selected) else 'partial'
        row = dict(cell=name,window=window,lags=','.join(map(str,lags)) if lags else 'unused',
                   group_weights='price_only' if lags else 'uniform',status=status)
        row.update({metric:float(np.mean([r[metric] for r in selected])) if valid else None for metric in METRICS})
        for metric in METRICS:
            row[metric+'_seed_sample_std'] = (float(np.std([
                np.mean([r[metric] for r in selected if r['seed']==seed])
                for seed in audit.original.shared.SEEDS],ddof=1)) if valid else None)
        cells.append(row)
        if valid:
            for key,labels,target in (('ticker',audit.original.shared.TICKERS,by_ticker),('seed',audit.original.shared.SEEDS,by_seed)):
                for value in labels:
                    cohort = [r for r in selected if r[key]==value]
                    target.append(dict(cell=name,**{key:value},**{metric:float(np.mean([r[metric] for r in cohort])) for metric in METRICS}))
    comparisons = [(label(w,l),label(w)) for w in audit.WINDOWS for l in audit.original.LAG_SETS]
    comparisons += [(label(a),label(b)) for a,b in itertools.combinations(audit.WINDOWS,2)]
    pairs = [r for a,b in comparisons for r in paired(a,b,runs,windows)]
    overall,stocks,seeds = summarize_pairs(pairs)
    intervals = []
    for row in overall:
        for split,block in itertools.product(('val','test'),(10,20,40)):
            result = dict(before=row['before'],after=row['after'],split=split,block=block,status=row['status'],reason='')
            if row['status']=='full':
                try:
                    result.update(block_interval(row['before'],row['after'],split,windows,block))
                except (KeyError,ValueError) as error:
                    result.update(status='partial',reason=str(error))
            intervals.append(result)
    baseline_controls = {}
    for ticker,seed in audit.original.PAIRS:
        candidate = runs.get((label(20,(1,5)),ticker,seed))
        if candidate:
            baseline_controls[ticker,seed] = candidate
    references = historical_references(cache,baseline_controls,args.baseline_root,
                                      audit.original.RUNS/'context_price_mean5_10_v1')
    references = [r for r in references if r['variant']=='original_baseline']
    for filename,table in (('cells',cells),('per_run',rows),('per_ticker',by_ticker),('per_seed',by_seed),
                           ('paired_runs',pairs),('paired_tickers',stocks),('paired_seeds',seeds),
                           ('paired_overall',overall),('block_intervals',intervals),('historical_baseline',references)):
        write(root/(filename+'.csv'),table)
    winner = min(cells,key=lambda row:row['val_mse'])['cell'] if all(r['status']=='full' for r in cells) else None
    manifest = dict(base_sha=audit.BASE_SHA,implementation_sha=implementation_sha,test_previously_inspected=True,
                    artifact_hashes=hashes,validation_winner=winner,
                    baseline_note='Original baseline artifacts only; partial historical evidence remains partial.',
                    confidence_note='Conditional on these stocks/models; validation selected checkpoints and test was previously inspected.')
    (root/'provenance.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    plot_cells(root,cells)
    lines = ['# Mean — равные и ценовые веса групп','',
             '20 ячеек: пять uniform и 15 сохранённых price_only. '
             'Δ%=100×(uniform/price−1), минус означает снижение ошибки.',
             'Внутри uniform before — меньшее окно, after — большее. '
             'Акции и seed имеют равный вес. Полный validation-2022 использован для выбора checkpoint.',
             'test_previously_inspected=true. Интервалы исследовательские и условны на текущем пуле моделей.',
             '| Ячейка | Val MSE | Val MAE | Test MSE | Test MAE | Сверка |',
             '| --- | --- | --- | --- | --- | --- |']
    for row in cells:
        values = ['—' if row[m] is None else f'{row[m]:.8f}' for m in METRICS]
        lines.append('| '+' | '.join([row['cell'],*values,row['status']])+' |')
    lines += ['',f'Выбор по validation: {winner or "ожидает полной сверки всех ячеек"}.',
              'Основные абляции и эффект окна находятся в paired_overall.csv. '
              'Знаки по акциям, совпадение val/test и устойчивость по seed находятся в paired_tickers.csv.',
              'Bootstrap: seed сначала усредняются внутри ticker/date; общие временные блоки '
              'по акциям, основной блок20, чувствительность10/40, 2000 выборок, seed7. '
              'Неполные пары не пересекаются и отмечаются partial/mismatch.',
              'Исходный baseline показан отдельно с фактическим статусом исторической сверки. '
              'Q1-переобученные baseline и эксперты не используются.',
              '![Val/Test](cells.png)']
    (root/'REPORT.md').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    with zipfile.ZipFile(archive_path,'x',compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob('*')):
            if path.is_file():
                archive.write(path,str(path.relative_to(root)))
    print(f'REPORT {root/"REPORT.md"}\nARCHIVE {archive_path}',flush=True)


def plot_cells(root,cells):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(12,5),tight_layout=True)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1,2)
    for axis,metric in zip(axes,('val_mse','test_mse')):
        for lags in (None,*audit.original.LAG_SETS):
            chosen = [r for r in cells if r['cell'] in [label(w,lags) for w in audit.WINDOWS]]
            axis.plot([r['window'] for r in chosen],[r[metric] if r[metric] is not None else np.nan for r in chosen],
                      marker='o',label='uniform' if lags is None else str(lags))
        axis.set(xlabel='Text window rows',ylabel=metric)
        axis.legend()
    fig.savefig(root/'cells.png',dpi=140)
