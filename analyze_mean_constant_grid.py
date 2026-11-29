"""Full-validation uniform/constant/price ablation from verified saved forecasts."""
import csv
import itertools
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

import mean_constant_audit as audit
from mean_constant_artifacts import resolve_constant, verify_constant_weights
import analyze_mean_uniform_grid as base
from mean_uniform_windows import load_windows
from analyze_context_price_mean_lag_grid import historical_references

METRICS = ('val_mse','val_mae','test_mse','test_mae')


write = base.write
delta = base.delta
classify = base.classify
summarize_pairs = base.summarize_pairs


def label(window,lags=None):
    if lags=='constant':
        return f'mean{window}_constant'
    return f'mean{window}_uniform' if lags is None else audit.original.cell_name(window,lags)


def definitions():
    return [(label(w),w,None) for w in audit.WINDOWS] + [(label(w,'constant'),w,'constant') for w in audit.WINDOWS] + [
        (label(w,l),w,l) for w in audit.WINDOWS for l in audit.original.LAG_SETS]


def collect(args,root):
    from mean_constant_tables import collect_runs
    return collect_runs(args,root)


def paired(before,after,runs,windows):
    rows = base.paired(before,after,runs,windows)
    for row in rows:
        if row['status']!='full':
            continue
        for metric in METRICS:
            a,b = row[metric+'_before'],row[metric+'_after']
            row[metric+'_difference'],row[metric+'_delta_pct'] = b-a,delta(b,a)
            row[metric+'_sign'] = classify(b-a,a)
        row['val_test_direction'] = 'same' if row['val_mse_sign']==row['test_mse_sign'] else 'different'
    return rows


def block_interval(before,after,split,windows,block,draws=2000):
    calendars = [windows[before,ticker,seed,split]['input_end_dates'] for ticker,seed in audit.original.PAIRS]
    if any(dates!=calendars[0] for dates in calendars[1:]):
        raise ValueError('Joint date block bootstrap requires complete identical ticker/seed calendars; no silent intersection')
    return base.block_interval(before,after,split,windows,block,draws)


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
        valid = len(selected)==30 and all(r['status']=='full' for r in selected)
        status = 'full' if valid else 'mismatch' if any(r['status']=='mismatch' for r in selected) else 'partial'
        row = dict(cell=name,window=window,lags=','.join(map(str,lags)) if isinstance(lags,tuple) else 'unused',
                   group_weights='price_only' if isinstance(lags,tuple) else 'learnable_constant' if lags else 'uniform',status=status)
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
    comparisons = [(label(w),label(w,'constant')) for w in audit.WINDOWS]
    comparisons += [(label(w,'constant'),label(w,l)) for w in audit.WINDOWS for l in audit.original.LAG_SETS]
    comparisons += [(label(w),label(w,l)) for w in audit.WINDOWS for l in audit.original.LAG_SETS]
    comparisons += [(label(a,'constant'),label(b,'constant')) for a,b in itertools.combinations(audit.WINDOWS,2)]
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
    from mean_constant_tables import extra_tables
    extra_tables(root,rows,runs,windows,comparisons)
    winner = min(cells,key=lambda row:row['val_mse'])['cell'] if all(r['status']=='full' for r in cells) else None
    manifest = dict(base_sha=audit.BASE_SHA,implementation_sha=implementation_sha,test_previously_inspected=True,
                    artifact_hashes=hashes,validation_winner=winner,
                    baseline_note='Original baseline artifacts only; partial historical evidence remains partial.',
                    confidence_note='Conditional on these stocks/models; validation selected checkpoints and test was previously inspected.')
    (root/'provenance.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    plot_cells(root,cells)
    lines = ['# Mean — uniform, обучаемые постоянные и ценовые веса групп','',
             '25 ячеек: пять uniform, пять learnable_constant и 15 сохранённых price_only. '
             'Δ%=100×(candidate/control−1), минус означает снижение ошибки.',
             'Внутри constant before — меньшее окно, after — большее. '
             'Акции и seed имеют равный вес. Полный validation-2022 использован для выбора checkpoint.',
             'test_previously_inspected=true. Интервалы исследовательские и условны на текущем пуле моделей.',
             '| Ячейка | Val MSE | Val MAE | Test MSE | Test MAE | Сверка |',
             '| --- | --- | --- | --- | --- | --- |']
    for row in cells:
        values = ['—' if row[m] is None else f'{row[m]:.8f}' for m in METRICS]
        lines.append('| '+' | '.join([row['cell'],*values,row['status']])+' |')
    lines += ['',f'Выбор по validation: {winner or "ожидает полной сверки всех ячеек"}.',
              'Основные абляции и эффект окна constant находятся в paired_overall.csv. '
              'Знаки по акциям, совпадение val/test и устойчивость по seed находятся в paired_tickers.csv.',
              'Bootstrap: seed сначала усредняются внутри ticker/date; общие временные блоки '
              'по акциям, основной блок20, чувствительность10/40, 2000 выборок, seed7. '
              'Неполные пары не пересекаются и отмечаются partial/mismatch.',
              'Исходный baseline показан отдельно с фактическим статусом исторической сверки. '
              'Q1-переобученные baseline и эксперты не используются.',
              'Кварталы включают только окна со всеми тремя target_dates внутри квартала; '
              'число пограничных исключений записано в quarter_windows.csv. '
              'Веса constant и их разброс — constant_weights.csv и constant_weight_spread.csv.',
              'Вес группы не равен полезности и не определяет направление прогноза. '
              'Для price gate: log(a_g/a_k)=(b_g-b_k)+(A_g-A_k)*x. '
              'Признаки x — разности нормализованных OHLC, не процентные доходности. '
              'Причинные выводы о новостях из этого эксперимента не следуют.',
              'Price-диагностика по датам сохраняет реальные веса, выходы голов и подписанные '
              'вклады alpha*a_g*d_g,h. Если её нет, используйте явный export-price; '
              'этот supplemental экспорт не повышает статус исторического provenance.',
              '![Val/Test](cells.png)', '![Constant weights](constant_weights.png)']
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
        for lags in (None,'constant',*audit.original.LAG_SETS):
            chosen = [r for r in cells if r['cell'] in [label(w,lags) for w in audit.WINDOWS]]
            axis.plot([r['window'] for r in chosen],[r[metric] if r[metric] is not None else np.nan for r in chosen],
                      marker='o',label='uniform' if lags is None else str(lags))
        axis.set(xlabel='Text window rows',ylabel=metric)
        axis.legend()
    fig.savefig(root/'cells.png',dpi=140)
