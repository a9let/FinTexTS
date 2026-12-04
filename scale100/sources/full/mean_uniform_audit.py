"""Read-only resolution and verification of original full-validation mean controls."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import mean_lag_grid_audit as original
from forecasting_task.experiment_evidence import common_initialization
from forecasting_task.models.GroupText import TEXT_GROUPS, build_text_model

BASE_SHA = 'da3cbe771cd8329943d4321a492bfa07c8ffa316'
WINDOWS = (10,20,40,60,80)
RESULTS = original.RUNS/'context_price_mean_uniform_grid_10_v1'
ANALYSIS = original.RUNS/'mean_saved_analysis_v1'
PRICE = original.RESULTS
EXTENSION = original.RUNS/'context_price_mean_lag_grid_extension_10_v1'
CONFIGS = {f'mean{w}_uniform':dict(original.configuration(original.MEAN_GRID,32,w,'uniform'),price_gate_lags=[1,5])
           for w in WINDOWS}


def json_read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_index(root):
    path = root/'tables'/'per_run.csv'
    if not path.exists():
        return {},{}
    with path.open(encoding='utf-8-sig',newline='') as handle:
        rows = list(csv.DictReader(handle))
    result = {}
    expected = {(w,','.join(map(str,l)),t,s) for w in WINDOWS for l in original.LAG_SETS for t,s in original.PAIRS}
    for row in rows:
        key = (int(row['window']),row['lags'].replace(' ',''),row['ticker'],int(row['seed']))
        if key in result:
            raise ValueError('Duplicate original per_run entry')
        result[key] = row
    if not set(result).issubset(expected) or (not __import__('os').environ.get('FINTEXTS_COHORT_FILE') and set(result)!=expected):
        raise ValueError('Original analysis index does not identify all 450 price runs')
    checks = {}
    verification = root/'tables'/'verification.csv'
    if verification.exists():
        with verification.open(encoding='utf-8-sig',newline='') as handle:
            for row in csv.DictReader(handle):
                key = (int(row['window']),row['lags'].replace(' ',''),row['ticker'],int(row['seed']))
                if key in checks:
                    raise ValueError('Duplicate verification entry')
                checks[key] = row
        if set(checks)!=set(result):
            raise ValueError('Historical verification index is incomplete')
    return result,checks


def resolve_control(args,window,lags,ticker,seed,index):
    key = window,','.join(map(str,lags)),ticker,seed
    root = args.price_root if window<=40 else args.extension_root
    output = root/'full'/original.cell_name(window,lags)/ticker/f'seed{seed}'/'output'
    if window==20 and tuple(lags)==(1,5):
        decision = original.decisions(args.price_root)
        if decision is None:
            if key not in index:
                raise ValueError('Missing recorded reuse/matched decision and per_run source for mean20/[1,5]')
            output = Path(index[key]['output'])
        elif decision['source']=='historical':
            matches = [r for r in decision['records'] if r['ticker']==ticker and int(r['seed'])==seed]
            if len(matches)!=1 or matches[0]['status']!='full':
                raise ValueError('Missing or ambiguous normal-only source evidence')
            output = Path(matches[0]['path'])/'output'
        elif decision['source']!='matched':
            raise ValueError('Unknown mean20 control decision')
    if key in index:
        recorded = Path(index[key]['output'])
        if recorded.resolve()!=output.resolve():
            raise ValueError(f'Analysis index disagrees with original manifest/audit source: {recorded} / {output}')
        output = recorded
    return output


def inspect_control(args,window,lags,ticker,seed,cache,index,verification):
    output = resolve_control(args,window,lags,ticker,seed,index)
    key = window,','.join(map(str,lags)),ticker,seed
    metadata = json_read(output/'summary.json')
    saved = torch.load(output/'best_checkpoint.pt',map_location='cpu',weights_only=True)
    config_args = saved['args']
    if config_args.get('selection_protocol','original')!='original' or 'expert_selection_period' in config_args:
        raise ValueError('Q1-selected controls cannot be used in the original mean ablation')
    historical = config_args.get('text_family')=='xtime_group'
    config = (original.NORMAL if historical else
              dict(original.configuration(original.MEAN_GRID,32,window,'price_only'),price_gate_lags=list(lags)))
    if historical and (window!=20 or tuple(lags)!=(1,5)):
        raise ValueError('normal-only is eligible solely for mean20/[1,5]')
    commit = config_args['code_commit']
    expected_commit = (original.BASE_COMMIT if historical else
                       (args.price_root if window<=40 else args.extension_root).joinpath('code_commit.txt').read_text().strip())
    if commit!=expected_commit:
        raise ValueError('Control source code SHA differs from the original queue record')
    verified = verification.get(key)
    if verified:
        if verified.get('status')!='ok':
            raise ValueError('Original verification table reports a failure')
        for name,column in (('summary.json','summary_sha256'),('args.yaml','args_sha256')):
            if not verified.get(column):
                raise ValueError('Original verification has a missing digest')
            if original.shared.file_hash(output/name)!=verified[column]:
                raise ValueError('Historical table/source artifact digest mismatch')
    result = original.checked_run(output.parent,config,args.data,commit,ticker,seed,cache,historical=historical)
    if key in index:
        for metric,column in (('best_val_mse','val_mse'),('best_test_mse','test_mse'),('best_test_mae','test_mae')):
            if not np.isclose(float(index[key][column]),metadata[metric],rtol=1e-5,atol=1e-7):
                raise ValueError('Historical numeric index does not reproduce original summary')
    return result


def initialized_uniform(control,window):
    _,metadata,proof = control
    config = dict(metadata['args']['text_model_config'])
    config.pop('kd_beta',None)
    config.update(text_family=original.MEAN_GRID,family_hidden_size=32,text_window=window,
                  group_weight_condition='uniform',price_gate_lags=[1,5])
    from forecasting_task.models.GroupGateExperiment import experiment_structure
    config['temporal_pool_structure'] = experiment_structure(original.MEAN_GRID,32,window,'uniform')
    with torch.random.fork_rng(devices=[]),original.execution_device(torch.device('cpu')):
        torch.random.default_generator.manual_seed(metadata['args']['seed'])
        film = original.film_module.Model(SimpleNamespace(**metadata['args']))
        text = build_text_model(config,metadata['args']['group_weight_mode'])
        initial = common_initialization(film,text)
    for key in ('film_sha256','heads_sha256'):
        if initial[key]!=proof['initialization'][key]:
            raise ValueError('Uniform common initialization differs from the original price control')
    if initial['price_gate_sha256'] is not None:
        raise ValueError('Uniform still has trainable price gate parameters')
    return initial


def preflight(args):
    cache = original.prior.ReplayCache(args.data)
    index,verification = read_index(args.analysis_root)
    records = []
    for window in WINDOWS:
        for lags in original.LAG_SETS:
            for ticker,seed in original.PAIRS:
                row = dict(window=window,lags=','.join(map(str,lags)),ticker=ticker,seed=seed,
                           status='partial',reason='',output='')
                try:
                    control = inspect_control(args,window,lags,ticker,seed,cache,index,verification)
                    initial = initialized_uniform(control,window)
                    row.update(status='full',output=control[0]['output'],
                               checkpoint_sha256=control[2]['checkpoint_sha256'],
                               source_sha=control[1]['args']['code_commit'],
                               planned_uniform_initialization=initial,
                               control_initialization=control[2]['initialization'],
                               source_data_evidence=control[2]['source'],
                               window_evidence=control[1]['evidence'],
                               scaler={k:v.tolist() for k,v in control[1]['scaler'].items()})
                except original.AUDIT_ERRORS as error:
                    row.update(reason=str(error),status='partial' if isinstance(error,(OSError,KeyError)) else 'mismatch')
                records.append(row)
                if row['status']!='full':
                    print(f'CONTROL {row["status"]} W={window} lags={lags} {ticker}/seed{seed}: {row["reason"]}',flush=True)
    return records
