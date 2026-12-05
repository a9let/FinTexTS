"""Original Dataset_Custom and BaselineDataset; no new window or scaling policy."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from film10 import common as c
from forecasting_task.data_provider.context_novelty import get_context_novelty_dataloader
from forecasting_task.experiment_evidence import source_data_evidence
from forecasting_task.window_evidence import window_evidence,SPLIT_POLICY


def datasets(config,data,ticker):
    result={}; loaders={}
    for split in ('train','val','test'):
        ds,loader=get_context_novelty_dataloader(batch_size=config['batch_size'],seq_len=config['seq_len'],
            label_len=config['label_len'],pred_len=config['pred_len'],flag=split,used_col_prefixes=list(c.GROUPS),
            root_path=str(data),data_path=ticker+'.parquet',include_calendar_days=True,
            matched_baseline=config['mode']=='original_baseline')
        if config['num_workers']!=loader.num_workers:
            loader=DataLoader(ds,batch_size=config['batch_size'],shuffle=split=='train',
                              drop_last=split=='train',num_workers=config['num_workers'])
        if not len(ds) or not len(loader): raise ValueError('Insufficient original windows/batches: '+split)
        result[split]=ds; loaders[split]=loader
    return result,loaders


def evidence(ds):
    scaler={name:getattr(ds['train'].scaler,name+'_').tolist() for name in ('mean','scale','var')}
    for split in ds:
        if any(getattr(ds[split].scaler,name+'_').tolist()!=scaler[name] for name in scaler): raise ValueError('Split scaler differs')
    return dict(windows={k:window_evidence(v) for k,v in ds.items()},source=source_data_evidence(ds),
                scaler=scaler,split_policy=SPLIT_POLICY)


def dates(ds):
    return dict(sample_indices=list(range(len(ds))),input_end_dates=[ds.window_end_date(i) for i in range(len(ds))],
        target_dates=[[str(d) for d in ds.row_dates[i+ds.seq_len:i+ds.seq_len+ds.pred_len]] for i in range(len(ds))])


def preflight(data,results,implementation,previous_override=None):
    c.verify_base()
    records=[]
    from scale100.inventory import frame_check
    for ticker in c.TICKERS:
        path=Path(data)/(ticker+'.parquet')
        if not path.is_file(): raise FileNotFoundError(f'Missing selected FiLM10 parquet: {path}')
        frame=pd.read_parquet(path); schema=frame_check(frame,ticker)
        cfg=c.config('original_baseline'); ds,_=datasets(cfg,data,ticker); proof=evidence(ds)
        other,_=datasets(c.config('gate',40,32),data,ticker)
        if evidence(other)!=proof: raise ValueError('Baseline/attention price windows, dates, source or scaler differ')
        if any(d<'2023-01-01' for row in dates(ds['test'])['target_dates'] for d in row): raise ValueError('Test target overlap')
        if any(not ('2022-01-01'<=d<'2023-01-01') for row in dates(ds['val'])['target_dates'] for d in row):
            raise ValueError('Validation target outside original 2022 split')
        record=dict(ticker=ticker,parquet_sha256=c.sha256(path),schema=schema,evidence=proof,
            presence_by_split={s:(np.abs(v.base.data_text_x.astype(np.float32)).sum(-1)>=1e-6).mean(0).tolist() for s,v in ds.items()},
            baseline_pooling_sha256={s:hashlib.sha256(v.baseline_text.astype('<f4').tobytes()).hexdigest() for s,v in ds.items()})
        records.append(record)
        print('PREFLIGHT',ticker,'TRAIN',len(ds['train']),'VAL',len(ds['val']),'TEST',len(ds['test']),'OK',flush=True)
    value=dict(protocol=c.PROTOCOL,model_type='FiLM',tickers=list(c.TICKERS),seeds=list(c.SEEDS),
        inherited_FINTEXTS_COHORT_FILE=previous_override,resolved_cohort_file=str(c.COHORT),
        resolved_cohort_sha256=c.sha256(c.COHORT),resolved_tickers=list(c.TICKERS),
        data=str(Path(data).resolve()),extra_parquet_allowed=sorted(p.stem for p in Path(data).glob('*.parquet') if p.stem not in c.TICKERS),
        base_sha=c.BASE_SHA,implementation_sha=implementation,unchanged_files=c.verify_base(),records=records)
    c.atomic(Path(results)/'protocol'/('preflight_'+c.series()+'.json'),value)
    return value


def check_preflight(data,results):
    value=c.read(Path(results)/'protocol'/('preflight_'+c.series()+'.json'))
    if value['tickers']!=list(c.TICKERS) or value['unchanged_files']!=c.verify_base(): raise ValueError('Preflight code/cohort differs')
    for row in value['records']:
        if c.sha256(Path(data)/(row['ticker']+'.parquet'))!=row['parquet_sha256']: raise ValueError('Data changed: '+row['ticker'])
    return value
