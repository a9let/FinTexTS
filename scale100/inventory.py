"""Validate the prepared cohort and exact existing Dataset_Custom windows on server."""
from pathlib import Path

import numpy as np
import pandas as pd

from scale100.common import GROUPS,sha256,cohort,atomic


def frame_check(frame,ticker,expected_rows=None):
    required=['date','ticker','open','high','low','close']+[f'{g}_emb{i}' for g in GROUPS for i in range(384)]
    if frame.columns.duplicated().any(): raise ValueError('Duplicate columns')
    missing=sorted(set(required)-set(frame.columns))
    if missing: raise ValueError(f'{ticker}: missing schema columns {missing[:12]}')
    for group in GROUPS:
        observed={name for name in frame.columns if isinstance(name,str) and name.startswith(group+'_emb') and name[len(group)+4:].isdigit()}
        if observed!={f'{group}_emb{i}' for i in range(384)}:
            raise ValueError(f'{ticker}: expected exactly 384 embedding dimensions for {group}')
    if set(frame['ticker'].dropna())!={ticker} or frame['ticker'].isna().any(): raise ValueError('Ticker identity mismatch')
    dates=pd.to_datetime(frame['date'])
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError('Dates must be unique and ordered')
    if expected_rows is not None and len(frame)!=expected_rows:
        raise ValueError(f'Prepared rows {len(frame)} differ from official source {expected_rows}; inspect embedding manifest')
    price=frame[['open','high','low','close']].to_numpy(dtype=np.float64)
    if not np.isfinite(price).all() or (price<=0).any() or (price[:,1]<price[:,2]).any():
        raise ValueError('Invalid OHLC values')
    text=frame[[f'{g}_emb{i}' for g in GROUPS for i in range(384)]].to_numpy(dtype=np.float32)
    if np.isinf(text).any(): raise ValueError('Infinite embeddings')
    return dict(rows=len(frame),first_date=str(dates.min().date()),last_date=str(dates.max().date()),
                text_nan_values=int(np.isnan(text).sum()),groups=list(GROUPS),embedding_size=384)


def run(args):
    from scale100.common import ROOT,FULL_CODE,worker
    full_only=getattr(args,'scope','all')=='full'
    BASE_DATASET_SHA256='cb25a4d444fbe158fa4338215ef0eefe338448b0ef8284b2d7c0e78151a4758f'
    if not full_only:
        from mean_router_experiment import datasets
        from forecasting_task.mean_router_protocol import evidence
    import hashlib
    for code in (ROOT,FULL_CODE):
        source=(code/'forecasting_task/data_provider/dataset.py').read_bytes().replace(b'\r\n',b'\n')
        if hashlib.sha256(source).hexdigest()!=BASE_DATASET_SHA256:
            raise ValueError('Original Dataset_Custom TRAIN/test/scaler source was modified')
    from types import SimpleNamespace
    names=cohort(args.cohort)['tickers']
    actual=sorted(p.stem for p in args.data.glob('*.parquet'))
    if actual!=names:
        record=dict(status='blocked',missing=sorted(set(names)-set(actual)),extra=sorted(set(actual)-set(names)),
                    reason='Prepared Parquet cohort differs from pinned official source; run explicit prepare-missing only after inspection')
        atomic(args.output/'inventory.json',record)
        raise ValueError(str(record))
    result=[]
    specification=cohort(args.cohort)
    if full_only:
        replay=worker('scale100.full_worker',dict(action='inventory',data=str(args.data),names=names,
            implementation_sha=args.sha,cohort_file=str(args.cohort)),full=True,log=args.output/'logs/inventory_full.log')
    for ticker in names:
        path=args.data/(ticker+'.parquet'); row=dict(ticker=ticker,status='full',reason='')
        try:
            row.update(frame_check(pd.read_parquet(path),ticker,specification['rows_by_ticker'][ticker]))
            if full_only:
                row.update(replay[ticker],parquet_sha256=sha256(path))
                result.append(row)
                print(f'INVENTORY {ticker} full',flush=True)
                continue
            config=SimpleNamespace(seq_len=64,label_len=16,pred_len=3,batch_size=32,used_col_prefixes=list(GROUPS),
                                   data_path=ticker+'.parquet',text_window=40)
            ds=datasets(config,args.data); reference=evidence(ds)
            config.text_window=80; extended=datasets(config,args.data)
            if evidence(extended)!=reference: raise ValueError('W80 changed original price windows, dates, scaler or targets')
            row.update(parquet_sha256=sha256(path),evidence=reference,
                       extended_text_evidence={s:d.extended_text_evidence() for s,d in extended.items()},
                       train_batches=len(ds['train'])//32)
            if not row['train_batches']: raise ValueError('No original full TRAIN batch')
        except (OSError,ValueError,TypeError,KeyError) as error:
            row.update(status='blocked',reason=str(error))
        result.append(row)
        print(f'INVENTORY {ticker} {row["status"]} {row["reason"]}',flush=True)
    value=dict(cohort_sha256=sha256(args.cohort),data_root=str(args.data),records=result,
               tickers=len(names),status='full' if all(r['status']=='full' for r in result) else 'blocked')
    atomic(args.output/'inventory.json',value)
    if value['status']!='full': raise ValueError('Inventory blocked; see inventory.json')
    return value
