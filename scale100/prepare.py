"""Explicit repair of missing files using the pinned existing MiniLM notebook pipeline."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scale100 import common as c


def missing(args):
    # Existing libraries only. Never called by inventory/audit/smoke/queue.
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer
    specification=c.cohort(args.cohort); names=specification['tickers']
    actual={p.stem for p in args.data.glob('*.parquet')}
    if actual-set(names): raise ValueError('Unexpected Parquet files require inspection before repair')
    absent=sorted(set(names)-actual)
    if not absent: print('PREPARE no missing files'); return
    model_id='sentence-transformers/all-MiniLM-L6-v2'; revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
    encoder=SentenceTransformer(model_id,revision=revision)
    source=load_dataset('EXAONE-BI/FinTexTS',revision=specification['revision'])['train']
    source=source.filter(lambda row:row['ticker'] in absent)
    frame=source.to_pandas().reset_index(drop=True)
    groups={g:[f'{g}_category{i}' for i in range(1,6 if g in ('macro','sector') else 4)] for g in c.GROUPS[:-1]}
    groups['filing']=['filing_'+name for name in ('financialStatement','governanceRisks','overviewProduct','recentEventCatalyst','strategyMarketOps')]
    text=frame[[name for columns in groups.values() for name in columns]].apply(lambda values:values.str.strip().replace('',None))
    embeddings={}
    for column in text:
        present=text[column].notna().to_numpy(); values=np.zeros((len(frame),384),dtype=np.float32)
        if present.any(): values[present]=encoder.encode(text.loc[present,column].tolist(),batch_size=64,
            normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=True)
        embeddings[column]=values
    result=frame[['date','ticker','open','high','low','close']].copy()
    for group,columns in groups.items():
        total=np.zeros((len(frame),384),dtype=np.float32); count=np.zeros(len(frame),dtype=np.int32)
        for column in columns:
            present=text[column].notna().to_numpy(); total[present]+=embeddings[column][present]; count+=present
        averaged=np.zeros_like(total); np.divide(total,count[:,None],out=averaged,where=count[:,None]>0)
        result=pd.concat((result,pd.DataFrame(averaged,columns=[f'{group}_emb{i}' for i in range(384)])),axis=1)
    args.data.mkdir(parents=True,exist_ok=True); records=[]
    from scale100.inventory import frame_check
    for ticker in absent:
        rows=result[result['ticker']==ticker].sort_values('date').reset_index(drop=True)
        frame_check(rows,ticker,specification['rows_by_ticker'][ticker])
        target=args.data/(ticker+'.parquet'); temporary=args.data/(ticker+'.scale100.tmp')
        if target.exists() or temporary.exists(): raise FileExistsError('Refuse to replace an existing source/repair attempt')
        rows.to_parquet(temporary,index=False)
        os.link(temporary,target); temporary.unlink()  # link fails rather than overwriting a raced destination
        records.append(dict(ticker=ticker,path=str(target),sha256=c.sha256(target)))
    c.atomic(args.output/'embedding_repair.json',dict(dataset_revision=specification['revision'],encoder=model_id,
        encoder_revision=revision,normalize_embeddings=True,batch_size=64,group_aggregation='mean_present_categories',
        original_notebook_sha256=c.sha256(c.ROOT/'notebooks/prepare_embeddings.ipynb'),files=records))
