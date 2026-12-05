"""Pinned scientific settings and provenance, independent of inherited cohort overrides."""
import contextlib
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
BASE_SHA='951b87dad96848b73ed93b3e40ae46c22f924a90'
HISTORICAL_SHA='db35a2dde547422b63a53c47a34a607a88ae18e3'
PROTOCOL='film10_news_price_v1_independent_train_generator'
COHORT=ROOT/'film10/cohort.json'
TICKERS=('AAPL','ABBV','ABT','ACN','ADBE','ADI','AMAT','AMD','AMGN','AMZN')
GROUPS=('macro','sector','targetCompany','relatedCompany','filing')
CHANNELS=('open','high','low','close')
SEEDS=(7,17,27)
WINDOWS=(10,20,40)
DIMS=(4,16,32)
MODES=('original_baseline','gate','head')
CONTROLS=('uniform_last','price_only_last')
DATA=Path('/auto/datasets/kondyurin/FinTexTS/minilm_reproduction_v1/fintexts')
RESULTS=DATA.parents[1]/'runs/film10_news_price_attention_v1'
SETTINGS=dict(task_name='short_term_forecast',model_type='FiLM',seq_len=64,label_len=16,pred_len=3,
    enc_in=4,dec_in=4,c_out=4,batch_size=32,lr=.001,weight_decay=0.,num_epoch=50,patience=10,
    text_num_layers=1,text_hidden_size=64,text_weight=.1,fixed_alpha=.1,fusion_mode='blend',
    e_layers=2,d_layers=2,d_model=64,dropout=.1,output_attention=False,ratio=.5,
    used_col_prefixes=list(GROUPS),sampling_policy='independent_train_generator',
    group_gate='context_price_only',text_temporal_pool='last',num_workers=1,
    optimizer='Adam',scheduler=None,test_evaluation='every_epoch_diagnostic_only',
    eval_shuffle=False,eval_drop_last=False,train_shuffle=True,train_drop_last=True)


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda:stream.read(1024*1024),b''): h.update(part)
    return h.hexdigest()


def source_sha256(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n',b'\n')).hexdigest()


def atomic(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    # Distinct temporary names also allow independent report writers.
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,delete=False) as handle:
        json.dump(value,handle,indent=2,ensure_ascii=False,allow_nan=False); handle.write('\n'); temporary=handle.name
    replace(temporary,path)


def replace(source,destination):
    """Atomic publication, with bounded Windows sharing-lock retries (no delete fallback)."""
    for attempt in range(8):
        try:
            os.replace(source,destination)
            return
        except PermissionError:
            if os.name!='nt' or attempt==7: raise
            time.sleep(min(.025*(2**attempt),.2))


def pin(path,value):
    if Path(path).exists():
        if read(path)!=value: raise ValueError(f'Pinned configuration differs; preserved: {path}')
    else: atomic(path,value)


@contextlib.contextmanager
def cohort_environment():
    value=read(COHORT)
    if (value.get('tickers')!=list(TICKERS) or value.get('seeds')!=list(SEEDS)
            or value.get('groups')!=list(GROUPS) or value.get('model_type')!='FiLM'):
        raise ValueError('FiLM10 cohort manifest was changed')
    previous=os.environ.get('FINTEXTS_COHORT_FILE')
    os.environ['FINTEXTS_COHORT_FILE']=str(COHORT)
    try: yield previous
    finally:
        if previous is None: os.environ.pop('FINTEXTS_COHORT_FILE',None)
        else: os.environ['FINTEXTS_COHORT_FILE']=previous


def series():
    value=read(ROOT/'film10/variant.json')['series']
    if value not in ('baseline','gate','head'): raise ValueError('Unknown branch series')
    return value


def implementation():
    package=ROOT/'FILM10_BUILD.json'
    sha=os.environ.get('CODE_COMMIT') or (read(package)['implementation_sha'] if package.exists() else
        subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip())
    if len(sha)!=40 or any(ch not in '0123456789abcdef' for ch in sha): raise ValueError('Full lowercase CODE_COMMIT SHA required')
    if package.exists():
        build=read(package)
        if build['implementation_sha']!=sha: raise ValueError('CODE_COMMIT differs from package')
        for name,digest in build['files'].items():
            if sha256(ROOT/name)!=digest: raise ValueError('Packaged file changed: '+name)
    return sha


def computation_hashes():
    files=[*(ROOT/'film10'/name for name in ('common.py','data.py','training.py','diagnostics.py')),ROOT/'forecasting_task/models/NewsPriceAttention.py',
        ROOT/'forecasting_task/run.py',ROOT/'forecasting_task/models/FiLM.py',
        ROOT/'forecasting_task/data_provider/dataset.py',ROOT/'forecasting_task/data_provider/context_novelty.py',
        ROOT/'forecasting_task/models/GroupText.py',ROOT/'forecasting_task/mean_router_protocol.py',
        ROOT/'forecasting_task/window_evidence.py',ROOT/'forecasting_task/experiment_evidence.py',
        *sorted((ROOT/'forecasting_task/layers').glob('*.py'))]
    return {str(p.relative_to(ROOT)).replace('\\','/'):source_sha256(p) for p in files}


def verify_base():
    expected=read(ROOT/'film10/source_audit.json')['unchanged_files']
    for name,digest in expected.items():
        if source_sha256(ROOT/name)!=digest: raise ValueError('Pinned FiLM/data/training implementation changed: '+name)
    return expected


def config(mode,window=20,d_qk=16,run_type='full',epochs=None,workers=None):
    if mode not in MODES+CONTROLS: raise ValueError('Unknown mode')
    if window not in WINDOWS or d_qk not in DIMS: raise ValueError('Expected W10/20/40 and d4/16/32')
    if run_type not in ('full','smoke','synthetic','control'): raise ValueError('Unknown run type')
    limit=50 if run_type in ('full','control') else (1 if run_type=='smoke' else 2)
    if epochs is not None:
        if run_type in ('full','control') and epochs!=50: raise ValueError('Main/control budgets are fixed at 50/10')
        if not 1<=epochs<=50: raise ValueError('Invalid epoch budget')
        limit=epochs
    if workers is not None and run_type!='synthetic' and workers!=1: raise ValueError('Real runs preserve num_workers=1')
    value=dict(SETTINGS,mode=mode,run_type=run_type,num_epoch=limit,
        price_attention_window=window if mode in ('gate','head') else None,
        d_qk=d_qk if mode in ('gate','head') else None,d_value=384,num_attention_heads=1,
        attention_dropout=0.,num_workers=(0 if run_type=='synthetic' else 1) if workers is None else workers)
    return value


def task(results,mode,ticker,seed,window=20,d_qk=16,run_type='full',epochs=None,workers=None):
    if ticker not in TICKERS or seed not in SEEDS: raise ValueError('Task is outside the pinned FiLM10 cohort/seeds')
    cfg=config(mode,window,d_qk,run_type,epochs,workers)
    family='baseline' if mode=='original_baseline' or mode in CONTROLS else mode
    cell=f'W{window}_d{d_qk}' if mode in ('gate','head') else mode
    identity=f'{PROTOCOL}/{family}/{run_type}/{cell}/{ticker}/seed{seed}'
    output=Path(results)/family/run_type/cell/ticker/f'seed{seed}'/'output'
    return dict(id=identity,series=family,cell=cell,ticker=ticker,seed=seed,config=cfg,output=str(output))


def tasks(results,which=None,include_controls=False):
    chosen=('baseline','gate','head') if which=='all' else (which or series(),)
    jobs=[]
    for family in chosen:
        modes=('original_baseline',)+(CONTROLS if include_controls else ()) if family=='baseline' else (family,)
        for mode in modes:
            pairs=itertools.product(WINDOWS,DIMS) if mode in ('gate','head') else ((20,16),)
            for window,d in pairs:
                for ticker,seed in itertools.product(TICKERS,SEEDS):
                    jobs.append(task(results,mode,ticker,seed,window,d,run_type='control' if mode in CONTROLS else 'full'))
    if len({t['id'] for t in jobs})!=len(jobs): raise ValueError('Duplicate task identities')
    return jobs
