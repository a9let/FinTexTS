"""Pinned cohort, task identities and immutable delivery/run settings."""
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FULL_CODE = ROOT/'scale100/sources/full'
COHORT = ROOT/'scale100/official_cohort.json'
DATA = Path('/auto/datasets/kondyurin/FinTexTS/minilm_reproduction_v1/fintexts')
RUNS = DATA.parents[1]/'runs'
OUTPUT = RUNS/'fintexts_week_20261129_scale100_v1'
FULL_OUTPUT = RUNS/'fintexts_scale100_full_v1'
OLD_TEN = tuple('AAPL ABBV ABT ACN ADBE ADI AMAT AMD AMGN AMZN'.split())
GROUPS = ('macro','sector','targetCompany','relatedCompany','filing')
SEEDS = (7,17,27)
WINDOWS = (10,20,40,60,80)
LAGS = ((1,5),(1,5,20),(1,2,5,10,20))
SOURCE_SHAS = dict(full='c7e40d790c6480e982af5dc4f35d93188b8a994a',
    q1='df0fdd20a9722935fa73489cb807db9f877c7d86',budget='85bfd7c21a3482e66dcc60ae20f336d728475f41')
SETTINGS = dict(model_type='FiLM',seq_len=64,label_len=16,pred_len=3,batch_size=32,
    text_num_layers=1,text_hidden_size=64,text_weight=.1,lr=.001,num_epoch=50,patience=10,e_layers=2,
    fusion_mode='blend',group_gate='context_price_only')
MODEL_CONTRACT=dict(task_name='short_term_forecast',enc_in=4,output_attention=False,d_model=64,dropout=.1)


def model_contract(args):
    for key,value in MODEL_CONTRACT.items():
        if args.get(key)!=value: raise ValueError('Saved FiLM contract differs at '+key)


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda:stream.read(1024*1024),b''): digest.update(part)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temporary,path)


def pin(path,value):
    if Path(path).exists():
        if read(path)!=value: raise ValueError(f'Pinned configuration differs: {path}; files preserved')
    else: atomic(path,value)


def cohort(path=COHORT,*,smoke=False):
    result=read(path); names=result['tickers']
    if names!=sorted(set(names)) or len(names)!=(1 if smoke else 100):
        raise ValueError('Expected exact sorted unique official 100-ticker cohort (one for smoke)')
    if not smoke and (not set(OLD_TEN).issubset(names) or result['revision']!='6a4ce04ac3f2e8a4ae15a5826e6980b50560eb29'):
        raise ValueError('Official cohort provenance differs')
    pinned=read(COHORT)
    if not smoke and (names!=pinned['tickers'] or result.get('rows_by_ticker')!=pinned['rows_by_ticker']
                      or result.get('seeds')!=list(SEEDS) or result.get('groups')!=list(GROUPS)):
        raise ValueError('Cohort differs from the pinned official ticker/group/seed manifest')
    return result


def implementation():
    package=ROOT/'PACKAGE_BUILD.json'
    value=os.environ.get('CODE_COMMIT') or (read(package)['implementation_sha'] if package.exists() else
        subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip())
    if len(value)!=40 or any(c not in '0123456789abcdef' for c in value.lower()):
        raise ValueError('A full implementation CODE_COMMIT is required')
    if package.exists():
        metadata=read(package)
        if metadata['implementation_sha']!=value: raise ValueError('CODE_COMMIT differs from delivery build')
        for name,digest in metadata['files'].items():
            if sha256(ROOT/name)!=digest: raise ValueError('Delivery code changed: '+name)
    return value


def mean_config(window,lags=(1,5),uniform=False):
    return dict(text_temporal_pool='group_gate_experiment',text_family='mean_price_grid',family_hidden_size=32,
                text_window=window,group_weight_condition='uniform' if uniform else 'price_only',price_gate_lags=list(lags))


def cells():
    result={f'mean{w}_l'+ '-'.join(map(str,l)):mean_config(w,l) for w,l in itertools.product(WINDOWS,LAGS)}
    result.update({f'mean{w}_uniform':mean_config(w,uniform=True) for w in WINDOWS})
    result['original_baseline']=mean_config(20)
    return result


def tasks(output,names,scope='all'):
    if scope not in ('all','full'): raise ValueError('Unknown experiment scope')
    output=Path(output); result=[]
    for cell,config in cells().items():
        for ticker,seed in itertools.product(names,SEEDS):
            result.append(dict(id=f'full/{cell}/{ticker}/seed{seed}',series='full',cell=cell,ticker=ticker,seed=seed,
                kind='baseline' if cell=='original_baseline' else 'uniform' if cell.endswith('uniform') else 'mean',
                config=config,output=str(output/'full'/cell/ticker/f'seed{seed}'/'output')))
    if scope=='full': return result
    for cell,config in list(cells().items())[:15]+[('matched_baseline',mean_config(20))]:
        for ticker,seed in itertools.product(names,SEEDS):
            kind='controls' if cell=='matched_baseline' else 'experts'
            result.append(dict(id=f'q1/{kind}/{cell}/{ticker}/seed{seed}',series='q1',cell=cell,ticker=ticker,seed=seed,
                kind=kind,config=config,backbone='FiLM',output=str(output/'q1/FiLM'/kind/cell/ticker/f'seed{seed}'/'output')))
    for budget,mode,seed in itertools.product(('A','C'),('constant','price','price_text'),SEEDS):
        result.append(dict(id=f'router/{budget}/{mode}/seed{seed}',series='router',cell=mode,seed=seed,ticker='ALL',
            kind=budget,output=str(output/'router'/budget/mode/f'seed{seed}'),
            config=dict(updates=200 if budget=='A' else 1000,patience=20 if budget=='A' else 100,
                        include_initial=budget=='C',lr=.001,regularization=.001,chunk_size=128)))
    if len({r['id'] for r in result})!=len(result): raise ValueError('Duplicate task identity')
    return result


def old_roots(runs):
    return dict(price_root=str(runs/'context_price_mean_lag_grid_10_v1'),
        extension_root=str(runs/'context_price_mean_lag_grid_extension_10_v1'),
        uniform_root=str(runs/'context_price_mean_uniform_grid_10_v1'),
        analysis_root=str(runs/'mean_saved_analysis_v1'),baseline_root=str(runs/'film_compare_50ep_v1'),
        q1_root=str(runs/'context_price_mean_router_q1_v1/FiLM'),
        budget_root=str(runs/'context_price_mean_router_budget_v1/FiLM'))


def worker(module,request,*,full=False,log=None):
    if implementation()!=request['implementation_sha']:
        raise ValueError('Worker code differs from the pinned delivery SHA')
    with tempfile.TemporaryDirectory(prefix='scale100_request_') as directory:
        path=Path(directory)/'request.json'; answer=Path(directory)/'answer.json'
        atomic(path,request)
        env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,([FULL_CODE,ROOT] if full else [ROOT,ROOT/'forecasting_task']))))
        env['PYTHONPATH']+=os.pathsep+str((FULL_CODE if full else ROOT)/'forecasting_task')
        env['FINTEXTS_COHORT_FILE']=request['cohort_file']
        cmd=[os.sys.executable,'-u','-m',module,str(path),str(answer)]
        cwd=FULL_CODE if full else ROOT
        if log:
            Path(log).parent.mkdir(parents=True,exist_ok=True)
            with Path(log).open('a',encoding='utf-8') as stream:
                status=subprocess.call(cmd,cwd=cwd,env=env,stdout=stream,stderr=subprocess.STDOUT)
            if status:
                tail='\n'.join(Path(log).read_text(encoding='utf-8',errors='replace').splitlines()[-35:])
                raise RuntimeError(f'Worker failed ({status}): {log}\n{tail}')
        else: subprocess.run(cmd,cwd=cwd,env=env,check=True)
        return read(answer)
