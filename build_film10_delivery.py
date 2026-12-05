"""Package the three clean pinned branches; Git is primary, source archives are optional."""
import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

ROOT=Path(__file__).resolve().parent
BRANCHES={s:'experiment/film10-'+n for s,n in (
    ('baseline','baseline-shuffle'),('gate','news-price-gate'),('head','news-price-head'))}


def git(*args): return subprocess.check_output(['git','-C',str(ROOT),*args])


def build(destination):
    sources={}; expected_common=None; versions={}
    worktrees={}
    for record in git('worktree','list','--porcelain').decode().strip().split('\n\n'):
        values=dict(line.split(' ',1) for line in record.splitlines() if ' ' in line)
        if 'branch' in values: worktrees[values['branch'].removeprefix('refs/heads/')]=values['worktree']
    for series,branch in BRANCHES.items():
        worktree=worktrees[branch]
        if subprocess.check_output(['git','-C',worktree,'status','--porcelain','--untracked-files=all'],text=True).strip():
            raise ValueError('Commit this worktree before packaging: '+worktree)
        sha=git('rev-parse',branch).decode().strip(); raw=git('archive','--format=tar',sha)
        files={}
        with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
            for item in archive:
                if item.isdir(): continue
                if not item.isfile() or '..' in Path(item.name).parts: raise ValueError('Unsafe source member')
                lower=item.name.lower()
                if lower.endswith(('.pt','.pth','.parquet','.pem','.key','.env')) or any(
                        p in ('.git','.aws','.ssh','__pycache__') for p in Path(lower).parts): raise ValueError('Forbidden delivery artifact: '+item.name)
                files[item.name]=archive.extractfile(item).read()
        required=('run_film10.py','film10/variant.json','film10/cohort.json','FILM10_RUNBOOK.md',
                  'forecasting_task/models/NewsPriceAttention.py','deploy_film10_astra.sh','server_film10.sh','film10_suite_astra.sh')
        if not all(name in files for name in required): raise ValueError('Incomplete delivery')
        if json.loads(files['film10/variant.json'])['series']!=series: raise ValueError('Branch variant mismatch')
        common={name:hashlib.sha256(content.replace(b'\r\n',b'\n')).hexdigest() for name,content in files.items()
                if name.startswith('film10/') and name.endswith('.py') or name=='forecasting_task/models/NewsPriceAttention.py'}
        if expected_common is None: expected_common=common
        elif common!=expected_common: raise ValueError('Shared implementation differs across branches')
        sources[series]=files
        versions[series]=dict(branch=branch,implementation_sha=sha,worktree=worktree,
            math_module_sha256=common['forecasting_task/models/NewsPriceAttention.py'])
    stem='film10_'+ '_'.join(versions[s]['implementation_sha'][:12] for s in BRANCHES)
    destination=Path(destination)/stem
    destination.mkdir(parents=True,exist_ok=False)
    for series,files in sources.items():
        version=versions[series]; sha=version['implementation_sha']; prefix=f'FiLM10_{series}_{sha[:12]}'
        metadata=dict(implementation_sha=sha,series=series,base_sha='951b87dad96848b73ed93b3e40ae46c22f924a90',
            branch=version['branch'],files={n:hashlib.sha256(b).hexdigest() for n,b in sorted(files.items())},
            main_fits=30 if series=='baseline' else 270,total_combined_fits=570,source_only=True)
        files=dict(files,**{'FILM10_BUILD.json':(json.dumps(metadata,indent=2)+'\n').encode()})
        path=destination/(prefix+'.tar.gz')
        with path.open('xb') as stream,gzip.GzipFile(filename='',mode='wb',fileobj=stream,mtime=0) as zipped,tarfile.open(fileobj=zipped,mode='w|') as archive:
            for name,content in sorted(files.items()):
                info=tarfile.TarInfo(prefix+'/'+name); info.size=len(content); info.mode=0o755 if name.endswith('.sh') else 0o644
                archive.addfile(info,io.BytesIO(content))
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        path.with_name(path.name+'.sha256').write_text(digest+'  '+path.name+'\n',encoding='utf-8',newline='\n')
        version.update(archive=path.name,sha256=digest,files=len(files))
        # Verify each independent source archive without a Git directory.
        with tempfile.TemporaryDirectory(prefix='film10_package_') as temporary:
            target=Path(temporary)
            with tarfile.open(path,'r:gz') as archive:
                for item in archive:
                    out=target/item.name
                    if not item.isfile() or target.resolve() not in out.resolve().parents: raise ValueError('Unsafe archive')
                    out.parent.mkdir(parents=True,exist_ok=True); out.write_bytes(archive.extractfile(item).read())
            code=target/prefix
            env=dict(os.environ); env.pop('CODE_COMMIT',None); env.pop('PYTHONPATH',None)
            env['PYTHONUTF8']='1'
            plan=json.loads(subprocess.check_output([sys.executable,'run_film10.py','plan'],cwd=code,env=env,text=True))
            if plan['main_fits']!=(30 if series=='baseline' else 270): raise ValueError('Packaged branch plan differs')
            full=json.loads(subprocess.check_output([sys.executable,'run_film10.py','plan','--all'],cwd=code,env=env,text=True))
            if full['main_fits']!=570 or full['tickers']!=['AAPL','ABBV','ABT','ACN','ADBE','ADI','AMAT','AMD','AMGN','AMZN']:
                raise ValueError('Packaged combined plan differs')
            subprocess.run([sys.executable,'run_film10.py','check-imports','--device','cpu'],cwd=code,env=env,check=True,stdout=subprocess.DEVNULL)
        version['unpacked_acceptance']='plan, complete cohort, imports, pinned financial files and all package hashes passed'
    (destination/'film10_delivery.json').write_text(json.dumps(dict(versions=versions,shared_sources=expected_common,
        main_fits=570,optional_controls=60,smoke_fits=3),indent=2)+'\n',encoding='utf-8')
    release_commands(destination,versions)
    print(json.dumps(dict(directory=str(destination.resolve()),versions=versions),indent=2))
    return destination


def release_commands(destination,versions):
    b,g,h=(versions[s]['implementation_sha'] for s in ('baseline','gate','head'))
    text=f'''# Exact Git transfer and server commands for this delivery

PowerShell (local, no push has been performed by Codex):

```powershell
git -C "{versions['baseline']['worktree']}" push -u origin {versions['baseline']['branch']}
git -C "{versions['gate']['worktree']}" push -u origin {versions['gate']['branch']}
git -C "{versions['head']['worktree']}" push -u origin {versions['head']['branch']}
```

astra, inside your existing FinTexTS Git checkout:

```bash
git fetch origin
B={b}
G={g}
H={h}
BASE="$HOME/fintexts_variants/FiLM10_baseline_${{B:0:12}}"
if [[ ! -e "$BASE" ]]; then git worktree add --detach "$BASE" "$B"; fi
bash "$BASE/deploy_film10_astra.sh" "$B" "$G" "$H"
BENV="$HOME/FiLM10_baseline_${{B:0:12}}.env"
GENV="$HOME/FiLM10_gate_${{G:0:12}}.env"
HENV="$HOME/FiLM10_head_${{H:0:12}}.env"
SUITE="$BASE/film10_suite_astra.sh"
```

Inspect the nvidia-smi output and choose a free physical GPU. Below GPU=0 is explicit; change to 1 if that is your allocated free GPU.
These commands use the existing kondyurin-fintexts-compare; code is under /workspace/variants.

```bash
GPU=0
bash "$SUITE" check "$BENV" "$GENV" "$HENV" "$GPU"
# Only after all checks pass: start 570 main fits in the background.
bash "$SUITE" start "$BENV" "$GENV" "$HENV" "$GPU"
bash "$SUITE" tail "$BENV" "$GENV" "$HENV" "$GPU"
```

New SSH session: restore B/G/H and the environment paths from above, then:

```bash
source "$BENV"
CTL="$FILM10_HOST_CODE/server_film10.sh"
bash "$CTL" "$BENV" status "$GPU"
# Read-only intermediate/complete analysis; creates a new report each time.
bash "$SUITE" analyze "$BENV" "$GENV" "$HENV" "$GPU"
# If the previous suite has stopped, resume without duplicating completed fits:
bash "$SUITE" resume "$BENV" "$GENV" "$HENV" "$GPU"
```

See FILM10_RUNBOOK.md for independent branch commands, optional controls and archive transfer without GitHub.

Optional archive transfer in PowerShell (only this final delivery folder):

```powershell
$Server='kondyurin@astra'
$Delivery='{destination.resolve()}'
ssh $Server 'mkdir -p ~/film10_uploads'
Get-ChildItem -LiteralPath $Delivery -File | Where-Object {{ $_.Name -match '\\.tar\\.gz(\\.sha256)?$' }} | ForEach-Object {{ scp $_.FullName "${{Server}}:~/film10_uploads/" }}
```
'''
    (destination/'RELEASE_COMMANDS.md').write_text(text,encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--destination',type=Path,default=ROOT/'dist')
    build(parser.parse_args().destination)
