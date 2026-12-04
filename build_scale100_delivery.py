"""Build a clean committed source-only delivery; no data, checkpoints or credentials."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

ROOT=Path(__file__).resolve().parent


def build(destination):
    status=subprocess.check_output(['git','-C',str(ROOT),'status','--porcelain','--untracked-files=all'],text=True)
    if status.strip(): raise ValueError('Commit the dedicated worktree first; delivery refuses uncommitted inputs')
    sha=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    raw=subprocess.check_output(['git','-C',str(ROOT),'archive','--format=tar',sha])
    files={}
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        for item in archive:
            if item.isdir(): continue
            if not item.isfile() or '..' in Path(item.name).parts: raise ValueError('Unsafe source archive member')
            lower=item.name.lower()
            if lower.endswith(('.pt','.pth','.parquet','.pem','.key','.env')) or any(
                    part in ('.git','.aws','.ssh','__pycache__') for part in Path(lower).parts):
                raise ValueError('Non-source/secret artifact in delivery: '+item.name)
            files[item.name]=archive.extractfile(item).read()
    required=('run_scale100.py','run_scale100.sh','server_scale100.sh','deploy_scale100_astra.sh',
              'scale100/sources/full/run_mean_uniform_grid.py','mean_router_experiment.py','router_budget.py',
              'scale100/official_cohort.json','SCALE100.md','SCALE100_FULL_ONLY.md','scale100/full_reports.py')
    if any(name not in files for name in required): raise ValueError('Delivery is missing an entry point or instructions')
    hashes={name:hashlib.sha256(content).hexdigest() for name,content in sorted(files.items())}
    metadata=dict(implementation_sha=sha,source_versions=json.loads(files['scale100/source_versions.json']),files=hashes,
                  source_only=True,expected_main_slots=11118,expected_full_only_slots=6300,cohort_tickers=100)
    info=(json.dumps(metadata,indent=2,sort_keys=True)+'\n').encode()
    files['PACKAGE_BUILD.json']=info
    prefix='FinTexTS_scale100_'+sha[:12]
    destination=Path(destination); destination.mkdir(parents=True,exist_ok=True)
    path=destination/(prefix+'.tar.gz')
    if path.exists(): raise FileExistsError('Delivery already exists; preserve the published archive')
    with (path.open('xb') as stream,gzip.GzipFile(filename='',mode='wb',fileobj=stream,mtime=0) as compressed,
          tarfile.open(fileobj=compressed,mode='w|') as archive):
        for name,content in sorted({prefix+'/BUILD.json':info,**{prefix+'/code/'+k:v for k,v in files.items()}}.items()):
            entry=tarfile.TarInfo(name); entry.size=len(content); entry.mode=0o755 if name.endswith('.sh') else 0o644
            archive.addfile(entry,io.BytesIO(content))
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_name(path.name+'.sha256').write_text(digest+'  '+path.name+'\n',encoding='utf-8',newline='\n')
    # Accept only a delivery which unpacks and whose real CLI runs in a clean tree.
    with tempfile.TemporaryDirectory(prefix='scale100_delivery_acceptance_') as directory:
        target=Path(directory)
        with tarfile.open(path,'r:gz') as archive:
            for item in archive:
                output=target/item.name
                if target.resolve() not in output.resolve().parents or not item.isfile(): raise ValueError('Unsafe delivery member')
                output.parent.mkdir(parents=True,exist_ok=True); output.write_bytes(archive.extractfile(item).read())
        code=target/prefix/'code'
        result=subprocess.check_output([__import__('sys').executable,'run_scale100.py','plan'],cwd=code,text=True)
        if json.loads(result)['total']!=11118: raise ValueError('Unpacked plan does not contain 11118 slots')
        result=subprocess.check_output([__import__('sys').executable,'run_scale100.py','plan','--scope','full'],cwd=code,text=True)
        plan=json.loads(result)
        if plan['total']!=6300 or plan['kinds']!={'mean':4500,'uniform':1500,'baseline':300}:
            raise ValueError('Unpacked full-only plan differs')
        subprocess.run([__import__('sys').executable,'-c','from scale100.common import implementation; print(implementation())'],cwd=code,check=True)
    print(json.dumps(dict(path=str(path.resolve()),sha256=digest,implementation_sha=sha,files=len(files),unpacked_cli='passed'),indent=2))
    return path


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--destination',type=Path,default=ROOT/'dist')
    build(parser.parse_args().destination)
