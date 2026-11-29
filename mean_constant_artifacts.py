"""Constant-weight provenance, read-only reuse and explicit eval-only price export."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

import mean_constant_audit as audit
from forecasting_task.models.GroupText import TEXT_GROUPS, build_text_model
from run_mean_uniform_grid import record, verify_io


def verify_constant_weights(output):
    saved = torch.load(output/'best_checkpoint.pt',map_location='cpu',weights_only=True)
    summary = json.loads((output/'summary.json').read_text())
    history = [json.loads(line) for line in (output/'history.jsonl').read_text().splitlines() if line.strip()]
    for row in history:
        b = np.asarray([row['group_logits'][g] for g in TEXT_GROUPS])
        w = np.asarray([row['group_weights'][g] for g in TEXT_GROUPS])
        expected = np.exp(b-b.max()); expected /= expected.sum()
        if not np.isfinite(b).all() or not np.allclose(w,expected,rtol=1e-6,atol=1e-8):
            raise ValueError('Constant history logits/softmax disagree')
    best = min(history,key=lambda row:row['val_mse'])
    if saved['metrics']!=best:
        raise ValueError('Constant metrics are not from validation-selected checkpoint')
    for name,row in (('best',best),('final',history[-1])):
        for field in ('group_logits','group_weights'):
            if summary[name+'_'+field]!=row[field]:
                raise ValueError('Initial/best/final constant weight history differs')
    for field,value in (('initial_group_logits',0.),('initial_constant_group_weights',.2)):
        expected = dict.fromkeys(TEXT_GROUPS,value)
        if any(source.get(field)!=expected for source in (summary,saved,saved['args'])):
            raise ValueError('Constant initial weights/logits differ')
    b = saved['text_model_state_dict']['core.gate.b']
    if b.shape!=(5,) or any('gate.' in k and k!='core.gate.b' for k in saved['text_model_state_dict']):
        raise ValueError('Unused price matrix or invalid constant logits in checkpoint')
    torch.testing.assert_close(b,torch.tensor([best['group_logits'][g] for g in TEXT_GROUPS]),rtol=0,atol=0)
    for field in ('group_logits','group_weights'):
        if saved[field]!=best[field]:
            raise ValueError('Checkpoint constant coefficients disagree with selected epoch')


def inspect_constant(destination,config,data,ticker,seed,cache):
    saved = torch.load(destination/'output/best_checkpoint.pt',map_location='cpu',weights_only=True)
    run = audit.original.checked_run(destination,config,data,saved['args']['code_commit'],ticker,seed,cache)
    verify_io(destination,condition='learnable_constant',write_digest=False)
    verify_constant_weights(destination/'output')
    return run


def source_hashes(destination):
    return {name:audit.original.shared.file_hash(destination/'output'/name)
            for name in (*audit.original.shared.ARTIFACTS,'validation_io.pt')}


def check_reuse_reference(destination,config,data,ticker,seed):
    path = destination/'reused_constant.json'
    if not path.exists():
        return None
    pointer = json.loads(path.read_text())
    source = Path(pointer['source'])
    if source.resolve()==destination.resolve() or pointer['config']!=config:
        raise ValueError('Invalid constant reuse pointer')
    if source_hashes(source)!=pointer['artifact_sha256']:
        raise ValueError('Reused constant source changed')
    cache = audit.original.prior.ReplayCache(data)
    return inspect_constant(source,config,data,ticker,seed,cache)


def reuse_candidate(args,label,ticker,seed,destination,config):
    cache = audit.original.prior.ReplayCache(args.data)
    for root in args.reuse_root:
        source = root/'full'/label/ticker/f'seed{seed}'
        if not source.exists():
            continue
        try:
            run = inspect_constant(source,config,args.data,ticker,seed,cache)
            control = audit.inspect_uniform(args,config['text_window'],ticker,seed,cache)
            audit.original.compare_grid_runs(run,control)
            destination.mkdir(parents=True,exist_ok=False)
            record(destination/'reused_constant.json',dict(source=str(source.resolve()),config=config,
                   artifact_sha256=source_hashes(source),source_sha=run[1]['args']['code_commit']))
            return True
        except audit.original.AUDIT_ERRORS as error:
            print(f'REUSE_REJECTED {source}: {error}',flush=True)
    return False


def resolve_constant(args,label,ticker,seed,cache):
    destination = args.output/'full'/label/ticker/f'seed{seed}'
    reused = check_reuse_reference(destination,audit.CONFIGS[label],args.data,ticker,seed)
    if reused is not None:
        return reused
    run = inspect_constant(destination,audit.CONFIGS[label],args.data,ticker,seed,cache)
    if run[1]['args']['code_commit']!=(args.output/'code_commit.txt').read_text().strip():
        raise ValueError('Constant run source SHA differs from queue record')
    return run


def export_price(args,implementation_sha):
    """Explicit inference only. Supplemental evidence never repairs missing provenance."""
    from forecasting_task.run import _prepare_batch
    from forecasting_task.data_provider.context_novelty import gate_batch_inputs
    from forecasting_task.experiment_evidence import source_data_evidence
    from forecasting_task.window_evidence import window_evidence
    from forecasting_task.gate_diagnostics import write_gate_validation
    from group_gate_audit import provenance
    root = args.output/'price_exports'/args.report_name
    root.mkdir(parents=True,exist_ok=False)
    cache = audit.original.prior.ReplayCache(args.data)
    index,verification = audit.uniform.read_index(args.analysis_root)
    records = []
    for window in audit.WINDOWS:
        for lags in audit.original.LAG_SETS:
            label = audit.original.cell_name(window,lags)
            for ticker,seed in audit.original.PAIRS:
                entry = dict(cell=label,ticker=ticker,seed=seed,source='',status='partial',reason='')
                records.append(entry)
                try:
                    path = audit.uniform.resolve_control(args,window,lags,ticker,seed,index)
                    entry['source'] = str(path)
                    run = audit.original.prior.Run(audit.original.MODE,ticker,seed,path)
                    summary,saved_args,scaler,split = audit.original.prior.load_metadata(run)
                    checkpoint = torch.load(path/'best_checkpoint.pt',map_location='cpu',weights_only=True)
                    if saved_args!=checkpoint['args'] or saved_args.get('selection_protocol','original')!='original' or 'expert_selection_period' in saved_args:
                        raise ValueError('Checkpoint configuration differs or uses Q1')
                    for key,value in audit.original.shared.SETTINGS.items():
                        if saved_args.get(key)!=value:
                            raise ValueError('Price export protocol differs: '+key)
                    if saved_args['num_epoch']!=audit.original.EPOCH_LIMIT or saved_args['seed']!=seed:
                        raise ValueError('Price export budget/seed differs')
                    historical = saved_args.get('text_family')=='xtime_group'
                    if (saved_args.get('group_weight_condition')!='price_only'
                            or saved_args.get('text_window')!=window
                            or saved_args.get('price_gate_lags',[1,5])!=list(lags)
                            or (historical and (window!=20 or tuple(lags)!=(1,5)))
                            or (not historical and saved_args.get('text_family')!=audit.original.MEAN_GRID)):
                        raise ValueError('Price export family/window/lags differ')
                    expected_commit = (audit.original.BASE_COMMIT if historical else
                        (args.price_root if window<=40 else args.extension_root).joinpath('code_commit.txt').read_text().strip())
                    if saved_args['code_commit']!=expected_commit:
                        raise ValueError('Price export source SHA differs from original queue')
                    key = window,','.join(map(str,lags)),ticker,seed
                    if key in verification:
                        reference = verification[key]
                        if reference.get('status')!='ok' or any(
                                audit.original.shared.file_hash(path/name)!=reference.get(field)
                                for name,field in (('args.yaml','args_sha256'),('summary.json','summary_sha256'))):
                            raise ValueError('Price export historical analysis digest differs')
                    if (summary['epochs_completed']!=saved_args['num_epoch']
                            and summary['epochs_completed']-summary['best_epoch']!=saved_args['patience']):
                        raise ValueError('Price export training completion unconfirmed')
                    datasets = cache.get(ticker,saved_args)
                    for dataset in datasets.values():
                        audit.original.prior.check_scalers(audit.original.prior.dataset_scaler(dataset),scaler,str(path))
                    evidence = {s:window_evidence(datasets[s]) for s in ('val','test')}
                    if any(source['window_evidence']!=evidence for source in (saved_args,summary,checkpoint)):
                        raise ValueError('Price export windows/targets/dates differ')
                    if source_data_evidence(datasets)!=saved_args['source_data_evidence']:
                        raise ValueError('Price export original data differ')
                    metadata = dict(args=saved_args,datasets=datasets,scaler=scaler,split=split,evidence=evidence)
                    proof,missing = provenance(path,metadata)
                    if missing:
                        raise ValueError('Missing protocol evidence: '+str(missing))
                    orders,best_state = audit.original.replay_orders(len(datasets['train']),32,seed,
                        summary['epochs_completed'],summary['best_epoch'])
                    if orders!=proof['orders'] or not torch.equal(best_state,checkpoint['train_generator_state']):
                        raise ValueError('Price export batch order differs')
                    audit.original.check_initialization(saved_args,checkpoint,saved_args.get('text_family')=='xtime_group',datasets['val'])
                    hashes = {name:audit.original.shared.file_hash(path/name) for name in ('best_checkpoint.pt','args.yaml','summary.json')}
                    destination = root/label/ticker/f'seed{seed}'
                    destination.mkdir(parents=True,exist_ok=False)
                    with audit.original.execution_device(torch.device('cpu')),torch.random.fork_rng(devices=[]),torch.no_grad():
                        film = audit.original.film_module.Model(SimpleNamespace(**saved_args)).eval()
                        text = build_text_model(saved_args['text_model_config'],saved_args['group_weight_mode']).eval()
                        film.load_state_dict(checkpoint['model_state_dict'],strict=True)
                        text.load_state_dict(checkpoint['text_model_state_dict'],strict=True)
                        export_args = dict(saved_args,logdir=str(destination),save_window_io=True,
                                           diagnostic_best_val_mse=summary['best_val_mse'])
                        write_gate_validation(DataLoader(datasets['val'],batch_size=32,shuffle=False),datasets['val'],
                            film,text,SimpleNamespace(**export_args),torch.device('cpu'),_prepare_batch)
                    record(destination/'source.json',dict(implementation_sha=implementation_sha,artifact_sha256=hashes,
                           original_output=str(path),verification='supplemental_eval_only',checkpoint_unchanged=True))
                    if hashes!={name:audit.original.shared.file_hash(path/name) for name in hashes}:
                        raise ValueError('Original training artifacts changed during export')
                    entry.update(status='exported',reason='Supplemental inference; does not upgrade missing historical provenance')
                except audit.original.AUDIT_ERRORS as error:
                    entry.update(reason=str(error),status='partial' if isinstance(error,(OSError,KeyError)) else 'mismatch')
    with (root/'exports.csv').open('x',newline='',encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle,fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
