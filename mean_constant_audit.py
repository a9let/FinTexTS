"""Original full-validation controls and fresh constant/uniform initialization proof."""
import hashlib
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import default_collate

import mean_uniform_audit as uniform
from forecasting_task.data_provider.context_novelty import gate_batch_inputs
from forecasting_task.experiment_evidence import common_initialization
from forecasting_task.models.GroupText import build_text_model

original = uniform.original
BASE_SHA = 'c7e40d790c6480e982af5dc4f35d93188b8a994a'
RESULTS = original.RUNS/'context_price_mean_constant_grid_10_v1'
UNIFORM = uniform.RESULTS
WINDOWS = uniform.WINDOWS
CONFIGS = {f'mean{w}_constant':dict(uniform.CONFIGS[f'mean{w}_uniform'],group_weight_condition='learnable_constant')
           for w in WINDOWS}


def inspect_uniform(args,window,ticker,seed,cache):
    commit = (args.uniform_root/'code_commit.txt').read_text().strip()
    destination = args.uniform_root/'full'/f'mean{window}_uniform'/ticker/f'seed{seed}'
    result = original.checked_run(destination,uniform.CONFIGS[f'mean{window}_uniform'],args.data,commit,ticker,seed,cache)
    from run_mean_uniform_grid import verify_io
    verify_io(destination,write_digest=False)
    return result


def initialized_constant(control,window):
    from forecasting_task.run import _prepare_batch
    _,metadata,proof = control
    args = metadata['args']
    config = dict(args['text_model_config'])
    config.pop('kd_beta',None)
    config.update(text_family=original.MEAN_GRID,family_hidden_size=32,text_window=window,price_gate_lags=[1,5])
    with torch.random.fork_rng(devices=[]),original.execution_device(torch.device('cpu')),torch.no_grad():
        torch.random.default_generator.manual_seed(args['seed'])
        film = original.film_module.Model(SimpleNamespace(**args)).eval()
        after_film = torch.get_rng_state()
        predictions = []
        dataset = metadata['datasets']['val']
        batch = default_collate([dataset[i] for i in sorted({0,len(dataset)//2,len(dataset)-1})])
        x,text,x_mark,y_mark,decoder,_ = _prepare_batch(batch,torch.device('cpu'),3,16)
        film_output = film(x,x_mark,decoder,y_mark)
        features = gate_batch_inputs(batch[6],text,torch.device('cpu'),use_window=True)
        initial = None
        for condition in ('uniform','learnable_constant','price_only'):
            torch.set_rng_state(after_film)
            config.update(group_weight_condition=condition,
                temporal_pool_structure=original.experiment_structure(original.MEAN_GRID,32,window,condition))
            model = build_text_model(config,args['group_weight_mode']).eval()
            common = common_initialization(film,model)
            for key in ('film_sha256','heads_sha256'):
                if common[key]!=proof['initialization'][key]:
                    raise ValueError('Fresh common initialization differs from recorded control: '+key)
            predictions.append(model(film_output,x[:,-1],text[:,-1],price_window=x,**features))
            if condition=='learnable_constant':
                initial = common
                if list(dict(model.gate.named_parameters()))!=['b'] or torch.count_nonzero(model.gate.b):
                    raise ValueError('Expected exactly five zero-initialized constant logits')
        for value in predictions[1:]:
            torch.testing.assert_close(value,predictions[0],rtol=0,atol=0)
    return dict(initialization=initial,initial_predictions_equal=True,
                fresh_uniform_prediction_sha256=hashlib.sha256(predictions[0].numpy().tobytes()).hexdigest())


def preflight(args):
    records = uniform.preflight(args)  # Includes normal-only source resolution, 450 runs.
    for row in records:
        row['condition'] = 'price_only'
    cache = original.prior.ReplayCache(args.data)
    index,verification = uniform.read_index(args.analysis_root)
    for window in WINDOWS:
        for ticker,seed in original.PAIRS:
            row = dict(condition='uniform',window=window,ticker=ticker,seed=seed,status='partial',reason='',output='')
            try:
                run = inspect_uniform(args,window,ticker,seed,cache)
                price = uniform.inspect_control(args,window,(1,5),ticker,seed,cache,index,verification)
                epochs = original.compare_grid_runs(run,price)
                initial = initialized_constant(run,window)
                row.update(status='full',output=run[0]['output'],source_sha=run[1]['args']['code_commit'],
                    checkpoint_sha256=run[2]['checkpoint_sha256'],source_data_evidence=run[2]['source'],
                    window_evidence=run[1]['evidence'],control_initialization=run[2]['initialization'],
                    common_epochs=epochs,planned_constant=initial)
            except original.AUDIT_ERRORS as error:
                row.update(status='partial' if isinstance(error,(OSError,KeyError)) else 'mismatch',reason=str(error))
                print(f'UNIFORM {row["status"]} W={window} {ticker}/seed{seed}: {error}',flush=True)
            records.append(row)
    return records
