"""Normalized saved forecasts and exact replayed targets; no model inference."""
import csv
from pathlib import Path

import numpy as np
import torch

from forecasting_task.window_evidence import check_saved_test_windows
from forecasting_task.gate_diagnostics import window_dates
from group_gate_audit import contribution_rows


def load_windows(run,split):
    row,metadata,_ = run
    output = Path(row['output'])
    ds = metadata['datasets'][split]
    n = len(ds)
    io_path = output/('validation_io.pt' if split=='val' else 'test_io.pt')
    if io_path.exists():
        check_saved_test_windows(io_path,metadata['evidence'][split])
        payload = torch.load(io_path,map_location='cpu',weights_only=False)
        inputs,targets,predictions = (torch.as_tensor(payload[key]).float() for key in ('inputs','ground_truths','outputs'))
        for key,value in window_dates(ds).items():
            if key in payload and payload[key]!=value:
                raise ValueError('Saved prediction dates differ from replay')
    else:
        if split!='val':
            raise FileNotFoundError(io_path)
        # The original validation table contains every normalized OHLC prediction.
        contribution_rows(output,metadata['args'])
        predictions = torch.empty(n,3,4)
        seen = set()
        with (output/'validation_prediction_components.csv').open(encoding='utf-8',newline='') as handle:
            for item in csv.DictReader(handle):
                key = (int(item['window_index']),int(item['horizon'])-1,
                       ('open','high','low','close').index(item['channel']))
                if key in seen or not (0<=key[0]<n and 0<=key[1]<3):
                    raise ValueError('Duplicate/invalid validation output component')
                seen.add(key)
                predictions[key] = float(item['prediction'])
        if len(seen)!=n*12:
            raise ValueError('Validation forecast components are incomplete')
        inputs = torch.as_tensor(np.stack([ds[i][0] for i in range(n)])).float()
        targets = torch.as_tensor(np.stack([ds[i][1][-3:] for i in range(n)])).float()
    if predictions.shape!=targets.shape or tuple(predictions.shape)!=(n,3,4):
        raise ValueError('Saved predictions/targets shape mismatch')
    if not all(torch.isfinite(value).all() for value in (inputs,targets,predictions)):
        raise ValueError('Nonfinite saved window IO')
    checkpoint = torch.load(output/'best_checkpoint.pt',map_location='cpu',weights_only=True)
    metric = checkpoint['metrics']
    error = (predictions-targets).double()
    mse,mae = error.square().mean((1,2)).numpy(),error.abs().mean((1,2)).numpy()
    if any(not np.isclose(value,float(metric[split+'_'+name]),rtol=1e-5,atol=1e-7)
           for name,value in (('mse',mse.mean()),('mae',mae.mean()))):
        raise ValueError(f'{output}: {split} saved window losses do not replay selected checkpoint')
    return dict(inputs=inputs,outputs=predictions,ground_truths=targets,
                **window_dates(ds),mse=mse,mae=mae)
