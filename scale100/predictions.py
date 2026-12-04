"""Read-only validation of an already replayed selected-checkpoint artifact."""
import hashlib
from pathlib import Path
import torch


def window_dates(dataset):
    return dict(input_end_dates=[dataset.window_end_date(i) for i in range(len(dataset))],
        target_dates=[[str(d) for d in dataset.row_dates[i+dataset.seq_len:i+dataset.seq_len+dataset.pred_len]]
                      for i in range(len(dataset))])


def cached(path,checkpoint_sha256,windows,splits):
    path=Path(path)
    if not path.exists(): return None
    result=torch.load(path,map_location='cpu',weights_only=True)
    if result['source']['checkpoint_sha256']!=checkpoint_sha256:
        raise ValueError('Existing replay belongs to a different checkpoint; preserve it and use a separate output')
    for split in splits:
        value=result[split]; proof=windows[split]
        for field,key in (('inputs','inputs_sha256'),('targets','targets_sha256')):
            actual=hashlib.sha256(value[field].numpy().astype('<f4').tobytes()).hexdigest()
            if actual!=proof[key]: raise ValueError('Existing replay windows/targets differ')
        dates=hashlib.sha256(('\n'.join(value['input_end_dates'])+'\n').encode()).hexdigest()
        targets=hashlib.sha256(''.join('|'.join(t)+'\n' for t in value['target_dates']).encode()).hexdigest()
        if dates!=proof['dates_sha256'] or targets!=proof['target_dates_sha256']: raise ValueError('Existing replay dates differ')
        if not torch.isfinite(value['predictions']).all(): raise ValueError('Nonfinite replay')
        torch.testing.assert_close(value['components'].sum(1),value['predictions'],rtol=1e-5,atol=1e-6)
    return result
