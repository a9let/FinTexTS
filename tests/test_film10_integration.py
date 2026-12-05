import contextlib
import io
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from film10 import common as c
from film10 import training
from film10.data import datasets,evidence


def synthetic_frame():
    dates=[*pd.bdate_range('2021-01-04',periods=100),*pd.bdate_range('2022-01-03',periods=38),
           *pd.bdate_range('2023-01-03',periods=35)]
    n=len(dates); rng=np.random.default_rng(2026)
    center=100+np.arange(n)*.05+rng.normal(0,.15,n)
    columns=dict(date=[str(d.date()) for d in dates],ticker=['AAPL']*n,
        open=center,high=center+1,low=center-1,close=center+.1)
    e=rng.normal(size=(n,5,384)).astype(np.float32)
    e[::7,2]=0; e[::11,4]=np.nan; e[8]=np.nan
    # Distinguish coordinate-wise skipna-before-fill from group zero filling.
    e[9,:,0]=[2,np.nan,0,0,0]
    for g,name in enumerate(c.GROUPS):
        for i in range(384): columns[f'{name}_emb{i}']=e[:,g,i]
    return pd.DataFrame(columns)


class TinyPrice(nn.Module):
    def __init__(self,args):
        super().__init__(); self.linear=nn.Linear(4,4); self.dropout=nn.Dropout(.2)
    def forward(self,x,*unused): return self.linear(self.dropout(x[:,-1:])).expand(-1,3,-1)


class Film10IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_real_loader_nan_mean_train_scaler_alignment_and_no_future(self):
        with tempfile.TemporaryDirectory() as directory:
            data=Path(directory); frame=synthetic_frame(); frame.to_parquet(data/'AAPL.parquet',index=False)
            baseline,_=datasets(c.config('original_baseline',run_type='synthetic'),data,'AAPL')
            reference=evidence(baseline)
            self.assertAlmostEqual(float(baseline['train'].baseline_text[9,0]),.5)
            self.assertTrue(np.all(baseline['train'].baseline_text[8]==0))
            np.testing.assert_allclose(baseline['train'].scaler.mean_,frame.iloc[:100][list(c.CHANNELS)].mean())
            for w in c.WINDOWS:
                ds,loaders=datasets(c.config('gate',w,16,run_type='synthetic'),data,'AAPL')
                self.assertEqual(evidence(ds),reference)
                for split in ds:
                    x,y,text,*_=ds[split][0]
                    end=ds[split].window_end_date(0)
                    self.assertTrue(all(d>end for d in ds[split].row_dates[64:67]))
                    np.testing.assert_array_equal(text[-1],ds[split].base.data_text_x[63])
                self.assertEqual([len(b[0]) for b in loaders['val']],[32,4])
                self.assertTrue(loaders['train'].drop_last); self.assertFalse(loaders['test'].drop_last)
            old=baseline['val'][0]
            future=frame.copy(); future.loc[100:,list(c.CHANNELS)]+=100
            future.loc[100:,'macro_emb0']+=1000
            future.to_parquet(data/'AAPL.parquet',index=False)
            changed,_=datasets(c.config('original_baseline',run_type='synthetic'),data,'AAPL')
            new=changed['val'][0]
            np.testing.assert_array_equal(old[0],new[0]); np.testing.assert_array_equal(old[2],new[2])
            self.assertFalse(np.array_equal(old[1][-3:],new[1][-3:]))

    def test_real_film_entrypoint_forward_backward_checkpoint_and_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory,contextlib.redirect_stdout(io.StringIO()):
            root=Path(directory); synthetic_frame().to_parquet(root/'AAPL.parquet',index=False)
            task=c.task(root/'runs','head','AAPL',7,20,16,run_type='synthetic',epochs=1)
            summary=training.fit(task,root,'a'*40,device='cpu')
            self.assertEqual(summary['epochs_completed'],1); self.assertEqual(summary['optimizer_steps'],1)
            self.assertTrue(np.isfinite(summary['best_val_mse']))
            self.assertEqual(summary['text_parameters'],13535)
            output=Path(task['output']); best=torch.load(output/'best_checkpoint.pt',weights_only=True)
            last=torch.load(output/'last_checkpoint.pt',weights_only=True)
            with training.execution_device('cpu'):
                film,text,initial=training.models(task['config'],7,'cpu')
                for mode in ('original_baseline','gate'):
                    other_film,other_text,other_initial=training.models(c.config(mode,run_type='synthetic'),7,'cpu')
                    self.assertEqual(other_initial['film_sha256'],initial['film_sha256'])
                self.assertTrue(any(not torch.equal(last['model_state_dict'][k],v) for k,v in film.state_dict().items() if v.is_floating_point()))
                film.load_state_dict(best['model_state_dict']); text.load_state_dict(best['text_model_state_dict'])
                ds,_=datasets(task['config'],root,'AAPL')
                from film10.diagnostics import collect
                actual,arrays,_=collect(ds['val'],film,text,task['config'],'cpu')
            saved=torch.load(output/'validation_io.pt',weights_only=True)
            torch.testing.assert_close(actual['outputs'],saved['outputs'],rtol=0,atol=0)
            self.assertEqual(actual['outputs'].shape,(36,3,4))
            self.assertEqual(arrays['A_price'].shape,(36,5,20)); self.assertEqual(arrays['price_dates'].shape,(36,20))
            self.assertTrue(all(d[-1]==t for d,t in zip(arrays['price_dates'],actual['input_end_dates'])))
            training.validate_completed(task,root)

    def test_resume_exact_optimizer_rng_patience_and_cross_model_batch_order(self):
        with tempfile.TemporaryDirectory() as directory,contextlib.redirect_stdout(io.StringIO()),patch.object(training.run,'FiLM',TinyPrice):
            root=Path(directory); synthetic_frame().to_parquet(root/'AAPL.parquet',index=False)
            tasks=[c.task(root/name,'original_baseline','AAPL',7,run_type='synthetic',epochs=2) for name in ('continuous','resume')]
            training.fit(tasks[0],root,'a'*40,device='cpu')
            original_save=training.atomic_save
            def interrupted(path,value):
                original_save(path,value)
                if Path(path).name=='last_checkpoint.pt' and value['epoch']==1: raise RuntimeError('synthetic interruption')
            with patch.object(training,'atomic_save',side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError,'synthetic interruption'): training.fit(tasks[1],root,'a'*40,device='cpu')
            training.fit(tasks[1],root,'a'*40,resume=True,device='cpu')
            a,b=[torch.load(Path(t['output'])/'last_checkpoint.pt',weights_only=True) for t in tasks]
            self.assertEqual(a['patience_counter'],b['patience_counter']); self.assertEqual(a['optimizer_steps'],b['optimizer_steps'])
            for state in ('model_state_dict','text_model_state_dict'):
                for key in a[state]: torch.testing.assert_close(a[state][key],b[state][key],rtol=0,atol=0)
            for k,fields in a['optimizer_state_dict']['state'].items():
                for name,value in fields.items(): torch.testing.assert_close(value,b['optimizer_state_dict']['state'][k][name],rtol=0,atol=0)
            for field in ('torch','generator'): self.assertTrue(torch.equal(a['rng'][field],b['rng'][field]))
            self.assertEqual(a['rng']['python'],b['rng']['python']); self.assertEqual(a['rng']['numpy'],b['rng']['numpy'])
            self.assertEqual([r['val_mse'] for r in a['history']],[r['val_mse'] for r in b['history']])
            self.assertNotEqual(a['history'][0]['train_batch_order'],a['history'][1]['train_batch_order'])
            for mode in ('gate','head'):
                task=c.task(root/mode,mode,'AAPL',7,run_type='synthetic',epochs=2)
                training.fit(task,root,'a'*40,device='cpu')
                last=torch.load(Path(task['output'])/'last_checkpoint.pt',weights_only=True)
                self.assertEqual(last['initialization']['film_sha256'],a['initialization']['film_sha256'])
                self.assertEqual([r['train_batch_order'] for r in last['history']],[r['train_batch_order'] for r in a['history']])

    def test_570_queue_stub_smoke_separate_and_reuse(self):
        from film10 import queue
        with tempfile.TemporaryDirectory() as directory,contextlib.redirect_stdout(io.StringIO()):
            root=Path(directory); seen=[]
            def worker(task,*args,**kwargs):
                seen.append(task['id']); output=Path(task['output']); c.atomic(output/'completed.json',dict(synthetic_stub=True))
                return dict(epoch_seconds=1.)
            for family,count in (('baseline',30),('gate',270),('head',270)):
                mode='original_baseline' if family=='baseline' else family
                smoke=c.task(root,mode,'AAPL',7,run_type='smoke')
                c.atomic(root/'protocol'/f'smoke_{family}.json',dict(task=smoke))
                with (patch.object(c,'series',return_value=family),patch.object(queue,'check_preflight'),
                      patch.object(queue,'validate_completed',return_value={}),patch.object(queue,'run_worker',side_effect=worker)):
                    queue.queue(root,root,'a'*40,device='cuda:0')
                    self.assertEqual(len([s for s in seen if '/'+family+'/full/' in s]),count)
                    queue.queue(root,root,'a'*40,resume=True,device='cuda:0')
            self.assertEqual(len(seen),570); self.assertEqual(len(set(seen)),570)


if __name__=='__main__': unittest.main()
