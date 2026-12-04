import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from scale100 import common as c
from forecasting_task import run
from forecasting_task.data_provider.context_novelty import get_context_novelty_dataloader
from forecasting_task.mean_router_protocol import atomic_save
from scale100.q1_worker import verify,replay
from test_mean_lag_extension import toy_data


class TinyPrice(nn.Module):
    def __init__(self,args):
        super().__init__(); self.linear=nn.Linear(4,4)
    def forward(self,x,*args): return self.linear(x[:,-1:]).expand(-1,3,-1)


def frame():
    sample=toy_data()
    dates=[*pd.date_range('2021-01-01',periods=130),*pd.date_range('2022-01-03','2022-12-30',freq='B'),
           *pd.date_range('2023-01-03',periods=18,freq='B')]
    result=sample.iloc[np.arange(len(dates))%len(sample)].reset_index(drop=True)
    result['date']=[str(d.date()) for d in dates]; result['ticker']='SYN'
    return result


class Scale100ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_baselines_selection_full_vs_Q1_resume_optimizer_rng_and_replay(self):
        def factory(**kwargs):
            dataset,_=get_context_novelty_dataloader(**kwargs)
            train=kwargs['flag']=='train'
            return dataset,DataLoader(dataset,batch_size=32,shuffle=train,drop_last=train)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); frame().to_parquet(root/'SYN.parquet',index=False)
            for protocol in ('temporally_separated','full_validation_control'):
                def training(name,resume=False):
                    flags=['--model_type','FiLM','--text_family','mean_price_grid','--text_window','20',
                        '--selection_protocol',protocol,'--matched_original_baseline','--root_path',str(root),
                        '--data_path','SYN.parquet','--logdir',str(root/name/'output'),'--code_commit','a'*40,
                        '--num_epoch','2','--patience','10']
                    if resume: flags+=['--protocol_resume']
                    with (patch.object(run,'FiLM',TinyPrice),patch('torch.cuda.is_available',return_value=False),
                          patch('forecasting_task.data_provider.context_novelty.get_context_novelty_dataloader',side_effect=factory),
                          contextlib.redirect_stdout(io.StringIO())): run.main(flags)
                    return torch.load(root/name/'output/last_checkpoint.pt',weights_only=False)
                continuous=training(protocol+'_continuous')
                def interrupt(path,state):
                    atomic_save(path,state)
                    if Path(path).name=='last_checkpoint.pt' and state['epoch']==1: raise RuntimeError('interrupted')
                with patch('forecasting_task.mean_router_protocol.atomic_save',side_effect=interrupt):
                    with self.assertRaises(RuntimeError): training(protocol+'_resume')
                actual=training(protocol+'_resume',True)
                self.assertEqual(actual['patience_counter'],continuous['patience_counter'])
                self.assertTrue(torch.equal(actual['rng']['generator'],continuous['rng']['generator']))
                for key in actual['model_state_dict']:
                    torch.testing.assert_close(actual['model_state_dict'][key],continuous['model_state_dict'][key],rtol=0,atol=0)
                for key,state in actual['optimizer_state_dict']['state'].items():
                    for field,value in state.items(): torch.testing.assert_close(value,continuous['optimizer_state_dict']['state'][key][field],rtol=0,atol=0)
                task=dict(id='control',series='q1' if protocol=='temporally_separated' else 'full',
                    kind='controls' if protocol=='temporally_separated' else 'baseline',cell='matched_baseline',backbone='FiLM',
                    ticker='SYN',seed=7,config=c.mean_config(20),output=str(root/(protocol+'_resume')/'output'))
                with patch.object(run,'FiLM',TinyPrice):
                    verified=verify(task,root,'a'*40,epochs=2)
                    result=replay(verified,root,root/(protocol+'.pt'))
                self.assertEqual(set(result)-{'source'},{'val'} if task['series']=='q1' else {'val','test'})
                proof=actual['evidence']
                if task['series']=='q1':
                    expected=proof['assignments']['expert_selection']['windows']
                    self.assertLess(expected,proof['windows']['val']['windows'])
                    self.assertEqual(actual['args']['expert_selection_period'],['2022-01-01','2022-04-01'])
                else:
                    self.assertNotIn('assignments',proof)
                    self.assertEqual(actual['args']['expert_selection_period'],['2022-01-01','2023-01-01'])
                    self.assertEqual(proof['protocol'],'full_validation_control')
            # Audit the five-head expert initialization as well as both joint-head controls.
            output=root/'q1_expert/output'
            flags=['--model_type','FiLM','--text_family','mean_price_grid','--text_window','20',
                '--selection_protocol','temporally_separated','--root_path',str(root),'--data_path','SYN.parquet',
                '--logdir',str(output),'--code_commit','a'*40,'--num_epoch','1','--patience','10']
            with (patch.object(run,'FiLM',TinyPrice),patch('torch.cuda.is_available',return_value=False),
                  patch('forecasting_task.data_provider.context_novelty.get_context_novelty_dataloader',side_effect=factory),
                  contextlib.redirect_stdout(io.StringIO())):
                run.main(flags)
            task=dict(id='expert',series='q1',kind='experts',cell='mean20_l1-5',backbone='FiLM',ticker='SYN',seed=7,
                      config=c.mean_config(20),output=str(output))
            with patch.object(run,'FiLM',TinyPrice):
                verified=verify(task,root,'a'*40,epochs=1)
                saved=torch.load(output/'best_checkpoint.pt',weights_only=False)
                saved['args']['common_initialization']['heads_sha256']='0'*64
                from scale100.q1_worker import training_proof
                with self.assertRaisesRegex(ValueError,'initialization differs'):
                    training_proof(saved,torch.load(output/'last_checkpoint.pt',weights_only=False),task,root)

    def test_preserved_full_worker_recovers_csv_without_training_or_source_changes(self):
        script=r'''
import contextlib,io,json,tempfile
from pathlib import Path
from unittest.mock import patch
import torch
from torch.utils.data import DataLoader
from forecasting_task import run
from forecasting_task.data_provider.context_novelty import get_context_novelty_dataloader
from test_mean_lag_extension import toy_data
from scale100.full_worker import inspect,replay,inventory
from scale100 import common as c
import mean_uniform_audit as audit
with tempfile.TemporaryDirectory() as directory:
    root=Path(directory); toy_data().to_parquet(root/'SYN.parquet',index=False)
    proof=inventory(dict(data=str(root),names=['SYN']))['SYN']['evidence']
    assert set(proof['windows'])=={'train','val','test'} and 'assignments' not in proof
    import sys
    assert 'forecasting_task.mean_router_protocol' not in sys.modules
    output=root/'mean80_uniform/output'
    def factory(**kwargs):
        ds,_=get_context_novelty_dataloader(**kwargs)
        training=kwargs['flag']=='train'
        return ds,DataLoader(ds,batch_size=32,shuffle=training,drop_last=training)
    flags=['--model_type','FiLM','--text_family','mean_price_grid','--text_window','80','--group_weight_condition','uniform',
        '--num_epoch','1','--patience','10','--root_path',str(root),'--data_path','SYN.parquet','--logdir',str(output),
        '--code_commit','a'*40,'--save_window_io']
    with patch('forecasting_task.data_provider.context_novelty.get_context_novelty_dataloader',side_effect=factory), \
         patch('torch.cuda.is_available',return_value=False),audit.original.execution_device(torch.device('cpu')),contextlib.redirect_stdout(io.StringIO()):
        run.main(flags)
    config=audit.CONFIGS['mean80_uniform']; expected=audit.original.shared.expected_config(audit.original.MODE,'SYN',7,1,'a'*40,root,config)
    audit.original.shared.completion(output.parent,expected,elapsed=1)
    before=c.sha256(output/'best_checkpoint.pt')
    table=output/'validation_group_diagnostics.csv'; table.rename(output/'preserved_group_diagnostics.csv')
    with patch.object(run,'main',side_effect=AssertionError('No new fitting')):
        verified,recovered=inspect(output,config,root,'a'*40,'SYN',7,audit.original.prior.ReplayCache(root),epochs=1)
        assert recovered
        values=replay(verified,root/'replayed.pt')
        again=replay(verified,root/'replayed.pt')
        assert values['val']['predictions'].shape[1:]==(3,4)
        assert not table.exists() and c.sha256(output/'best_checkpoint.pt')==before
print('FULL_WORKER_RECOVERY_OK')
'''
        env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,(c.FULL_CODE,c.FULL_CODE/'forecasting_task',c.FULL_CODE/'tests',c.ROOT))))
        env.pop('FINTEXTS_COHORT_FILE',None)
        output=subprocess.check_output([os.sys.executable,'-c',script],cwd=c.FULL_CODE,env=env,text=True,stderr=subprocess.STDOUT)
        self.assertIn('FULL_WORKER_RECOVERY_OK',output)


if __name__=='__main__': unittest.main()
