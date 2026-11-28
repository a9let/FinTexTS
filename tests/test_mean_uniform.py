import contextlib
import copy
import csv
import io
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import torch

from forecasting_task import run
from forecasting_task.models.GroupText import build_text_model
from forecasting_task.experiment_evidence import state_fingerprint
from forecasting_task.gate_diagnostics import write_gate_validation
from forecasting_task.window_evidence import window_evidence
import group_gate_audit
import mean_uniform_audit as audit
import run_mean_uniform_grid as queue
import analyze_mean_uniform_grid as analysis
from mean_uniform_windows import load_windows
from test_mean_lag_extension import toy_data

ROOT = Path(__file__).resolve().parents[1]


class MeanUniformTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def model(self,window,weights,lags=(1,5)):
        return build_text_model(dict(text_temporal_pool=audit.original.MODE,text_family=audit.original.MEAN_GRID,
            family_hidden_size=32,text_window=window,group_weight_condition=weights,price_gate_lags=list(lags),
            hidden_size=64,pred_len=3,num_layers=1))

    def test_uniform_all_windows_shapes_rng_masks_bias_and_lag_invariance(self):
        for window in audit.WINDOWS:
            for batch in (1,3):
                x = torch.randn(batch,64,4)
                text = torch.randn(batch,max(64,window),5,384)
                text[:,:,0] = 0
                text[:, -window:,1] = 0
                text[:,-2,1,0] = 1  # Historical text exists but today's vector is missing.
                text[:,-2,2] = 1
                text[:,-1,2] = -1
                text[:, -window:-2,2] = 0  # Cancellation must retain group presence.
                film = torch.randn(batch,3,4)
                initial = []
                predictions = []
                for lags in audit.original.LAG_SETS:
                    torch.manual_seed(17)
                    price = self.model(window,'price_only',lags)
                    price_rng = torch.get_rng_state().clone()
                    torch.manual_seed(17)
                    uniform = self.model(window,'uniform',lags)
                    self.assertTrue(torch.equal(price_rng,torch.get_rng_state()))
                    self.assertEqual(state_fingerprint(price.group_mlps),state_fingerprint(uniform.group_mlps))
                    self.assertIsNone(uniform.gate)
                    self.assertFalse(any('gate.' in name for name,_ in uniform.named_parameters()))
                    self.assertFalse(any('gate.' in name for name in uniform.state_dict()))
                    kwargs = dict(price_window=x,text_window=text,novelty=torch.ones(batch,5),pair_available=torch.ones(batch,5))
                    expected = price(film,x[:,-1],text[:,-1],**kwargs)
                    output,detail = uniform(film,x[:,-1],text[:,-1],return_details=True,**kwargs)
                    torch.testing.assert_close(output,expected,rtol=0,atol=0)
                    torch.testing.assert_close(detail['weights'],torch.full((batch,5),.2),rtol=0,atol=0)
                    self.assertTrue((detail['contributions'][:,0]==0).all())
                    self.assertTrue(detail['present'][:,1].all())
                    self.assertTrue(detail['present'][:,2].all())
                    predictions.append(output)
                    clone = self.model(window,'uniform',lags)
                    clone.load_state_dict(uniform.state_dict(),strict=True)
                    torch.testing.assert_close(clone(film,x[:,-1],text[:,-1],**kwargs),output,rtol=0,atol=0)
                    outside = text.clone()
                    outside[:,:-window] = 200
                    torch.testing.assert_close(uniform(film,x[:,-1],outside[:,-1],**{**kwargs,'text_window':outside}),output,rtol=0,atol=0)
                    empty = torch.zeros_like(text)
                    empty_y = uniform(film,x[:,-1],empty[:,-1],**{**kwargs,'text_window':empty})
                    torch.testing.assert_close(empty_y,.9*film+.1*x[:,-1:],rtol=1e-6,atol=1e-7)
                for output in predictions[1:]:
                    torch.testing.assert_close(output,predictions[0],rtol=0,atol=0)

    def test_price_forward_matches_pinned_base(self):
        namespace = {'__name__':'original_group_gate'}
        source = subprocess.check_output(['git','show',f'{audit.BASE_SHA}:forecasting_task/models/GroupGateExperiment.py'],text=True)
        exec(compile(source,'original_group_gate.py','exec'),namespace)
        for window in audit.WINDOWS:
            for lags in audit.original.LAG_SETS:
                config = dict(text_family='mean_price_grid',family_hidden_size=32,text_window=window,
                              group_weight_condition='price_only',price_gate_lags=lags,hidden_size=64,pred_len=3,num_layers=1)
                torch.manual_seed(7)
                old = namespace['GroupGateExperiment'](**config).eval()
                torch.manual_seed(7)
                new = self.model(window,'price_only',lags).eval()
                with torch.no_grad():
                    old.gate.weight.normal_()
                    old.gate.bias.normal_()
                new.load_state_dict(old.state_dict(),strict=True)
                x,text,film = torch.randn(2,64,4),torch.randn(2,max(64,window),5,384),torch.randn(2,3,4)
                text[0,:,0] = 0
                kwargs = dict(price_window=x,text_window=text,novelty=torch.rand(2,5),pair_available=torch.ones(2,5))
                torch.testing.assert_close(new(film,x[:,-1],text[:,-1],**kwargs),
                                           old(film,x[:,-1],text[:,-1],**kwargs),rtol=0,atol=0)

    def test_synthetic_runner_uniform_gradients_checkpoint_and_io(self):
        from forecasting_task.data_provider.context_novelty import get_context_novelty_dataloader
        from torch.utils.data import DataLoader
        frame = toy_data()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frame.to_parquet(root/'SYN.parquet',index=False)
            output = root/'uniform'/'output'
            def factory(**kwargs):
                dataset,_ = get_context_novelty_dataloader(**kwargs)
                train = kwargs['flag']=='train'
                return dataset,DataLoader(dataset,batch_size=32,shuffle=train,drop_last=train)
            flags = ['--model_type','FiLM','--text_family','mean_price_grid','--text_window','80',
                     '--group_weight_condition','uniform','--code_commit','a'*40,'--num_epoch','1',
                     '--patience','10',
                     '--root_path',str(root),'--data_path','SYN.parquet','--logdir',str(output),'--save_window_io']
            with (patch('forecasting_task.data_provider.context_novelty.get_context_novelty_dataloader',side_effect=factory),
                  patch('torch.cuda.is_available',return_value=False),audit.original.execution_device(torch.device('cpu')),
                  contextlib.redirect_stdout(io.StringIO())):
                run.main(flags)
            saved = torch.load(output/'best_checkpoint.pt',weights_only=True)
            self.assertEqual(saved['group_coefficient_mode'],'fixed_uniform')
            config = audit.CONFIGS['mean80_uniform']
            with (patch.object(audit.original,'EPOCH_LIMIT',1),patch.object(group_gate_audit,'EPOCH_LIMIT',1)):
                expected = queue.shared.expected_config(audit.original.MODE,'SYN',7,1,'a'*40,root,config)
                queue.shared.completion(output.parent,expected,elapsed=1.)
                queue.verify_io(output.parent)
                inspected = audit.original.checked_run(output.parent,config,root,'a'*40,'SYN',7,audit.original.prior.ReplayCache(root))
            validation = load_windows(inspected,'val')
            legacy = output/'validation_io.legacy.pt'
            (output/'validation_io.pt').rename(legacy)
            reconstructed = load_windows(inspected,'val')
            torch.testing.assert_close(validation['outputs'],reconstructed['outputs'],rtol=0,atol=0)
            legacy.rename(output/'validation_io.pt')
            args = SimpleNamespace(**saved['args'])
            with audit.original.execution_device(torch.device('cpu')):
                film = run.FiLM(args)
            text = build_text_model(saved['args']['text_model_config'],saved['args']['group_weight_mode'])
            film.load_state_dict(saved['model_state_dict'])
            text.load_state_dict(saved['text_model_state_dict'])
            val_ds,val_loader = factory(seq_len=64,label_len=16,pred_len=3,flag='val',
                used_col_prefixes=list(audit.original.TEXT_GROUPS),root_path=str(root),data_path='SYN.parquet',
                batch_size=32,extended_text_window=80)
            with audit.original.execution_device(torch.device('cpu')),torch.no_grad():
                replay = run._run_epoch(val_loader,val_ds,film,text,args,torch.device('cpu'),collect_io=True)
            torch.testing.assert_close(replay[3],validation['outputs'],rtol=0,atol=0)
            optimizer = torch.optim.Adam([*film.parameters(),*text.parameters()],lr=.001)
            self.assertEqual(sum(len(g['params']) for g in optimizer.param_groups),
                             len(list(film.parameters()))+10)
            dataset,loader = factory(seq_len=64,label_len=16,pred_len=3,flag='train',used_col_prefixes=list(audit.original.TEXT_GROUPS),
                                    root_path=str(root),data_path='SYN.parquet',batch_size=32,extended_text_window=80)
            # A nonempty independent batch reaches every head, including groups absent in this fixture.
            x = torch.randn(3,64,4)
            e = torch.randn(3,80,5,384)
            with audit.original.execution_device(torch.device('cpu')):
                financial = film(x,torch.zeros(3,64,3),torch.zeros(3,19,4),torch.zeros(3,19,3))
                forecast = text(financial,x[:,-1],e[:,-1],text_window=e,price_window=x,
                                novelty=torch.zeros(3,5),pair_available=torch.zeros(3,5))
                forecast.square().mean().backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in film.parameters()))
            for group in audit.original.TEXT_GROUPS:
                self.assertGreater(text.group_mlps[group][0].weight.grad.abs().sum().item(),0)

    def test_normal_source_resolution_and_no_q1_substitution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(price_root=root/'price',extension_root=root/'extension')
            args.price_root.mkdir()
            normal = root/'normal_source'/'normal'
            decision = dict(source='historical',records=[dict(ticker='AAPL',seed=7,status='full',path=str(normal))])
            (args.price_root/'reused_control.json').write_text(json.dumps(decision))
            self.assertEqual(audit.resolve_control(args,20,(1,5),'AAPL',7,{}),normal/'output')
            key = 20,'1,5','AAPL',7
            table_only = SimpleNamespace(price_root=root/'without_decision',extension_root=args.extension_root)
            self.assertEqual(audit.resolve_control(table_only,20,(1,5),'AAPL',7,
                                                   {key:{'output':str(normal/'output')}}),normal/'output')
            with self.assertRaisesRegex(ValueError,'disagrees'):
                audit.resolve_control(args,20,(1,5),'AAPL',7,{key:{'output':str(root/'wrong')}})
            output = normal/'output'
            output.mkdir(parents=True)
            (output/'summary.json').write_text('{}')
            torch.save({'args':{'selection_protocol':'temporally_separated'}},output/'best_checkpoint.pt')
            with self.assertRaisesRegex(ValueError,'Q1'):
                audit.inspect_control(args,20,(1,5),'AAPL',7,None,{}, {})

    def test_queue_155_unique_skip_and_explicit_archive(self):
        self.assertEqual(len(set(queue.jobs())),155)
        self.assertEqual(sum(j[0]=='checks' for j in queue.jobs()),5)
        with tempfile.TemporaryDirectory() as directory,contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            data,results = root/'data',root/'results'
            data.mkdir()
            for ticker in (*queue.shared.TICKERS,'NVDA'):
                (data/(ticker+'.parquet')).touch()
            args = SimpleNamespace(data=data,output=results,archive_incomplete=False)
            calls = []
            def training(command,log,code):
                flags = dict(zip(command[4::2],command[5::2]))
                self.assertEqual(flags['--group_weight_condition'],'uniform')
                self.assertIn('--save_window_io',command)
                symbol,seed = flags['--data_path'].split('.')[0],int(flags['--seed'])
                config = audit.CONFIGS[f'mean{flags["--text_window"]}_uniform']
                expected = queue.shared.expected_config(audit.original.MODE,symbol,seed,int(flags['--num_epoch']),
                                                       'a'*40,data,config)
                output = Path(flags['--logdir'])
                output.mkdir()
                (output/'stub.json').write_text(json.dumps(expected))
                log.write_text('synthetic')
                calls.append(command)
                return 0
            def completion(destination,expected,elapsed=None):
                if json.loads((destination/'output'/'stub.json').read_text())!=expected:
                    raise ValueError('incompatible')
                return {'wall_seconds':1.}
            with (patch.object(queue.torch.cuda,'is_available',return_value=True),
                  patch.object(queue.torch,'empty',return_value=torch.zeros(1)),
                  patch.object(queue.shared,'execute_training',side_effect=training),
                  patch.object(queue.shared,'completion',side_effect=completion),
                  patch.object(queue,'verify_io')):
                queue.train(args,'a'*40)
                queue.train(args,'a'*40)
                self.assertEqual(len(calls),155)
                path = results/'full'/'mean10_uniform'/'AAPL'/'seed7'
                (path/'output'/'stub.json').write_text('{}')
                with self.assertRaises(ValueError):
                    queue.train(args,'a'*40)
                self.assertEqual((path/'output'/'stub.json').read_text(),'{}')
                args.archive_incomplete = True
                queue.train(args,'a'*40)
                self.assertEqual(len(calls),156)
                self.assertTrue(path.with_name('seed7.incomplete-1').is_dir())

    def test_report_twenty_cells_pair_signs_and_archive(self):
        rows,runs,windows = [],{},{}
        for name,w,lags in analysis.definitions():
            val = (100-w)/1000 if lags is None else .12
            test = w/1000 if lags is None else .04
            for ticker,seed in audit.original.PAIRS:
                row = dict(cell=name,window=w,lags='',group_weights='price_only' if lags else 'uniform',
                           ticker=ticker,seed=seed,status='full',val_mse=val,val_mae=val,test_mse=test,test_mae=test)
                rows.append(row)
                runs[name,ticker,seed] = row,{},{}
                for split,error in (('val',val),('test',test)):
                    windows[name,ticker,seed,split] = dict(input_end_dates=['2023-01-03','2023-01-04'],
                        target_dates=[['2023-01-04']*3,['2023-01-05']*3],
                        inputs=torch.zeros(2,64,4),ground_truths=torch.zeros(2,3,4),
                        mse=np.full(2,error),mae=np.full(2,error))
        with tempfile.TemporaryDirectory() as directory,contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            args = SimpleNamespace(output=root,report_name='final',data=root,baseline_root=root)
            with (patch.object(analysis,'collect',return_value=(rows,runs,windows,{},None)),
                  patch.object(analysis.audit.original,'compare_grid_runs',return_value=1),
                  patch.object(analysis,'historical_references',return_value=[])):
                analysis.analyze(args,'a'*40)
            report = root/'diagnostics'/'final'
            with (report/'cells.csv').open(encoding='utf-8-sig') as handle:
                self.assertEqual(len(list(csv.DictReader(handle))),20)
            provenance = json.loads((report/'provenance.json').read_text())
            self.assertEqual(provenance['validation_winner'],'mean80_uniform')
            self.assertTrue(provenance['test_previously_inspected'])
            with zipfile.ZipFile(report.parent/'final.zip') as archive:
                self.assertIn('REPORT.md',archive.namelist())
            self.assertLess(analysis.delta(.01,.02),0)
            damaged = copy.deepcopy(windows)
            damaged['mean10_uniform','AAPL',7,'test']['target_dates'][0] = ['2023-02-01']*3
            with patch.object(analysis.audit.original,'compare_grid_runs',return_value=1):
                pairs = analysis.paired('mean10_l1-5','mean10_uniform',runs,damaged)
            self.assertEqual(pairs[0]['status'],'mismatch')


if __name__=='__main__':
    unittest.main()
