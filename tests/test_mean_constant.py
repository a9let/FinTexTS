import contextlib
import copy
import csv
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import torch
from torch.utils.data import DataLoader

from forecasting_task import run
from forecasting_task.models.GroupText import build_text_model, TEXT_GROUPS
from forecasting_task.experiment_evidence import state_fingerprint
from forecasting_task.data_provider.context_novelty import get_context_novelty_dataloader
import group_gate_audit
import mean_constant_audit as audit
import run_mean_constant_grid as queue
import analyze_mean_constant_grid as analysis
from mean_constant_artifacts import verify_constant_weights, inspect_constant, reuse_candidate, check_reuse_reference, export_price
from mean_constant_tables import quarter_rows, quarter_pairs, extra_tables
from mean_uniform_windows import load_windows
from test_mean_lag_extension import toy_data


class MeanConstantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def model(self,window,condition,lags=(1,5)):
        return build_text_model(dict(text_temporal_pool='group_gate_experiment',text_family='mean_price_grid',
            family_hidden_size=32,text_window=window,group_weight_condition=condition,price_gate_lags=list(lags),
            hidden_size=64,pred_len=3,num_layers=1))

    def test_three_conditions_same_start_rng_masks_and_lags(self):
        for window in audit.WINDOWS:
            for batch in (1,3):
                price,text,film = torch.randn(batch,64,4),torch.randn(batch,max(64,window),5,384),torch.randn(batch,3,4)
                text[:,:,0]=0
                text[:,-window:,1]=0; text[:,-2,1,0]=1
                text[:,-window:,2]=0; text[:,-2,2]=1; text[:,-1,2]=-1
                kwargs=dict(price_window=price,text_window=text,novelty=torch.ones(batch,5),pair_available=torch.ones(batch,5))
                forecasts=[]; hashes=[]; rng=[]
                for mode in ('uniform','learnable_constant','price_only'):
                    torch.manual_seed(17)
                    model=self.model(window,mode)
                    rng.append(torch.get_rng_state()); hashes.append(state_fingerprint(model.group_mlps))
                    value,detail=model(film,price[:,-1],text[:,-1],return_details=True,**kwargs)
                    forecasts.append(value)
                    torch.testing.assert_close(detail['weights'],torch.full((batch,5),.2),rtol=0,atol=0)
                    self.assertTrue((detail['contributions'][:,0]==0).all())
                    self.assertTrue(detail['present'][:,1:].all())
                    if mode=='learnable_constant':
                        self.assertEqual(list(dict(model.gate.named_parameters())),['b'])
                        for lags in audit.original.LAG_SETS:
                            other=self.model(window,mode,lags)
                            other.load_state_dict(model.state_dict())
                            changed=dict(kwargs,price_window=price*10)
                            torch.testing.assert_close(other(film,price[:,-1],text[:,-1],**changed),value,rtol=0,atol=0)
                        empty=torch.zeros_like(text)
                        actual=model(film,price[:,-1],empty[:,-1],**dict(kwargs,text_window=empty))
                        torch.testing.assert_close(actual,.9*film+.1*price[:,-1:],rtol=1e-6,atol=1e-7)
                self.assertEqual(len(set(hashes)),1)
                for a in rng[1:]: self.assertTrue(torch.equal(a,rng[0]))
                for a in forecasts[1:]: torch.testing.assert_close(a,forecasts[0],rtol=0,atol=0)

    def test_constant_gradients_optimization_and_restoration(self):
        model=self.model(20,'learnable_constant')
        film=torch.nn.Linear(4,12)
        x,text=torch.randn(4,64,4),torch.randn(4,64,5,384)
        optimizer=torch.optim.Adam([*film.parameters(),*model.parameters()],lr=.001)
        self.assertEqual(sum(p.numel() for p in model.gate.parameters()),5)
        kwargs=dict(price_window=x,text_window=text,novelty=torch.zeros(4,5),pair_available=torch.zeros(4,5))
        prediction=model(film(x[:,-1]).reshape(4,3,4),x[:,-1],text[:,-1],**kwargs)
        prediction.square().mean().backward()
        self.assertGreater(model.gate.b.grad.abs().sum().item(),0)
        for head in model.group_mlps.values(): self.assertGreater(head[0].weight.grad.abs().sum().item(),0)
        self.assertGreater(film.weight.grad.abs().sum().item(),0)
        optimizer.step()
        self.assertGreater(model.gate.b.abs().sum().item(),0)
        out,detail=model(film(x[:,-1]).reshape(4,3,4),x[:,-1],text[:,-1],return_details=True,**kwargs)
        torch.testing.assert_close(detail['weights'].sum(1),torch.ones(4))
        torch.testing.assert_close(detail['weights'],detail['weights'][:1].expand(4,-1),rtol=0,atol=0)
        clone=self.model(20,'learnable_constant'); clone.load_state_dict(model.state_dict(),strict=True)
        other,d2=clone(film(x[:,-1]).reshape(4,3,4),x[:,-1],text[:,-1],return_details=True,**kwargs)
        torch.testing.assert_close(out,other,rtol=0,atol=0)
        torch.testing.assert_close(detail['contributions'],d2['contributions'],rtol=0,atol=0)

    def test_synthetic_runner_checkpoint_reuse_and_fresh_uniform_proof(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); toy_data().to_parquet(root/'SYN.parquet',index=False)
            def factory(**kwargs):
                ds,_=get_context_novelty_dataloader(**kwargs)
                train=kwargs['flag']=='train'
                return ds,DataLoader(ds,batch_size=32,shuffle=train,drop_last=train)
            outputs={}; audited={}
            for mode in ('uniform','learnable_constant','price_only'):
                output=root/mode/'output'; outputs[mode]=output
                flags=['--model_type','FiLM','--text_family','mean_price_grid','--text_window','80',
                       '--group_weight_condition',mode,'--code_commit','a'*40,'--num_epoch','2','--patience','10',
                       '--root_path',str(root),'--data_path','SYN.parquet','--logdir',str(output),'--save_window_io']
                with (patch('forecasting_task.data_provider.context_novelty.get_context_novelty_dataloader',side_effect=factory),
                      patch('torch.cuda.is_available',return_value=False),audit.original.execution_device(torch.device('cpu')),
                      contextlib.redirect_stdout(io.StringIO())):
                    run.main(flags)
                config=dict(audit.CONFIGS['mean80_constant'],group_weight_condition=mode)
                expected=queue.shared.expected_config(audit.original.MODE,'SYN',7,2,'a'*40,root,config)
                queue.shared.completion(output.parent,expected,elapsed=1.)
                with patch.object(audit.original,'EPOCH_LIMIT',2),patch.object(group_gate_audit,'EPOCH_LIMIT',2):
                    inspected=audit.original.checked_run(output.parent,config,root,'a'*40,'SYN',7,audit.original.prior.ReplayCache(root))
                audited[mode]=inspected
                proof=audit.initialized_constant(inspected,80)
                self.assertTrue(proof['initial_predictions_equal'])
            table_root=root/'tables'; table_root.mkdir()
            records={('mean80_'+('constant' if mode=='learnable_constant' else 'uniform' if mode=='uniform' else 'l1-5'),'SYN',7):r
                     for mode,r in audited.items()}
            windows={(cell,ticker,seed,split):load_windows(r,split) for (cell,ticker,seed),r in records.items() for split in ('val','test')}
            extra_tables(table_root,[],records,windows,[])
            with (table_root/'constant_weights.csv').open(encoding='utf-8-sig') as handle:
                self.assertEqual(len(list(csv.DictReader(handle))),5)
            with (table_root/'price_by_date.csv').open(encoding='utf-8-sig') as handle:
                self.assertGreater(len(list(csv.DictReader(handle))),0)
            # Opt-in export rebuilds eval models without training or writing sources.
            price_output=outputs['price_only']
            (price_output/'validation_group_diagnostics.csv').rename(price_output/'validation_group_diagnostics.original.csv')
            export_args=SimpleNamespace(output=root/'exports',data=root,analysis_root=root/'missing_index',
                                        price_root=root/'price',extension_root=root/'extension',report_name='check')
            export_args.extension_root.mkdir()
            (export_args.extension_root/'code_commit.txt').write_text('a'*40)
            before=queue.shared.file_hash(price_output/'best_checkpoint.pt')
            with (patch.object(audit.original,'EPOCH_LIMIT',2),patch.object(audit,'WINDOWS',(80,)),
                  patch.object(audit.original,'LAG_SETS',((1,5),)),patch.object(audit.original,'PAIRS',(('SYN',7),)),
                  patch.object(audit.uniform,'resolve_control',return_value=price_output),
                  patch.object(run,'main',side_effect=AssertionError('No training allowed'))):
                export_price(export_args,'b'*40)
            table=export_args.output/'price_exports/check/exports.csv'
            with table.open(encoding='utf-8-sig') as handle:
                exported=list(csv.DictReader(handle))
            self.assertEqual(exported[0]['status'],'exported',exported)
            self.assertFalse((price_output/'validation_group_diagnostics.csv').exists())
            self.assertEqual(before,queue.shared.file_hash(price_output/'best_checkpoint.pt'))
            output=outputs['learnable_constant']; queue.verify_io(output.parent)
            verify_constant_weights(output)
            saved=torch.load(output/'best_checkpoint.pt',weights_only=True)
            text=build_text_model(saved['args']['text_model_config'],saved['args']['group_weight_mode'])
            with audit.original.execution_device(torch.device('cpu')):
                film=run.FiLM(SimpleNamespace(**saved['args']))
            text.load_state_dict(saved['text_model_state_dict']); film.load_state_dict(saved['model_state_dict'])
            self.assertNotEqual(state_fingerprint(film),saved['args']['common_initialization']['film_sha256'])
            self.assertEqual(sum(len(g['params']) for g in saved['optimizer_state_dict']['param_groups']),
                             len(list(film.parameters()))+11)
            ds,loader=factory(seq_len=64,label_len=16,pred_len=3,flag='val',used_col_prefixes=list(TEXT_GROUPS),
                              root_path=str(root),data_path='SYN.parquet',batch_size=32,extended_text_window=80)
            with audit.original.execution_device(torch.device('cpu')),torch.no_grad():
                replay=run._run_epoch(loader,ds,film,text,SimpleNamespace(**saved['args']),torch.device('cpu'),collect_io=True)
            stored=torch.load(output/'validation_io.pt',weights_only=True)
            torch.testing.assert_close(replay[3],stored['outputs'],rtol=0,atol=0)
            # Reuse only a complete source after its immutable artifacts are checked.
            destination=root/'reuse'/'full'/'mean80_constant'/'SYN'/'seed7'
            args=SimpleNamespace(data=root,reuse_root=[root/'sources'])
            source=args.reuse_root[0]/'full'/'mean80_constant'/'SYN'/'seed7'
            source.parent.mkdir(parents=True); output.parent.rename(source)
            with (patch.object(audit.original,'EPOCH_LIMIT',2),patch.object(group_gate_audit,'EPOCH_LIMIT',2),
                  patch('mean_constant_artifacts.audit.inspect_uniform',return_value=inspected)):
                self.assertTrue(reuse_candidate(args,'mean80_constant','SYN',7,destination,audit.CONFIGS['mean80_constant']))
                self.assertIsNotNone(check_reuse_reference(destination,audit.CONFIGS['mean80_constant'],root,'SYN',7))
                with (source/'output/history.jsonl').open('a') as handle: handle.write(' ')
                with self.assertRaisesRegex(ValueError,'source changed'):
                    check_reuse_reference(destination,audit.CONFIGS['mean80_constant'],root,'SYN',7)

    def test_quarters_exclude_crossing_horizons_and_missing_pairs(self):
        payload=dict(target_dates=[['2022-03-29','2022-03-30','2022-03-31'],
                    ['2022-03-30','2022-03-31','2022-04-01'],['2022-04-01','2022-04-02','2022-04-03']],
                     mse=np.array([1.,1000.,3.]),mae=np.array([1.,1000.,3.]))
        windows={('mean10_uniform','AAPL',7,'val'):payload}
        rows=quarter_rows(windows)
        self.assertEqual([r['mse'] for r in rows],[1.,3.])
        self.assertEqual([r['excluded_boundary_windows'] for r in rows],[1,1])
        _,summary=quarter_pairs(rows,[('mean10_uniform','mean10_constant')],{})
        self.assertTrue(all(r['status']=='partial' for r in summary))

    def test_missing_controls_are_reported_and_no_date_intersection(self):
        with tempfile.TemporaryDirectory() as directory,contextlib.redirect_stdout(io.StringIO()):
            root=Path(directory)
            args=SimpleNamespace(data=root,analysis_root=root)
            with (patch.object(audit.uniform,'preflight',return_value=[]),patch.object(audit.uniform,'read_index',return_value=({},{})),
                  patch.object(audit,'inspect_uniform',side_effect=FileNotFoundError('Missing real uniform checkpoint'))):
                records=audit.preflight(args)
            self.assertEqual(len(records),150)
            self.assertTrue(all(r['status']=='partial' and 'Missing real uniform' in r['reason'] for r in records))
            self.assertEqual(list(root.iterdir()),[])
        windows={(cell,ticker,seed,'val'):dict(input_end_dates=['2022-01-03'])
                 for cell in ('a','b') for ticker,seed in audit.original.PAIRS}
        windows['a','AAPL',7,'val']['input_end_dates']=['2022-01-04']
        with self.assertRaisesRegex(ValueError,'no silent intersection'):
            analysis.block_interval('a','b','val',windows,20)

    def test_queue_155_unique_skip_and_explicit_archive(self):
        self.assertEqual(len(set(queue.jobs())),155)
        self.assertEqual(sum(j[0]=='checks' for j in queue.jobs()),5)
        with tempfile.TemporaryDirectory() as directory,contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            data,results = root/'data',root/'results'
            data.mkdir()
            for ticker in (*queue.shared.TICKERS,'NVDA'):
                (data/(ticker+'.parquet')).touch()
            args = SimpleNamespace(data=data,output=results,archive_incomplete=False,reuse_root=[])
            calls = []
            def training(command,log,code):
                flags = dict(zip(command[4::2],command[5::2]))
                self.assertEqual(flags['--group_weight_condition'],'learnable_constant')
                self.assertIn('--save_window_io',command)
                symbol,seed = flags['--data_path'].split('.')[0],int(flags['--seed'])
                config = audit.CONFIGS[f'mean{flags["--text_window"]}_constant']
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
                path = results/'full'/'mean10_constant'/'AAPL'/'seed7'
                (path/'output'/'stub.json').write_text('{}')
                with self.assertRaises(ValueError):
                    queue.train(args,'a'*40)
                self.assertEqual((path/'output'/'stub.json').read_text(),'{}')
                args.archive_incomplete = True
                queue.train(args,'a'*40)
                self.assertEqual(len(calls),156)
                self.assertTrue(path.with_name('seed7.incomplete-1').is_dir())

    def test_report_twenty_five_cells_pair_signs_and_archive(self):
        rows,runs,windows = [],{},{}
        for name,w,lags in analysis.definitions():
            val = (100-w)/1000 if lags=='constant' else .12
            test = w/1000 if lags=='constant' else .04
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
                  patch.object(analysis,'historical_references',return_value=[]),patch('mean_constant_tables.extra_tables')):
                analysis.analyze(args,'a'*40)
            report = root/'diagnostics'/'final'
            with (report/'cells.csv').open(encoding='utf-8-sig') as handle:
                self.assertEqual(len(list(csv.DictReader(handle))),25)
            provenance = json.loads((report/'provenance.json').read_text())
            self.assertEqual(provenance['validation_winner'],'mean80_constant')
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
