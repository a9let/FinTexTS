import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from scale100 import common as c,pipeline,full_reports,report


def args(root,names=None):
    return SimpleNamespace(output=root,data=root/'data',cohort=c.COHORT,names=names or c.cohort()['tickers'],
        scope='full',sha='a'*40,legacy_runs=root/'legacy',resume=True,report_name='final')


class FullOnlyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def setUp(self):
        self.environment=patch.dict(os.environ)
        self.environment.start()
        os.environ.pop('FINTEXTS_COHORT_FILE',None)

    def tearDown(self): self.environment.stop()

    def test_exact_plan_order_and_legacy_default(self):
        jobs=c.tasks('/output',c.cohort()['tickers'],'full')
        self.assertEqual(len(jobs),6300); self.assertEqual(len({t['id'] for t in jobs}),6300)
        self.assertTrue(all(t['series']=='full' for t in jobs))
        self.assertTrue(all(t['kind']=='mean' for t in jobs[:4500]))
        self.assertTrue(all(t['kind']=='uniform' for t in jobs[4500:6000]))
        self.assertTrue(all(t['kind']=='baseline' for t in jobs[6000:]))
        self.assertEqual(len({t['cell'] for t in jobs[:4500]}),15)
        self.assertEqual(len(c.tasks('/output',c.cohort()['tickers'])),11118)
        out=io.StringIO()
        with contextlib.redirect_stdout(out): pipeline.cli(['plan','--scope','full'])
        plan=json.loads(out.getvalue()); self.assertEqual(plan['kinds'],dict(mean=4500,uniform=1500,baseline=300))
        with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            pipeline.cli(['cache','--scope','full'])

    def test_full_audit_dispatches_no_q1_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            a=args(Path(directory)); calls=[]
            def worker(module,request,**kwargs):
                calls.append((module,request['tasks']))
                self.assertTrue(all(t['series']=='full' for t in request['tasks']))
                return [dict(t,state='needs_fit') for t in request['tasks']]
            with patch.object(pipeline,'ensure_inventory'),patch.object(c,'worker',side_effect=worker),contextlib.redirect_stdout(io.StringIO()):
                value=pipeline.audit(a)
            self.assertEqual(len(value['tasks']),6300)
            self.assertEqual([len(jobs) for _,jobs in calls],[6000,300])
            self.assertTrue(all(t['kind']=='baseline' for t in calls[1][1]))

    def test_full_smoke_only_three_full_fits_and_repeat_verification(self):
        with tempfile.TemporaryDirectory() as directory:
            a=args(Path(directory)); c.atomic(a.output/'inventory.json',dict(records=[dict(ticker='NVDA')]))
            calls=[]
            def worker(module,request,**kwargs):
                calls.append(request)
                self.assertEqual(request['action'],'train'); self.assertEqual(request['task']['series'],'full')
                return dict(request['task'],state='reusable')
            with (patch.object(pipeline,'ensure_inventory',return_value=dict(records=[dict(ticker='NVDA')])),
                  patch.object(pipeline,'rows',return_value={}),patch.object(c,'worker',side_effect=worker),
                  contextlib.redirect_stdout(io.StringIO())):
                pipeline.smoke(a); pipeline.smoke(a)
            self.assertEqual(len(calls),3)
            self.assertEqual({r['task']['cell'] for r in calls},{'mean80_l1-5','mean80_uniform','original_baseline'})
            self.assertFalse((a.output/'cache').exists()); self.assertFalse((a.output/'smoke/router').exists())

    def test_queue_stub_6300_slots_milestone_before_uniform_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            a=args(Path(directory)); jobs=pipeline.planned(a)
            state={t['id']:dict(t,state='needs_fit') for t in jobs}; seen=[]; milestones=[]
            c.atomic(a.output/'inventory.json',{})
            c.atomic(a.output/'smoke/completed.json',dict(implementation_sha=a.sha,inventory_sha256=c.sha256(a.output/'inventory.json')))
            def worker(module,request,**kwargs):
                task=request['task']; seen.append(task['id'])
                if task['kind']!='mean': self.assertEqual(len(milestones),1)
                self.assertEqual(task['series'],'full')
                return dict(task,state='reusable')
            def milestone(*positional,**kwargs):
                self.assertTrue(kwargs['price_only']); self.assertEqual(sum(r['state']=='reusable' for r in state.values()),4500)
                milestones.append(True)
            # State updates mutate the supplied ledger, while synthetic completion avoids disk IO.
            with (patch.object(pipeline,'ensure_inventory'),patch.object(pipeline,'rows',return_value=state),
                  patch.object(c,'worker',side_effect=worker),patch.object(full_reports,'complete',side_effect=milestone),
                  patch.object(c,'atomic'),patch.object(pipeline,'counts',return_value={}),
                  contextlib.redirect_stdout(io.StringIO())):
                pipeline.train(a,'full')
                self.assertEqual(len(seen),6300); self.assertEqual(len(milestones),1)
                pipeline.train(a,'full')
            self.assertEqual(len(seen),6300)

    def test_paired_report_uses_common_pairs_and_complete_seed_wins(self):
        rows=[]
        for method,seeds,error in (('mean10_l1-5',(7,17,27),1.),('mean10_uniform',(7,17),2.)):
            for seed in seeds:
                for split in ('val','test'):
                    rows.append(dict(method=method,ticker='AAPL',seed=seed,split=split,mse=error,mae=error,window_sha256='same'))
        detailed,summary=full_reports.paired_metrics(rows)
        row=next(r for r in summary if r['seed']=='all' and r['split']=='val')
        self.assertEqual(row['common_pairs'],2); self.assertEqual(row['improvement_pct'],50.)
        self.assertEqual(row['stocks_with_all_seeds'],0)
        self.assertEqual(len(detailed),4)
        rows[-1]['window_sha256']='changed'
        with self.assertRaisesRegex(ValueError,'windows differ'): full_reports.paired_metrics(rows)

    def test_interim_cli_works_while_training_lock_held_excludes_pending(self):
        with tempfile.TemporaryDirectory() as directory:
            a=args(Path(directory)); jobs=pipeline.planned(a)
            c.atomic(a.output/'manifest.json',dict(implementation_sha=a.sha,cohort_sha256=c.sha256(a.cohort),tasks=jobs))
            state={t['id']:dict(t,state='failed') for t in jobs[:3]}
            for task in jobs[:2]: state[task['id']]=dict(task,state='reusable',checkpoint_sha256='ckpt',predictions_sha256='pred')
            def fake_payload(row):
                self.assertEqual(row['state'],'reusable')
                x=torch.ones(2,64,4); y=torch.ones(2,3,4)
                value=dict(inputs=x,targets=y,predictions=y+.1,input_end_dates=['2022-01-03']*2,target_dates=[['2022-01-04']*3]*2)
                return dict(val=value,test=value)
            before=c.sha256(a.output/'manifest.json')
            with (pipeline.lock(a.output/'.scale100.lock'),patch.object(c,'implementation',return_value=a.sha),
                  patch.object(pipeline,'rows',return_value=state),patch.object(full_reports,'payload',side_effect=fake_payload),
                  contextlib.redirect_stdout(io.StringIO())):
                pipeline.cli(['interim','--scope','full','--output',str(a.output)])
                pipeline.cli(['interim','--scope','full','--output',str(a.output)])
            reports=list((a.output/'reports').glob('interim_*'))
            self.assertEqual(len(reports),2)
            self.assertEqual(before,c.sha256(a.output/'manifest.json'))
            self.assertIn('2/6300',(reports[0]/'REPORT.md').read_text())
            self.assertFalse((a.output/'progress.json').exists())

    def test_price15_topk_report_without_uniform_baseline_or_router(self):
        with tempfile.TemporaryDirectory() as directory:
            a=args(Path(directory),['AAPL']); jobs=[t for t in pipeline.planned(a) if t['kind']=='mean']
            state={t['id']:dict(t,state='reusable',checkpoint_sha256='x',predictions_sha256='p',source_sha=a.sha,source_output=t['output']) for t in jobs}
            def fake_payload(row):
                k=list(c.cells()).index(row['cell']); y=torch.zeros(2,3,4); prediction=y+(k+1)/100
                components=torch.zeros(2,7,3,4); components[:,0]=prediction
                data=dict(inputs=torch.ones(2,64,4),targets=y,predictions=prediction,components=components,
                    input_end_dates=['2022-02-01']*2,target_dates=[['2022-02-02']*3]*2)
                return dict(val=data,test=data)
            with patch.object(report,'payload',side_effect=fake_payload),contextlib.redirect_stdout(io.StringIO()):
                full_reports.complete(a,state,price_only=True); full_reports.complete(a,state,price_only=True)
            root=a.output/'reports/price15_complete'
            choices=c.read(root/'full_selection.json')
            self.assertEqual(list(choices['pools']),['price15'])
            self.assertEqual(choices['choices']['price15']['global_order'][0],0)
            text=(root/'per_run.csv').read_text(encoding='utf-8-sig')
            self.assertIn('price15_ticker_top3',text); self.assertNotIn('q1',text)

    def test_full_validation_evidence_does_not_assign_quarters(self):
        from forecasting_task import mean_router_protocol as protocol
        ds=dict(train=SimpleNamespace(scaler=SimpleNamespace(mean_=torch.zeros(4),scale_=torch.ones(4),var_=torch.ones(4))),val=object(),test=object())
        with (patch.object(protocol,'assignments',side_effect=AssertionError('Q1 path forbidden')),
              patch.object(protocol,'window_evidence',return_value={}),patch.object(protocol,'source_data_evidence',return_value={})):
            result=protocol.full_evidence(ds)
        self.assertEqual(result['protocol'],'full_validation_control'); self.assertNotIn('assignments',result)

    def test_queue_cli_excludes_all_q1_cache_router_stages(self):
        with tempfile.TemporaryDirectory() as directory:
            calls=[]
            with (patch.object(c,'implementation',return_value='a'*40),
                  patch('scale100.inventory.run',side_effect=lambda a:calls.append('inventory')),
                  patch.object(pipeline,'audit',side_effect=lambda a:calls.append('audit')),
                  patch.object(pipeline,'smoke',side_effect=lambda a:calls.append('smoke')),
                  patch.object(pipeline,'train',side_effect=lambda a,s:calls.append(s)),
                  patch.object(pipeline,'ensure_inventory'),patch.object(full_reports,'complete',side_effect=lambda a,s:calls.append('report')),
                  patch.object(pipeline,'cache',side_effect=AssertionError('cache forbidden')),
                  patch.object(pipeline,'routers',side_effect=AssertionError('router forbidden')),
                  contextlib.redirect_stdout(io.StringIO())):
                pipeline.cli(['queue','--scope','full','--output',directory])
            self.assertEqual(calls,['inventory','audit','smoke','full','report'])


if __name__=='__main__': unittest.main()
