import contextlib
import copy
import hashlib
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
from scale100 import pipeline
from scale100.statistics import selections,mixture,periods,improvement,block_interval
from forecasting_task.mean_router import Router,SCHEMA,EPS,cache_hashes,full_batch_step,fit_scaler,equal_ticker_mse,fit_router
from scale100.router_ops import check_pool,derive_b
from test_mean_lag_extension import toy_data


def stock_cache(names):
    n=len(names)*4; g=torch.Generator().manual_seed(7)
    predictions=torch.randn(n,15,3,4,generator=g)
    component=torch.zeros(n,15,7,3,4); component[:,:,0]=predictions
    inputs=torch.randn(n,64,4,generator=g)
    dates=['2022-01-03','2022-04-04','2022-07-04','2022-10-03']*len(names)
    targets=[[str(d.date()) for d in pd.bdate_range(pd.Timestamp(day)+pd.Timedelta(days=1),periods=3)] for day in dates]
    cache=dict(predictions=predictions,targets=predictions[:,0]+.1,components=component,
        features=torch.randn(n,40,generator=g),ticker=torch.arange(len(names)).repeat_interleave(4),
        baseline=predictions[:,1],group_weights=torch.full((n,15,5),.2),masks=torch.ones(n,15,5,dtype=torch.bool),
        inputs=inputs,persistence=inputs[:,-1:].expand(-1,3,-1).clone(),dates=dates,target_dates=targets,schema=SCHEMA,eps=EPS)
    return cache


class Scale100Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_exact_official_cohort_plan_and_90_additional_stocks(self):
        cohort=c.cohort(); names=cohort['tickers']; tasks=c.tasks(Path('/output'),names)
        self.assertEqual(len(names),100); self.assertEqual(len(tasks),11118)
        self.assertEqual(len({t['id'] for t in tasks}),11118)
        self.assertEqual(sum(t['series']=='full' for t in tasks),6300)
        self.assertEqual(sum(t['series']=='q1' for t in tasks),4800)
        self.assertEqual(sum(t['series']=='router' for t in tasks),18)
        self.assertEqual(sum(t['ticker']=='XOM' for t in tasks),111)
        self.assertEqual(len(set(names)-set(c.OLD_TEN)),90)
        self.assertTrue(all('constant' not in t['cell'] for t in tasks if t['series']!='router'))
        raw=c.ROOT/'scale100/cohort_source_statistics.json'
        self.assertEqual(c.sha256(raw),cohort['statistics_sha256'])

    def test_explicit_cohort_reaches_legacy_modules_without_changing_defaults(self):
        program="import json,run_han_head_ablation_queue as s,mean_lag_grid_audit as g; print(json.dumps([len(s.TICKERS),len(g.PAIRS)]))"
        for root in (c.ROOT,c.FULL_CODE):
            env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,(root,root/'forecasting_task',c.ROOT))))
            env.pop('FINTEXTS_COHORT_FILE',None)
            default=subprocess.check_output([os.sys.executable,'-c',program],cwd=root,env=env,text=True)
            self.assertEqual(json.loads(default),[10,30])
            env['FINTEXTS_COHORT_FILE']=str(c.COHORT)
            current=subprocess.check_output([os.sys.executable,'-c',program],cwd=root,env=env,text=True)
            self.assertEqual(json.loads(current),[100,300])

    def test_topk_averages_forecasts_seed_mean_selection_and_zero_of_three(self):
        scores=np.tile(np.array([[1.1,1,100,100],[1.1,100,1,100],[1.1,100,100,1]])[None],(100,1,1))
        chosen=selections(scores)
        self.assertEqual(chosen['per_ticker_order'][99][0],0)
        self.assertEqual(sum(scores[99,s].argmin()==0 for s in range(3)),0)
        forecasts=torch.stack((torch.ones(2,3,4),-torch.ones(2,3,4)),1)
        self.assertEqual(mixture(forecasts,[0,1]).square().mean().item(),0)
        self.assertGreater(improvement(.1,.2),0)
        mask,excluded=periods([['2022-03-29','2022-03-30','2022-03-31'],['2022-03-31','2022-04-01','2022-04-04']],'val')
        self.assertEqual(excluded,1); self.assertEqual(mask['2022Q1'].tolist(),[True,False])

    def test_100_stock_cache_axis_targets_dates_and_persistence(self):
        import mean_router_experiment as m
        names=c.cohort()['tickers']; cache=stock_cache(names)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); tasks=[]
            for kind,cells in (('experts',list(m.CONFIGS)),('controls',['matched_baseline'])):
                for cell in cells:
                    for i,ticker in enumerate(names):
                        ids=torch.arange(i*4,i*4+4)
                        proof=dict(windows=4,inputs_sha256=hashlib.sha256(cache['inputs'][ids].numpy().astype('<f4').tobytes()).hexdigest(),
                            targets_sha256=hashlib.sha256(cache['targets'][ids].numpy().astype('<f4').tobytes()).hexdigest(),
                            dates_sha256=hashlib.sha256(('\n'.join(cache['dates'][i*4:i*4+4])+'\n').encode()).hexdigest(),
                            target_dates_sha256=hashlib.sha256(''.join('|'.join(t)+'\n' for t in cache['target_dates'][i*4:i*4+4]).encode()).hexdigest())
                        prediction=cache['baseline'][i*4] if kind=='controls' else cache['predictions'][i*4,list(m.CONFIGS).index(cell)]
                        tasks.append(dict(kind=kind,cell=cell,ticker=ticker,seed=7,checkpoint=f'/{cell}/{ticker}.pt',checkpoint_sha256='a'*64,
                            evidence={'windows':{'val':proof}},q1_mse=float((prediction-cache['targets'][i*4]).square().mean())))
            manifest=dict(cohort=dict(tickers=names),cohort_sha256=c.sha256(c.COHORT),expert_order=list(m.CONFIGS),tasks=tasks)
            c.atomic(root/'expert_manifest.json',manifest)
            cache['source']=dict(manifest_sha256=c.sha256(root/'expert_manifest.json'),checkpoints={r['checkpoint']:r['checkpoint_sha256'] for r in tasks},
                split='val',backbone='FiLM',seed=7,cohort=dict(tickers=names,cohort_sha256=c.sha256(c.COHORT)),expert_order=list(m.CONFIGS))
            cache['hashes']=cache_hashes(cache)
            check_pool(cache,manifest,root,7)
            corrupted=copy.deepcopy(cache); corrupted['inputs'][399,-1]=100; corrupted['hashes']=cache_hashes(corrupted)
            with self.assertRaisesRegex(ValueError,'normalized inputs'): check_pool(corrupted,manifest,root,7)
            corrupted=copy.deepcopy(cache); corrupted['source']['expert_order'].reverse(); corrupted['hashes']=cache_hashes(corrupted)
            with self.assertRaisesRegex(ValueError,'order differs'): check_pool(corrupted,manifest,root,7)

    def test_gradient_full_batch_equal_100_tickers_and_l2_once(self):
        gen=torch.Generator().manual_seed(27); ids=torch.cat([torch.full((1+i%3,),i) for i in range(100)])
        n=len(ids); data=dict(predictions=torch.randn(n,15,3,4,generator=gen,dtype=torch.float64),
            targets=torch.randn(n,3,4,generator=gen,dtype=torch.float64),features=torch.randn(n,40,generator=gen,dtype=torch.float64),ticker=ids)
        mu,scale=fit_scaler(data['features']); model=Router('price_text').double(); expected=copy.deepcopy(model)
        loss=equal_ticker_mse(expected(data['predictions'],(data['features']-mu)/scale),data['targets'],ids)+.001*expected.penalty()
        loss.backward(); wanted=[p.grad.clone() for p in expected.parameters()]
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=0)
        for p in model.parameters(): p.grad=torch.ones_like(p)*1000
        captured=[]
        with patch.object(opt,'step',side_effect=lambda:captured.extend(p.grad.clone() for p in model.parameters())) as steps:
            full_batch_step(model,opt,data,mu,scale,torch.Generator().manual_seed(7),128,.001)
        self.assertEqual(steps.call_count,1)
        for a,b in zip(captured,wanted): torch.testing.assert_close(a,b,rtol=1e-11,atol=1e-12)

    def test_router_q4_fingerprints_and_resume_and_B_stopping(self):
        cache=stock_cache(c.cohort()['tickers']); cache['source']={'split':'val'}; cache['hashes']=cache_hashes(cache)
        with tempfile.TemporaryDirectory() as directory,contextlib.redirect_stdout(io.StringIO()),patch.dict(os.environ,{'FINTEXTS_COHORT_FILE':str(c.COHORT)}):
            root=Path(directory)
            fit_router(cache,root/'A','price',7,epochs=4,patience=20)
            fit_router(cache,root/'C','price',7,epochs=4,patience=100,include_initial=True)
            a=torch.load(root/'A/last_checkpoint.pt',weights_only=True); b=torch.load(root/'C/last_checkpoint.pt',weights_only=True)
            self.assertEqual([r['step_state_sha256'] for r in a['history']],[r['step_state_sha256'] for r in b['history'][1:]])
            import forecasting_task.mean_router as router
            original=router.atomic_save
            def stop(path,state):
                original(path,state)
                if Path(path).name=='last_checkpoint.pt' and state['epoch']==2: raise RuntimeError('interrupted')
            with patch.object(router,'atomic_save',side_effect=stop):
                with self.assertRaises(RuntimeError): fit_router(cache,root/'resume','price',7,epochs=4,patience=100,include_initial=True)
            fit_router(cache,root/'resume','price',7,epochs=4,patience=100,include_initial=True,resume=True)
            resumed=torch.load(root/'resume/last_checkpoint.pt',weights_only=True)
            self.assertEqual(resumed['history'],b['history']); self.assertEqual(resumed['optimizer_steps'],4)
        history=[dict(epoch=i,router_validation_mse=2 if i<=20 else .5) for i in range(1,51)]
        choice=derive_b(history,1.)
        self.assertEqual(choice['best_step'],0); self.assertEqual(choice['stop_step'],20)
        with self.assertRaisesRegex(ValueError,'unconfirmed'): derive_b(history[:3],1.)

    def test_audit_complete_manifest_resume_and_corruption(self):
        with tempfile.TemporaryDirectory() as directory,contextlib.redirect_stdout(io.StringIO()):
            root=Path(directory); args=SimpleNamespace(output=root,data=root/'data',legacy_runs=root/'old',cohort=c.COHORT,
                names=c.cohort()['tickers'],sha='a'*40,resume=False)
            def worker(module,request,**kwargs): return [dict(t,state='needs_fit',reason='absent') for t in request['tasks']]
            with patch.object(pipeline,'ensure_inventory'),patch.object(c,'worker',side_effect=worker): value=pipeline.audit(args)
            self.assertEqual(len(value['tasks']),11118); self.assertEqual(pipeline.counts(args)['pending'],11118)
            source=root/'source'; source.mkdir(); (source/'summary.json').write_text('{}')
            task=value['tasks'][0]; row=dict(task,state='reusable',source_output=str(source),source_artifacts={'summary.json':c.sha256(source/'summary.json')})
            c.atomic(pipeline.state_path(args,task),row)
            self.assertTrue(pipeline.confirmed(row)); self.assertEqual(pipeline.counts(args)['reused'],1)
            (source/'summary.json').write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError,'source changed'): pipeline.confirmed(row)

    def test_partial_block_calendars_are_not_silently_intersected(self):
        values={(t,'2023-01-03'):[1.,2.,3.] for t in c.cohort()['tickers']}
        result=block_interval(values,c.cohort()['tickers'],20,draws=20)
        self.assertEqual(result['difference'],2.)
        values['XOM','2023-01-04']=[1.,2.,3.]
        with self.assertRaisesRegex(ValueError,'Partial'): block_interval(values,c.cohort()['tickers'],20,draws=20)

    def test_router_failure_status_resume_and_observed_time(self):
        with tempfile.TemporaryDirectory() as directory,contextlib.redirect_stdout(io.StringIO()):
            root=Path(directory); args=SimpleNamespace(output=root,data=root/'data',legacy_runs=root/'old',cohort=c.COHORT,
                names=c.cohort()['tickers'],sha='a'*40,resume=True)
            task=next(t for t in c.tasks(root,args.names) if t['series']=='router')
            c.atomic(root/'audit.json',dict(tasks=[dict(task,state='needs_fit',reason='new cohort')]))
            with patch.object(pipeline,'ensure_inventory'),patch.object(c,'tasks',return_value=[task]):
                with patch.object(c,'worker',side_effect=RuntimeError('synthetic interruption')):
                    with self.assertRaises(RuntimeError): pipeline.routers(args)
                self.assertEqual(pipeline.counts(args)['failed'],1)
                with patch.object(c,'worker',return_value=dict(task,state='reusable',artifacts={})):
                    pipeline.routers(args)
                record=c.read(pipeline.state_path(args,task))
                self.assertGreaterEqual(record['fit_wall_seconds'],0)
                self.assertEqual(pipeline.counts(args)['failed'],0)
                self.assertEqual(pipeline.counts(args)['done'],1)

    def test_worker_rejects_changed_delivery_before_launch(self):
        with patch.object(c,'implementation',return_value='b'*40):
            with self.assertRaisesRegex(ValueError,'pinned delivery SHA'):
                c.worker('scale100.q1_worker',{'implementation_sha':'a'*40})

    def test_majority_in_both_periods_uses_same_stocks(self):
        from scale100.report import both_period_wins
        names=c.cohort()['tickers']; pairs=[]
        for i,ticker in enumerate(names):
            for split,win in (('val',i<60),('test',i>=40)):
                pairs.append(dict(protocol='full',candidate='mean80',control='original_baseline',ticker=ticker,
                                  split=split,period=split,outcome='win' if win else 'loss'))
        self.assertEqual(both_period_wins(pairs,'mean80',names),20)

    def test_full_report_all100_policies_quarters_and_validation_ranking(self):
        import scale100.report as report
        names=c.cohort()['tickers']; state={}
        cells=list(c.cells())
        for task in c.tasks(Path('/output'),names):
            if task['series']=='full':
                state[task['id']]=dict(task,state='reusable',source_sha='a'*40,checkpoint_sha256='b'*64,source_output='/synthetic')
        def fake_payload(row):
            k=cells.index(row['cell']); result={}
            for split,year in (('val',2022),('test',2023)):
                dates=[f'{year}-{month:02d}-03' for month in (1,4,7,10)]
                targets=[[str(d.date()) for d in pd.bdate_range(pd.Timestamp(day)+pd.Timedelta(days=1),periods=3)] for day in dates]
                value=1 if k==20 else k/100 if split=='val' else (20-k)/100
                forecast=torch.full((4,3,4),value); components=torch.zeros(4,7,3,4); components[:,0]=forecast
                result[split]=dict(inputs=torch.zeros(4,64,4),targets=torch.zeros(4,3,4),predictions=forecast,
                    components=components,input_end_dates=dates,target_dates=targets)
            return result
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); args=SimpleNamespace(names=names)
            rows=[]
            with patch.object(report,'payload',side_effect=fake_payload): report.full_report(args,root,state,rows)
            choice=c.read(root/'full_selection.json')
            self.assertEqual(choice['choices']['price15']['global_order'][0],0)
            self.assertEqual(len(choice['choices']['price15']['per_ticker_order']),100)
            summary,seeds,tickers=report.aggregate(rows,names)
            self.assertTrue(any(r['ticker']=='XOM' for r in tickers))
            self.assertEqual(next(r for r in summary if r['method']=='original_baseline' and r['cohort']=='all100' and r['period']=='test')['mse'],1.)
            pair,relative=report.comparisons(tickers,names)
            row=next(r for r in relative if r['candidate']=='price15_ticker_top1' and r['control']=='original_baseline' and r['cohort']=='all100' and r['period']=='test')
            self.assertEqual(row['coverage'],100); self.assertGreater(row['improvement_pct'],0)


if __name__=='__main__': unittest.main()
