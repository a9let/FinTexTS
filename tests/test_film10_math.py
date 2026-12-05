import ast
import contextlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from film10 import common as c
from film10.selection import select,candidates,key
from forecasting_task.models.NewsPriceAttention import NewsPriceCrossAttention,NewsPriceTextModel,OriginalBaseline


def metrics(tickers=c.TICKERS,pool=None):
    pool=pool or candidates()
    return [dict(ticker=t,seed=s,mode=p[0],W=p[1],d_qk=p[2],val_mse=1.,test_mse=2.,test_mae=1.,
        checkpoint=f'{t}/{s}/{p}',best_epoch=3) for t,s,p in itertools.product(tickers,c.SEEDS,pool)]


class Film10MathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_all_nine_manual_attention_causality_and_parameter_counts(self):
        torch.manual_seed(7); e=torch.randn(2,5,384); x=torch.randn(2,64,4)
        for w,d in itertools.product(c.WINDOWS,c.DIMS):
            attention=NewsPriceCrossAttention(w,d); z,a,ages=attention(e,x)
            p=x[:,-w:]; age=torch.arange(w-1,-1,-1,dtype=x.dtype)/(w-1)
            k=attention.key(torch.cat((p,age[None,:,None].expand(2,-1,-1)),dim=-1))
            q=attention.query(e); v=attention.value(p)
            expected=torch.softmax(q@k.transpose(-1,-2)/math.sqrt(d),-1)
            torch.testing.assert_close(a,expected); torch.testing.assert_close(z,expected@v)
            self.assertEqual(z.shape,(2,5,384)); self.assertEqual(a.shape,(2,5,w))
            torch.testing.assert_close(a.sum(-1),torch.ones(2,5)); self.assertTrue(torch.isfinite(a).all())
            changed=x.clone(); changed[:,:-w]+=100
            torch.testing.assert_close(attention(e,changed)[0],z,rtol=0,atol=0)
            qchanged=e.flip(0)
            self.assertGreater(float((attention(qchanged,x)[1]-a).abs().sum()),0)
            for mode,total in (('head',7311+389*d),('gate',7695+389*d)):
                model=NewsPriceTextModel(mode,w,d)
                self.assertEqual(sum(p.numel() for p in model.parameters()),total)
                self.assertEqual(len(model.group_mlps),5)
                self.assertTrue(all(isinstance(m[0],nn.Linear) and m[0].weight.shape==(3,384) and m[0].bias is not None for m in model.group_mlps.values()))
                self.assertEqual(len({id(m[0].weight) for m in model.group_mlps.values()}),5)
                self.assertFalse(any(name=='G' or 'alpha_logit' in name for name,_ in model.named_parameters()))

    def test_gate_bias_head_route_masks_and_signed_decomposition(self):
        torch.manual_seed(17); x=torch.randn(3,64,4); e=torch.randn(3,5,384); price=torch.randn(3,3,4)
        e[0,2]=0; e[1]=0
        for mode in ('gate','head'):
            model=NewsPriceTextModel(mode)
            with torch.no_grad():
                for i,head in enumerate(model.group_mlps.values()): head[0].bias.fill_(i+1)
                if mode=='gate': model.readout.weight.normal_()
            out,detail=model(price,x[:,-1],e,price_window=x,return_details=True)
            source=e if mode=='gate' else detail['Z']
            expected=torch.stack([head(source[:,g]) for g,head in enumerate(model.group_mlps.values())],1)
            contribution=.1*detail['weights'][...,None]*detail['present'][...,None]*expected
            torch.testing.assert_close(out,.9*price+.1*x[:,-1:]+contribution.sum(1)[...,None])
            torch.testing.assert_close(detail['components'].sum(1),out)
            self.assertEqual(float(detail['group_contributions'][0,2].abs().sum()),0)
            torch.testing.assert_close(out[1],.9*price[1]+.1*x[1,-1][None])
            torch.testing.assert_close(detail['weights'].sum(1),torch.ones(3))
            if mode=='head': torch.testing.assert_close(detail['weights'],torch.full((3,5),.2))
            else:
                weighted_input=model.group_mlps[c.GROUPS[0]](e[:,0]*detail['weights'][:,0,None])
                weighted_output=model.group_mlps[c.GROUPS[0]](e[:,0])*detail['weights'][:,0,None]
                self.assertGreater(float((weighted_input-weighted_output).abs().sum()),.1)
        baseline=OriginalBaseline(3)
        masked=baseline(price,x[:,-1],torch.zeros_like(e),baseline_embedding=torch.zeros(3,384))
        torch.testing.assert_close(masked,.9*price)

    def test_gradients_readout_unlocks_qkv_and_head_query_sensitivity(self):
        torch.manual_seed(27); x=torch.randn(4,64,4); e=torch.randn(4,5,384); price=torch.randn(4,3,4); y=torch.randn_like(price)
        for mode in ('gate','head'):
            model=NewsPriceTextModel(mode); optimizer=torch.optim.Adam(model.parameters(),lr=.01)
            self.assertEqual({id(p) for g in optimizer.param_groups for p in g['params']},{id(p) for p in model.parameters()})
            before=model(price,x[:,-1],e,price_window=x); ((before-y)**2).mean().backward()
            if mode=='gate':
                self.assertGreater(float(model.readout.weight.grad.abs().sum()),0)
                self.assertEqual(float(model.cross_attention.query.weight.grad.abs().sum()),0)
                optimizer.step(); optimizer.zero_grad()
                ((model(price,x[:,-1],e,price_window=x)-y)**2).mean().backward()
            for projection in (model.cross_attention.query,model.cross_attention.key,model.cross_attention.value):
                self.assertGreater(float(projection.weight.grad.abs().sum()),0)
            original=model(price,x[:,-1],e,price_window=x)
            permuted=model(price,x[:,-1],e,price_window=x,query_embeddings=e.roll(1,0))
            self.assertGreater(float((original-permuted).abs().sum()),0)

    def test_identical_heads_value_qkv_initialization_and_rng_order(self):
        values={}; heads={}; qkv={}
        from forecasting_task.experiment_evidence import state_fingerprint
        for mode,w,d in itertools.product(('gate','head'),c.WINDOWS,c.DIMS):
            torch.manual_seed(7); model=NewsPriceTextModel(mode,w,d)
            head=state_fingerprint(model.group_mlps); value=state_fingerprint(model.cross_attention.value)
            self.assertEqual(heads.setdefault('heads',head),head); self.assertEqual(values.setdefault('V',value),value)
            fingerprint=state_fingerprint(model.cross_attention)
            self.assertEqual(qkv.setdefault(d,fingerprint),fingerprint)

    def test_existing_original_baseline_forward_exact(self):
        source=subprocess.check_output(['git','-C',str(c.ROOT),'show',c.HISTORICAL_SHA+':forecasting_task/run.py'],text=True)
        node=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='TextModel')
        namespace=dict(torch=torch,nn=nn)
        exec(compile(ast.Module(body=[node],type_ignores=[]),'historical_TextModel','exec'),namespace)
        torch.manual_seed(7); old=namespace['TextModel'](64,3,1)
        new=OriginalBaseline(3); new.load_state_dict(old.state_dict())
        torch.manual_seed(17); price=torch.randn(5,3,4); last=torch.randn(5,4); pooled=torch.randn(5,384); pooled[2]=0
        expected=.9*price+.1*old(last,pooled)
        actual=new(price,last,torch.randn(5,5,384),baseline_embedding=pooled)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)

    def test_manifest_exact570_and_external_cohort_cannot_override(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); override=root/'wrong.json'; override.write_text('{"tickers":["BAD"]}')
            with patch.dict(os.environ,FINTEXTS_COHORT_FILE=str(override)):
                from film10.cli import main
                out=io.StringIO()
                with contextlib.redirect_stdout(out): main(['plan','--all'])
                value=json.loads(out.getvalue())
                self.assertEqual(value['main_fits'],570); self.assertEqual(value['smoke_fits'],3)
                self.assertEqual(value['tickers'],list(c.TICKERS)); self.assertEqual(value['model_type'],'FiLM')
                self.assertEqual(value['by_series'],dict(baseline=30,gate=270,head=270))
                self.assertEqual(os.environ['FINTEXTS_COHORT_FILE'],str(override))
            jobs=c.tasks(root,'all'); self.assertEqual(len({t['id'] for t in jobs}),570)
            self.assertEqual(sum(t['config']['mode']=='original_baseline' for t in jobs),30)
            self.assertEqual(len(c.tasks(root,'all',True)),630)
            for p in ((0,16),(20,2),(80,16)):
                with self.assertRaises(ValueError): c.config('head',*p)
            with self.assertRaises(ValueError): c.config('gate',run_type='full',epochs=1)

    def test_selection_mean_not_vote_zero_consensus_test_ignored_missing_and_ties(self):
        pool=candidates(('gate',))[:4]; rows=metrics(('AAPL',),pool)
        for row in rows:
            k=pool.index(key(row))
            row['val_mse']=2. if k==0 else (1. if row['seed']==c.SEEDS[k-1] else 5.)
            row['test_mse']=999. if k==0 else 0.
        choice=select(rows,['AAPL'],pool)
        self.assertEqual(choice['winner'],list(pool[0])); self.assertEqual(choice['matching_seed_winners'],0)
        self.assertEqual(choice['val_mse'],2.)
        self.assertEqual(len(choice['checkpoints']),3)
        self.assertTrue(all(r['best_epoch']==3 for r in choice['checkpoints']))
        self.assertEqual(select(rows[:-1],['AAPL'],pool)['status'],'incomplete')
        tied=metrics(('AAPL',),pool)
        self.assertEqual(select(tied,['AAPL'],pool)['winner'],list(sorted(pool,key=lambda p:(p[2],p[1],p[0]))[0]))
        diverse=metrics(('AAPL','ABBV'),pool[:2])
        for row in diverse: row['val_mse']=(1 if row['ticker']=='AAPL' else 20) if key(row)==pool[0] else 2
        self.assertEqual(select(diverse,['AAPL'],pool[:2])['winner'],list(pool[0]))
        self.assertEqual(select(diverse,['AAPL','ABBV'],pool[:2])['winner'],list(pool[1]))


if __name__=='__main__': unittest.main()
