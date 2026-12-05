import contextlib
import io
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from film10 import common as c,analysis
from film10.selection import candidates,key


def fixture(results):
    rows=[]; coverage=[]; histories=[]
    for task in c.tasks(results,'all'):
        cfg=task['config']; w=cfg['price_attention_window']; d=cfg['d_qk']; mode=cfg['mode']
        value=.5 if mode=='original_baseline' else .2+(w/1000)+(d/10000)+(0 if mode=='head' else .1)
        row=dict(ticker=task['ticker'],seed=task['seed'],mode=mode,W=w,d_qk=d,
            val_mse=value,val_mae=value+.1,test_mse=1-value,test_mae=.9-value/2,best_epoch=4,
            checkpoint=str(Path(task['output'])/'best_checkpoint.pt'),text_parameters=1155,film_parameters=100,
            sampling_policy='independent_train_generator')
        rows.append(row)
        coverage.append(dict(id=task['id'],ticker=task['ticker'],seed=task['seed'],mode=mode,W=w,d_qk=d,run_type='full',state='completed'))
        histories.append(dict(ticker=task['ticker'],seed=task['seed'],mode=mode,W=w,d_qk=d,epoch=1,
            train_mse=value-.01,val_mse=value,test_mse=row['test_mse']))
    return rows,coverage,histories,{}


class Film10AnalysisTests(unittest.TestCase):
    def test_complete_and_partial_analysis_selection_paths_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory,contextlib.redirect_stdout(io.StringIO()):
            root=Path(directory); full=fixture(root)
            with (patch.object(analysis,'collect',return_value=full),patch.object(analysis,'historical_controls',return_value=[]),
                  patch.object(c,'implementation',return_value='a'*40)):
                path=analysis.analyze(root,root,'full')
                self.assertIn('570/570',(path/'REPORT.md').read_text(encoding='utf-8'))
                choice=c.read(path/'global_selection.json')
                self.assertTrue(all(r['status']=='full' for r in choice))
                self.assertEqual(choice[2]['winner'],['head',10,4])
                self.assertIn('best_checkpoint.pt',(path/'checkpoint_paths.csv').read_text(encoding='utf-8-sig'))
                self.assertIn('new18_per_ticker',(path/'policy_summary.csv').read_text(encoding='utf-8-sig'))
                with self.assertRaises(FileExistsError): analysis.analyze(root,root,'full')
            rows,coverage,history,_=full
            partial=(rows[:-1],[dict(r,state='incomplete') if i==569 else r for i,r in enumerate(coverage)],history,{})
            with (patch.object(analysis,'collect',return_value=partial),patch.object(analysis,'historical_controls',return_value=[]),
                  patch.object(c,'implementation',return_value='a'*40)):
                path=analysis.analyze(root,root,'partial')
                self.assertIn('569/570',(path/'REPORT.md').read_text(encoding='utf-8'))
                choice={r['policy']:r for r in c.read(path/'global_selection.json')}
                self.assertEqual(choice['head']['status'],'incomplete'); self.assertEqual(choice['new18']['status'],'incomplete')
                self.assertEqual(choice['gate']['status'],'full')

    def test_common_pair_percentages_zero_denominator_and_seed_stock_weights(self):
        rows,_,_,_=fixture(Path('/synthetic'))
        # A partial paired table must disclose its actual pair count.
        rows=[r for r in rows if r['mode']=='original_baseline' or (r['mode']=='gate' and (r['W'],r['d_qk'])==(20,16))]
        rows=[r for r in rows if not (r['mode']=='gate' and r['ticker']=='AMZN' and r['seed']==27)]
        pairs,summary=analysis.paired(rows)
        all_seeds=next(r for r in summary if r['seed']=='all')
        self.assertEqual(all_seeds['common_pairs'],29); self.assertEqual(all_seeds['status'],'incomplete')
        self.assertEqual(all_seeds['stocks_all_seeds'],9)
        self.assertAlmostEqual(all_seeds['candidate_val_mse'],.3216)
        for row in rows:
            if row['mode']=='original_baseline': row['test_mse']=0
        _,summary=analysis.paired(rows)
        self.assertIsNone(next(r for r in summary if r['seed']=='all')['test_mse_improvement_pct'])


if __name__=='__main__': unittest.main()
