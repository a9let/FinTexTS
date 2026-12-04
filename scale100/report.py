"""Validation/Q4-selected reports for full and Q1 protocols; no fitting on this path."""
import collections
import csv
import itertools
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace

import numpy as np
import torch

from scale100 import common as c
from scale100.statistics import selections,order,mixture,improvement,sign,periods,metrics,block_interval


def write(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row)) or ['status','reason']
    with Path(path).open('x',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields); writer.writeheader(); writer.writerows(rows)


def payload(row):
    if c.sha256(row['predictions'])!=row['predictions_sha256']: raise ValueError('Prediction artifact changed')
    for name,digest in row.get('source_artifacts',{}).items():
        if c.sha256(Path(row['source_output'])/name)!=digest: raise ValueError('Source training artifact changed')
    return torch.load(row['predictions'],map_location='cpu',weights_only=True)


def aligned(a,b):
    for key in ('input_end_dates','target_dates'):
        if a[key]!=b[key]: raise ValueError('Paired dates differ; no intersection is permitted')
    for key in ('inputs','targets'): torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)


def add_rows(rows,protocol,method,ticker,seed,split,prediction,data):
    mse,mae=metrics(prediction,data['targets']); masks,excluded=periods(data['target_dates'],split)
    for period,mask in masks.items():
        if not mask.any(): continue
        rows.append(dict(protocol=protocol,method=method,ticker=ticker,seed=seed,split=split,period=period,
            windows=int(mask.sum()),excluded_boundary_windows=excluded,
            selection_role='descriptive_includes_router_training' if protocol=='q1' and period=='val' else
                           'router_training' if protocol=='q1' and period in ('2022Q2','2022Q3') else
                           'router_selection' if protocol=='q1' and period=='2022Q4' else 'evaluation',
            mse=float(mse[mask].mean()),mae=float(mae[mask].mean())))
    return mse,mae


def aggregate(rows,names):
    seeds,tickers,summary=[],[],[]
    cohorts=dict(original10=[n for n in names if n in c.OLD_TEN],additional90=[n for n in names if n not in c.OLD_TEN],all100=list(names))
    groups=sorted({(r['protocol'],r['method'],r['split'],r['period']) for r in rows})
    for protocol,method,split,period in groups:
        selected=[r for r in rows if (r['protocol'],r['method'],r['split'],r['period'])==(protocol,method,split,period)]
        for ticker in names:
            stock=[r for r in selected if r['ticker']==ticker]
            if len(stock)==3:
                tickers.append(dict(protocol=protocol,method=method,ticker=ticker,split=split,period=period,
                                     mse=float(np.mean([r['mse'] for r in stock])),mae=float(np.mean([r['mae'] for r in stock]))))
        for cohort,stocks in cohorts.items():
            if not stocks: continue
            sample=[]
            for seed in c.SEEDS:
                cohort_rows=[r for r in selected if r['ticker'] in stocks and r['seed']==seed]
                row=dict(protocol=protocol,method=method,split=split,period=period,cohort=cohort,seed=seed,
                         coverage=len(cohort_rows),expected=len(stocks),status='full' if len(cohort_rows)==len(stocks) else 'partial')
                if row['status']=='full': row.update(mse=float(np.mean([r['mse'] for r in cohort_rows])),mae=float(np.mean([r['mae'] for r in cohort_rows])))
                seeds.append(row); sample.append(row)
            row=dict(protocol=protocol,method=method,split=split,period=period,cohort=cohort,
                     status='full' if all(r['status']=='full' for r in sample) else 'partial')
            if row['status']=='full':
                for metric in ('mse','mae'):
                    values=[r[metric] for r in sample]; row[metric]=float(np.mean(values)); row[metric+'_seed_sample_std']=float(np.std(values,ddof=1))
            summary.append(row)
    lookup={(r['protocol'],r['method'],r['cohort'],r['split'],r['period']):r for r in summary}
    for row in summary:
        baseline='original_baseline' if row['protocol']=='full' else 'q1_baseline'
        control=lookup.get((row['protocol'],baseline,row['cohort'],row['split'],row['period']))
        if control and row['status']==control['status']=='full':
            row.update(denominator=baseline,improvement_pct=improvement(row['mse'],control['mse']))
    return summary,seeds,tickers


def router_selections(args,root):
    """Persist Q4 choices before the first test-cache creation or evaluation."""
    from scale100.router_ops import check_pool,b_state
    from forecasting_task.mean_router import Router
    cache_root=args.output/'q1/FiLM'; manifest=c.read(cache_root/'expert_manifest.json')
    caches={}; states={}; fixed={}; per_seed=[]; fit_rows=[]; bproof=[]
    for seed in c.SEEDS:
        cache=check_pool(torch.load(cache_root/'cache'/f'seed{seed}_validation.pt',weights_only=True),manifest,cache_root,seed)
        caches[seed]=cache
        mask=torch.tensor([all('2022-10-01'<=d<'2023-01-01' for d in target) for target in cache['target_dates']])
        error=(cache['predictions']-cache['targets'][:,None]).square().mean((2,3))
        scores=torch.stack([error[mask&(cache['ticker']==i)].mean(0) for i in range(len(args.names))]).numpy()
        per_seed.append(scores)
        fixed[seed]=dict(global_order=order(scores.mean(0)).tolist(),per_ticker_order=[order(r).tolist() for r in scores])
        for mode in ('constant','price','price_text'):
            for budget in ('A','C'):
                directory=args.output/'router'/budget/mode/f'seed{seed}'; marker=c.read(directory/'completed.json')
                for name,digest in marker['artifacts'].items():
                    if c.sha256(directory/name)!=digest: raise ValueError('Router artifact changed')
                best=torch.load(directory/'best_checkpoint.pt',weights_only=True)
                last=torch.load(directory/'last_checkpoint.pt',weights_only=True)
                if best['signature']['cache']!=cache['hashes'] or marker['signature']!=best['signature']:
                    raise ValueError('Router selected on another cache')
                selected=min(last['history'],key=lambda r:r['router_validation_mse'])
                if selected['epoch']!=best['epoch']: raise ValueError('Router best is not earliest Q4 minimum')
                states[budget,mode,seed]=best
                timing_path=args.output/'state'/f'router__{budget}__{mode}__seed{seed}.json'
                timing=c.read(timing_path) if timing_path.exists() else {}
                fit_rows.append(dict(budget=budget,mode=mode,seed=seed,best_step=best['epoch'],
                    optimizer_steps=last['optimizer_steps'],max_updates=best['signature']['epochs'],patience=best['signature']['patience'],
                    step0_admitted=budget=='C',q4_mse=best['best'],fit_wall_seconds=timing.get('fit_wall_seconds'),
                    last_verification_or_fit_wall_seconds=timing.get('verification_or_fit_wall_seconds')))
            state,proof=b_state(args.output,mode,seed,cache); states['B',mode,seed]=state
            bproof.append(dict(mode=mode,seed=seed,**proof))
    cross=selections(np.stack(per_seed,1))
    chosen=dict(selection='Q4 only',fixed_per_seed=fixed,fixed_seed_mean=cross,routers=fit_rows,B_proofs=bproof,
                protocol_comparison='A/C changes patience, update budget and admission of step0',
                cache_sha256={str(s):c.sha256(cache_root/'cache'/f'seed{s}_validation.pt') for s in c.SEEDS})
    c.atomic(root/'router_selection.json',chosen)
    write(root/'router_budgets.csv',fit_rows); c.atomic(root/'B_trajectory_verification.json',bproof)
    return caches,states,fixed,cross,manifest


def fixed_weights(cache,selection,ticker_names,k,per_ticker=False):
    weights=torch.zeros(cache['predictions'].shape[:2])
    for ticker_id,_ in enumerate(ticker_names):
        indices=selection['per_ticker_order'][ticker_id][:k] if per_ticker else selection['global_order'][:k]
        mask=cache['ticker']==ticker_id
        for index in indices: weights[mask,index]=1/k
    return weights


def router_report(args,root,rows):
    from scale100.router_ops import check_pool
    import mean_router_experiment as m
    from forecasting_task.mean_router import Router
    val,states,fixed,cross,manifest=router_selections(args,root)
    # No test predictions are requested until all Q4 selections are persisted above.
    from forecasting_task.models import FiLM
    FiLM.device=torch.device('cpu')
    cache_args=SimpleNamespace(output=args.output/'q1/FiLM',expert_manifest=args.output/'q1/FiLM/expert_manifest.json',
                              backbone='FiLM',data=args.data,inference_batch_size=32)
    weight_stats=[]; paired={}; fit_differences=[]; examples=[]
    directory=root/'router_components'; directory.mkdir()
    for seed in c.SEEDS:
        test=m.create_cache(cache_args,seed,test=True); check_pool(test,manifest,cache_args.output,seed,True)
        for split,cache in (('val',val[seed]),('test',test)):
            weights={'equal_mixture':torch.full(cache['predictions'].shape[:2],1/15)}
            for criterion,selection in (('per_seed',fixed[seed]),('mean3seed',cross)):
                for k,per_ticker in itertools.product((1,2,3),(False,True)):
                    weights[f'fixed_{criterion}_{"ticker" if per_ticker else "global"}_top{k}']=fixed_weights(cache,selection,args.names,k,per_ticker)
            for budget,mode in itertools.product(('A','B','C'),('constant','price','price_text')):
                saved=states[budget,mode,seed]; model=Router(mode).eval().requires_grad_(False); model.load_state_dict(saved['model'])
                weights[f'{budget}_{mode}']=model.weights((cache['features']-saved['scaler_mean'])/saved['scaler_scale']).detach()
            for method,w in weights.items():
                prediction=(cache['predictions']*w[:,:,None,None]).sum(1)
                components=(cache['components']*w[:,:,None,None,None]).sum(1)
                torch.testing.assert_close(components.sum(1),prediction,rtol=1e-5,atol=1e-6)
                for ticker_id,ticker in enumerate(args.names):
                    ids=cache['ticker']==ticker_id
                    data=dict(targets=cache['targets'][ids],input_end_dates=[d for d,keep in zip(cache['dates'],ids.tolist()) if keep],
                              target_dates=[d for d,keep in zip(cache['target_dates'],ids.tolist()) if keep])
                    mse,_=add_rows(rows,'q1',method,ticker,seed,split,prediction[ids],data)
                    if method in ('C_price','C_price_text'):
                        control='fixed_mean3seed_ticker_top1'
                        fixed_prediction=(cache['predictions'][ids]*weights[control][ids,:,None,None]).sum(1)
                        difference=mse-(fixed_prediction-cache['targets'][ids]).double().square().mean((1,2)).numpy()
                        worst=list(order(difference)[:3])+list(order(-difference)[:3])
                        positions=torch.where(ids)[0].tolist()
                        for position in worst:
                            examples.append(dict(method=method,control=control,split=split,ticker=ticker,seed=seed,
                                input_end_date=data['input_end_dates'][position],target_dates=json.dumps(data['target_dates'][position]),
                                mse_difference=float(difference[position]),causal_input_features=json.dumps(cache['features'][positions[position]].tolist())))
                    for date,value in zip(data['input_end_dates'],mse): paired.setdefault((method,split,ticker,date),[]).append(float(value))
                    if method.startswith(('A_','B_','C_')):
                        entropy=-(w[ids]*w[ids].clamp_min(1e-12).log()).sum(1)
                        for k,cell in enumerate(manifest['expert_order']):
                            weight_stats.append(dict(method=method,ticker=ticker,seed=seed,split=split,expert=cell,
                                mean_weight=float(w[ids,k].mean()),date_std=float(w[ids,k].std(unbiased=False)),
                                entropy_mean=float(entropy.mean())))
                    for group_index,group in enumerate(c.GROUPS):
                        knockout=prediction[ids]-components[ids,2+group_index]
                        effect=(knockout-cache['targets'][ids]).square().mean().item()-prediction[ids].sub(cache['targets'][ids]).square().mean().item()
                        fit_differences.append(dict(protocol='q1',method=method,ticker=ticker,seed=seed,split=split,
                            group=group,intervention='remove_signed_component_at_fixed_expert_and_group_weights',mse_change=effect))
                if method.startswith(('A_','B_','C_','fixed_mean3seed')):
                    np.savez_compressed(directory/f'{method}_{split}_seed{seed}.npz',weights=w.numpy(),components=components.numpy(),
                        dates=np.asarray(cache['dates']),target_dates=np.asarray(cache['target_dates']),ticker=cache['ticker'].numpy(),
                        expert_order=np.asarray(manifest['expert_order']))
            for ticker_id,ticker in enumerate(args.names):
                ids=cache['ticker']==ticker_id
                data=dict(targets=cache['targets'][ids],target_dates=[d for d,keep in zip(cache['target_dates'],ids.tolist()) if keep])
                add_rows(rows,'q1','q1_baseline',ticker,seed,split,cache['baseline'][ids],data)
                add_rows(rows,'q1','persistence',ticker,seed,split,cache['persistence'][ids],data)
    write(root/'router_weights.csv',weight_stats); write(root/'router_group_ablation.csv',fit_differences)
    write(root/'router_mixture_examples.csv',examples)
    interval_rows=[]
    for candidate in ('A_price','A_price_text','C_price','C_price_text','C_constant'):
        for control in ('fixed_mean3seed_ticker_top1','fixed_mean3seed_ticker_top2','fixed_mean3seed_ticker_top3','fixed_mean3seed_global_top1'):
            for split,block in itertools.product(('val','test'),(10,20,40)):
                values={(ticker,date):np.asarray(value)-np.asarray(paired[control,split,ticker,date])
                        for (method,s,ticker,date),value in paired.items() if method==candidate and s==split}
                row=dict(protocol='q1',candidate=candidate,control=control,split=split,status='full')
                try: row.update(block_interval(values,args.names,block))
                except ValueError as error: row.update(status='partial',reason=str(error),block=block)
                interval_rows.append(row)
    write(root/'router_intervals.csv',interval_rows)


def full_report(args,root,state,rows,price_only=False):
    names=list(c.cells())[:15] if price_only else list(c.cells())
    widths=(('price15',15),) if price_only else (('price15',15),('mean20',20))
    score_width=15 if price_only else 20
    pool15=names[:15]; selected_rows=[]; winners=[]; metric_rows=[]; values={}; provenance=[]
    scores=np.empty((len(args.names),3,score_width))
    # Selection pass uses validation errors only.
    for i,ticker in enumerate(args.names):
        for j,seed in enumerate(c.SEEDS):
            for k,cell in enumerate(names):
                row=state[f'full/{cell}/{ticker}/seed{seed}']; data=payload(row)
                val_mse=float((data['val']['predictions']-data['val']['targets']).double().square().mean())
                if k<score_width: scores[i,j,k]=val_mse
                provenance.append(dict(cell=cell,ticker=ticker,seed=seed,source_sha=row['source_sha'],checkpoint_sha256=row['checkpoint_sha256'],
                                       source_output=row['source_output'],verification='full',baseline_kind='reproduced_historical_joint_head' if cell=='original_baseline' else 'original_mean'))
    policies={pool:selections(scores[:,:,:width]) for pool,width in widths}
    c.atomic(root/'full_selection.json',dict(selection='full validation 2022 MSE averaged across all three seeds',
        tie_rule='Exact ties choose canonical expert order; practical metric ties use atol1e-6+rtol1e-4*control',
        pools={pool:names[:width] for pool,width in widths},choices=policies))
    knockout=[]; worst=[]; diagnostics=root/'full_components'; diagnostics.mkdir()
    for i,ticker in enumerate(args.names):
        for pool,width in widths:
            mean_score=scores[i,:,:width].mean(0); ranking=order(mean_score); choice=int(ranking[0])
            individuals=[int(order(scores[i,j,:width])[0]) for j in range(3)]
            winners.append(dict(pool=pool,ticker=ticker,mean_val_winner=names[choice],
                matching_seed_winners=sum(v==choice for v in individuals),margin_to_runnerup=float(mean_score[ranking[1]]-mean_score[ranking[0]]),
                **{f'seed{s}_val_winner':names[v] for s,v in zip(c.SEEDS,individuals)}))
            for j,seed in enumerate(c.SEEDS):
                rank=order(scores[i,j,:width]); positions={int(k):position+1 for position,k in enumerate(rank)}
                for k in range(width): selected_rows.append(dict(pool=pool,ticker=ticker,seed=seed,cell=names[k],
                    validation_rank=positions[k],val_mse=float(scores[i,j,k]),val_regret=float(scores[i,j,k]-scores[i,j,rank[0]]),
                    mean_val_rank=int(np.where(ranking==k)[0][0])+1))
        for seed in c.SEEDS:
            data={cell:payload(state[f'full/{cell}/{ticker}/seed{seed}']) for cell in names}
            components_to_save={}
            for split in ('val','test'):
                reference=data['original_baseline' if 'original_baseline' in data else names[0]][split]
                for value in data.values(): aligned(reference,value[split])
                forecasts={cell:value[split]['predictions'] for cell,value in data.items()}
                comps={cell:value[split]['components'] for cell,value in data.items() if cell!='original_baseline'}
                for pool,width in widths:
                    stack=torch.stack([forecasts[n] for n in names[:width]],1)
                    cstack=torch.stack([comps[n] for n in names[:width]],1)
                    for k,per_ticker in itertools.product((1,2,3),(False,True)):
                        selected=policies[pool]['per_ticker_order'][i][:k] if per_ticker else policies[pool]['global_order'][:k]
                        label=f'{pool}_{"ticker" if per_ticker else "global"}_top{k}'
                        forecasts[label]=mixture(stack,selected); comps[label]=cstack[:,selected].mean(1)
                        torch.testing.assert_close(comps[label].sum(1),forecasts[label],rtol=1e-5,atol=1e-6)
                        components_to_save[label+'_'+split]=comps[label].numpy()
                forecasts['persistence']=reference['inputs'][:,-1:].expand(-1,3,-1)
                for method,prediction in forecasts.items():
                    mse,mae=add_rows(rows,'full',method,ticker,seed,split,prediction,reference)
                    for date,value in zip(reference['input_end_dates'],mse): values.setdefault((method,split,ticker,date),[]).append(float(value))
                    metric_row=dict(method=method,ticker=ticker,seed=seed,split=split,mse=float(mse.mean()),mae=float(mae.mean()))
                    if 'original_baseline' in forecasts:
                        baseline=(forecasts['original_baseline']-reference['targets']).double().square().mean().item()
                        metric_row.update(denominator='original_baseline',improvement_pct=improvement(float(mse.mean()),baseline))
                    metric_rows.append(metric_row)
                    for fraction in (.01,.05):
                        n=max(1,int(np.ceil(len(mse)*fraction))); ranked=np.argsort(-mse,kind='stable')[:n]
                        worst.append(dict(method=method,ticker=ticker,seed=seed,split=split,fraction=fraction,
                            error_share=float(mse[ranked].sum()/mse.sum()) if mse.sum() else None,
                            worst_input_end_dates=json.dumps([reference['input_end_dates'][z] for z in ranked])))
                    if method in comps:
                        for group_index,group in enumerate(c.GROUPS):
                            prediction_without=prediction-comps[method][:,2+group_index]
                            removed=(prediction_without-reference['targets']).double().square().mean().item()
                            knockout.append(dict(protocol='full',method=method,ticker=ticker,seed=seed,split=split,group=group,
                                intervention='remove_signed_component_at_fixed_weights',mse_change=removed-float(mse.mean())))
                components_to_save['target_dates_'+split]=np.asarray(reference['target_dates'])
                components_to_save['input_end_dates_'+split]=np.asarray(reference['input_end_dates'])
            np.savez_compressed(diagnostics/f'{ticker}_seed{seed}.npz',**components_to_save)
    intervals=[]
    main=[f'price15_{kind}_top{k}' for kind,k in itertools.product(('ticker','global'),(1,2,3))]
    main += ['mean80_l'+'-'.join(map(str,l)) for l in c.LAGS]
    for candidate in ([] if price_only else main):
        for split,block in itertools.product(('val','test'),(10,20,40)):
            paired={(ticker,date):np.asarray(v)-np.asarray(values['original_baseline',split,ticker,date])
                    for (method,s,ticker,date),v in values.items() if method==candidate and s==split}
            row=dict(candidate=candidate,control='original_baseline',split=split,status='full')
            try: row.update(block_interval(paired,args.names,block))
            except ValueError as error: row.update(status='partial',reason=str(error),block=block)
            intervals.append(row)
    test_ranking=[]
    for ticker in args.names:
        means={cell:np.mean([r['mse'] for r in metric_rows if r['ticker']==ticker and r['method']==cell and r['split']=='test']) for cell in pool15}
        observed=sorted(means,key=lambda n:(means[n],pool15.index(n)))
        individuals={s:min(pool15,key=lambda n:next(r['mse'] for r in metric_rows if r['ticker']==ticker and r['method']==n and r['split']=='test' and r['seed']==s)) for s in c.SEEDS}
        test_ranking.append(dict(ticker=ticker,observed_test_winner=observed[0],diagnostic_only=True,
            matching_seed_test_winners=sum(v==observed[0] for v in individuals.values()),
            **{f'seed{s}_test_winner':v for s,v in individuals.items()}))
    for name,table in (('full_metrics',metric_rows),('full_provenance',provenance),('full_seed_ranks',selected_rows),
        ('full_winner_stability',winners),('observed_test_ranking',test_ranking),('full_group_ablation',knockout),
        ('worst_window_error_concentration',worst),('full_intervals',intervals)):
        write(root/(name+'.csv'),table)
    write(root/'mean10_mean80_by_ticker_seed.csv',[r for r in metric_rows if r['method'].startswith(('mean10_l','mean80_l'))])
    return metric_rows


def comparisons(tickers,names):
    lookup={(r['protocol'],r['method'],r['ticker'],r['split'],r['period']):r for r in tickers}
    pairs=[]
    methods=sorted({(r['protocol'],r['method'],r['split'],r['period']) for r in tickers})
    for protocol,method,split,period in methods:
        controls=['original_baseline'] if protocol=='full' else ['q1_baseline','fixed_per_seed_ticker_top1',
            'fixed_mean3seed_ticker_top1','fixed_mean3seed_ticker_top2','fixed_mean3seed_ticker_top3']
        if protocol=='full' and method.startswith('mean') and '_l' in method:
            controls.append(method.split('_l')[0]+'_uniform')
        if protocol=='full' and method.startswith('price15_ticker_top'):
            controls.append(method.replace('ticker','global'))
        for control in controls:
            for ticker in names:
                a=lookup.get((protocol,method,ticker,split,period)); b=lookup.get((protocol,control,ticker,split,period))
                if a is None or b is None: continue
                pairs.append(dict(protocol=protocol,candidate=method,control=control,ticker=ticker,split=split,period=period,
                    candidate_mse=a['mse'],control_mse=b['mse'],difference=a['mse']-b['mse'],
                    improvement_pct=improvement(a['mse'],b['mse']),outcome=sign(a['mse'],b['mse'])))
    summary=[]
    groups=sorted({(r['protocol'],r['candidate'],r['control'],r['split'],r['period']) for r in pairs})
    for protocol,candidate,control,split,period in groups:
        for label,stocks in (('original10',set(names)&set(c.OLD_TEN)),('additional90',set(names)-set(c.OLD_TEN)),('all100',set(names))):
            selected=[r for r in pairs if (r['protocol'],r['candidate'],r['control'],r['split'],r['period'])==(protocol,candidate,control,split,period) and r['ticker'] in stocks]
            if not selected: continue
            row=dict(protocol=protocol,candidate=candidate,control=control,split=split,period=period,cohort=label,
                     coverage=len(selected),expected=len(stocks),status='full' if len(selected)==len(stocks) else 'partial')
            if row['status']=='full':
                percentages=[r['improvement_pct'] for r in selected if r['improvement_pct'] is not None]
                a,b=(float(np.mean([r[key] for r in selected])) for key in ('candidate_mse','control_mse'))
                row.update(candidate_mse=a,control_mse=b,improvement_pct=improvement(a,b),
                    median_individual_pct=float(np.median(percentages)) if percentages else None,
                    q10_individual_pct=float(np.quantile(percentages,.1)) if percentages else None,
                    q90_individual_pct=float(np.quantile(percentages,.9)) if percentages else None,
                    wins=sum(r['outcome']=='win' for r in selected),losses=sum(r['outcome']=='loss' for r in selected),
                    ties=sum(r['outcome']=='tie' for r in selected))
            summary.append(row)
    return pairs,summary


def both_period_wins(pairs,candidate,stocks):
    lookup={(r['ticker'],r['split']):r['outcome'] for r in pairs if r['protocol']=='full' and r['candidate']==candidate
            and r['control']=='original_baseline' and r['period'] in ('val','test')}
    return sum(lookup.get((ticker,'val'))==lookup.get((ticker,'test'))=='win' for ticker in stocks)


def data_characteristics(args,root):
    import pandas as pd
    rows=[]
    for ticker in args.names:
        frame=pd.read_parquet(args.data/(ticker+'.parquet'))
        frame=frame[('2019-01-01'<=frame['date'])&(frame['date']<'2023-12-19')].copy()
        dates=pd.to_datetime(frame['date']).dt.strftime('%Y-%m-%d').to_numpy()
        prices=frame[['open','high','low','close']].to_numpy(dtype=np.float64)
        train=prices[dates<'2022-01-01']; mean=train.mean(0); scale=train.std(0)
        normalized=(prices-mean)/np.where(scale>0,scale,1)
        for split,start,end in (('val','2022-01-01','2023-01-01'),('test','2023-01-01','2023-12-19')):
            indices=np.flatnonzero((dates>=start)&(dates<end)); eligible=indices[indices>0]
            changes=normalized[eligible]-normalized[eligible-1]
            for channel,name in enumerate(('open','high','low','close')):
                values=changes[:,channel]; std=values.std(); centered=values-values.mean()
                rows.append(dict(ticker=ticker,split=split,kind='normalized_OHLC_row_difference',channel=name,
                    mean=float(values.mean()),volatility_std=float(std),abs_q95=float(np.quantile(np.abs(values),.95)),
                    abs_q99=float(np.quantile(np.abs(values),.99)),excess_kurtosis=float(np.mean(centered**4)/std**4-3) if std else None))
            for group in c.GROUPS:
                text=np.nan_to_num(frame[[f'{group}_emb{i}' for i in range(384)]].to_numpy(dtype=np.float32),nan=0)
                present=np.abs(text).sum(-1)>=1e-6
                pair=eligible[present[eligible]&present[eligible-1]]
                cosine=np.sum(text[pair]*text[pair-1],axis=1)/(np.linalg.norm(text[pair],axis=1)*np.linalg.norm(text[pair-1],axis=1)).clip(1e-12)
                rows.append(dict(ticker=ticker,split=split,kind='embedding_similarity_proxy',group=group,
                    presence_fraction=float(present[indices].mean()),pairs=len(pair),
                    cosine_median=float(np.median(cosine)) if len(pair) else None,
                    cosine_q95=float(np.quantile(cosine,.95)) if len(pair) else None,
                    exact_vector_repeat_fraction=float(np.all(text[pair]==text[pair-1],axis=1).mean()) if len(pair) else None))
    write(root/'data_characteristics.csv',rows)


def analyze(args,state):
    root=args.output/'reports'/args.report_name
    signature=dict(implementation_sha=args.sha,cohort_sha256=c.sha256(args.cohort),
        sources={key:row.get('checkpoint_sha256',row.get('artifacts')) for key,row in sorted(state.items())})
    if root.exists():
        if not (root/'completed.json').exists(): raise ValueError('Incomplete report preserved; choose another --report-name')
        saved=c.read(root/'completed.json')
        if saved['signature']!=signature: raise ValueError('Report sources changed; choose another --report-name')
        for name,digest in saved['files'].items():
            if c.sha256(root/name)!=digest: raise ValueError('Report artifact changed')
        print('SKIP verified completed report',flush=True); return
    root.mkdir(parents=True)
    required=c.tasks(args.output,args.names)
    coverage=[dict(id=t['id'],series=t['series'],ticker=t['ticker'],state=state.get(t['id'],{}).get('state','missing'),
                   reason=state.get(t['id'],{}).get('reason','')) for t in required]
    write(root/'coverage.csv',coverage)
    if any(r['state']!='reusable' for r in coverage):
        (root/'REPORT.md').write_text('# Scale100: partial\n\nПолное покрытие ещё не подтверждено. См. coverage.csv; выводы и выборы не рассчитаны.\n',encoding='utf-8')
        return
    rows=[]
    full_report(args,root,state,rows)
    router_report(args,root,rows)
    summary,seeds,tickers=aggregate(rows,args.names)
    pairs,relative=comparisons(tickers,args.names)
    for name,table in (('per_run',rows),('per_ticker',tickers),('per_seed',seeds),('summary',summary),
                       ('per_quarter',[r for r in rows if 'Q' in r['period']]),('paired_tickers',pairs),('comparisons',relative)):
        write(root/(name+'.csv'),table)
    data_characteristics(args,root)
    lines=['# FinTexTS: scale100','',
        'Полная серия выбирает checkpoint и модели по всему validation 2022. Q1-серия выбирает экспертов по Q1, '
        'обучает router и scaler его признаков по Q2–Q3, выбирает router и fixed по Q4. '
        'Полный validation router включает обучающие данные; абсолютные Test-ошибки двух протоколов показаны с этой оговоркой.',
        'Положительный процент означает снижение MSE относительно указанного control: 100×(1−candidate/control). '
        'В общих строках используется отношение средних. Акции и seeds имеют равный вес.',
        'Test уже просматривался. Дополнительные 90 акций относятся к тем же временным периодам; '
        'это исследовательская проверка устойчивости, не новый временной holdout.',
        'Mean-политики price15 выбираются среди 15 ценовых mean; mean20 дополнительно включает пять uniform. '
        'Состав top-k по акции фиксирован между seeds. Прогнозы усредняются до вычисления ошибки. '
        'Точные ничьи разрешаются порядком manifest; практические ничьи в сравнениях: atol1e-6+rtol1e-4×control.',
        'A: 200/20 без шага0; C: 1000/100 со шагом0. B воспроизводится из траектории A с симуляцией собственного '
        'early stopping и проверкой общего A/C префикса по параметрам, AdamW и RNG генератора. '
        'A/C различаются не только бюджетом, но также patience и правилом выбора шага0.',
        'Вклады ансамбля — смесь самих подписанных компонент экспертов. Отключение группы выполнено при фиксированных '
        'весах router и gate; полный пересчёт изменённого текстового входа не выполнялся. '
        'Веса описывают выбор модели, не причинное влияние новостей. Разности нормализованных OHLC не являются процентными доходностями.',
        '## Mean80 против исходного baseline: победы после усреднения seeds',
        '| Модель | Когорта | Val wins | Test wins | В обоих | Всего |','| --- | --- | ---: | ---: | ---: | ---: |']
    for model in [f'mean80_l'+ '-'.join(map(str,l)) for l in c.LAGS]:
        for cohort in ('original10','additional90','all100'):
            selected={r['split']:r for r in relative if r['protocol']=='full' and r['candidate']==model and r['control']=='original_baseline'
                      and r['cohort']==cohort and r['period'] in ('val','test')}
            if set(selected)=={'val','test'}:
                stocks=[n for n in args.names if cohort=='all100' or (n in c.OLD_TEN)==(cohort=='original10')]
                both=both_period_wins(pairs,model,stocks)
                lines.append(f'| {model} | {cohort} | {selected["val"]["wins"]} | {selected["test"]["wins"]} | {both} | {selected["val"]["expected"]} |')
    lines+=['','## Свой top-k и router сверх fixed',
        '| Протокол | Кандидат | Контроль | Когорта | Test improvement % | Wins |',
        '| --- | --- | --- | --- | ---: | ---: |']
    for row in relative:
        if row.get('status')=='full' and row['period']=='test' and ((row['protocol']=='full' and row['candidate'].startswith('price15_ticker_top')
                and 'global' in row['control']) or (row['protocol']=='q1' and row['candidate'] in ('C_price','C_price_text','C_constant')
                and row['control'].startswith('fixed_mean3seed_ticker_top'))):
            lines.append(f'| {row["protocol"]} | {row["candidate"]} | {row["control"]} | {row["cohort"]} | {row["improvement_pct"]:.3f} | {row["wins"]} |')
    lines+=['','Все акции/seed/кварталы: per_run.csv, per_ticker.csv, per_seed.csv, per_quarter.csv. '
        'Проверка 0/3 совпадений, ранги и проигрыши: full_winner_stability.csv и full_seed_ranks.csv. '
        'Mean10/80 с тремя лагами: mean10_mean80_by_ticker_seed.csv. '
        'Неопределённость: full_intervals.csv и router_intervals.csv, блоки20/10/40, 2000 resamples, seed7. '
        'Интервалы условны на обученных моделях, перекрывающиеся окна учитываются блоками. '
        'Неполные выравнивания не пересекаются молча.',
        'Данные и концентрация ошибок: data_characteristics.csv и worst_window_error_concentration.csv. '
        'Persistence вычислен непосредственно из одинаковых последних известных OHLC. '
        'Квартальные ошибки включают только окна с тремя target_dates внутри квартала; исключения указаны явно.',
        'Состав и время бюджетов: router_budgets.csv, B_trajectory_verification.json, полные history/summary в каталогах fits. '
        'Источники baseline и mean: full_provenance.csv. Частичные исторические baseline заменены явно помеченным '
        'воспроизведением общей Linear(384→3); Q1-baseline не используется как знаменатель полной серии.']
    (root/'REPORT.md').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    plot(root,summary)
    c.atomic(root/'completed.json',dict(signature=signature,files={str(p.relative_to(root)):c.sha256(p) for p in root.rglob('*') if p.is_file()}))
    print('REPORT',root/'REPORT.md',flush=True)


def plot(root,rows):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig=Figure(figsize=(15,5),tight_layout=True); FigureCanvasAgg(fig)
    axes=fig.subplots(1,2)
    for axis,split in zip(axes,('val','test')):
        selected=[r for r in rows if r['protocol']=='full' and r['cohort']=='all100' and r['period']==split and r['status']=='full']
        selected=sorted(selected,key=lambda r:r['mse'])
        axis.bar(range(len(selected)),[r['mse'] for r in selected])
        axis.set(title=split+' descriptive ranking' if split=='test' else 'validation selection',ylabel='normalized MSE',
                 xticks=range(len(selected)),xticklabels=[r['method'] for r in selected]); axis.tick_params(axis='x',rotation=90)
    fig.savefig(root/'full_rankings.png',dpi=140)


def archive(args):
    target=args.output/f'scale100_results_{args.report_name}.tar.gz'
    if target.exists(): raise FileExistsError('Archive exists; preserve it and use another report name')
    report=args.output/'reports'/args.report_name
    if not (report/'REPORT.md').exists(): raise ValueError('No requested report')
    with tarfile.open(target,'x:gz') as tar:
        for root in (report,args.output/'logs',args.output/'audits',args.output/'state'):
            for path in sorted(root.rglob('*')):
                if path.is_file(): tar.add(path,arcname=str(path.relative_to(args.output)),recursive=False)
        for name in ('manifest.json','inventory.json','audit.json','progress.json'):
            if (args.output/name).exists(): tar.add(args.output/name,arcname=name)
    (target.with_name(target.name+'.sha256')).write_text(c.sha256(target)+'  '+target.name+'\n',encoding='utf-8')
    return target
