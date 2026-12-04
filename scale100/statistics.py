"""Selection and reporting arithmetic, independent of any trained model."""
import math
import numpy as np
import torch


def order(scores):
    values=np.asarray(scores,dtype=np.float64)
    if not np.isfinite(values).all(): raise ValueError('Selection scores require complete finite coverage')
    return np.argsort(values,kind='stable')  # exact ties: canonical manifest expert order


def selections(scores):
    """[ticker,seed,expert]; every seed of a ticker receives one fixed selection."""
    scores=np.asarray(scores)
    if scores.ndim!=3 or scores.shape[1]!=3: raise ValueError('Selection requires all three seeds')
    return dict(global_order=order(scores.mean((0,1))).tolist(),
                per_ticker_order=[order(v).tolist() for v in scores.mean(1)])


def mixture(predictions,indices):
    if not indices or len(set(indices))!=len(indices): raise ValueError('Invalid expert subset')
    return predictions[:,indices].mean(1)  # average forecasts BEFORE computing losses


def improvement(candidate,control):
    return 100*(1-candidate/control) if control else None


def sign(candidate,control):
    return 'tie' if abs(candidate-control)<=1e-6+1e-4*abs(control) else 'win' if candidate<control else 'loss'


def quarter(date):
    return str(date)[:4]+'Q'+str((int(str(date)[5:7])-1)//3+1)


def periods(target_dates,split):
    if any(len(d)!=3 for d in target_dates): raise ValueError('All three target dates are required')
    out={split:np.ones(len(target_dates),dtype=bool)}
    labels=[[quarter(d) for d in dates] for dates in target_dates]
    for label in sorted({q for values in labels for q in values}):
        out[label]=np.asarray([all(q==label for q in values) for values in labels])
    excluded=sum(len(set(values))!=1 for values in labels)
    return out,excluded


def metrics(prediction,target):
    error=(prediction-target).double()
    return error.square().mean((1,2)).numpy(),error.abs().mean((1,2)).numpy()


def block_interval(values,names,block,draws=2000):
    """Values are (ticker,date)->three paired seed losses. No silent intersections."""
    calendars=[sorted(d for t,d in values if t==ticker) for ticker in names]
    if not calendars or not calendars[0] or any(dates!=calendars[0] for dates in calendars[1:]):
        raise ValueError('Partial joint calendar; no silent date intersection')
    matrix=[]
    for ticker,dates in zip(names,calendars):
        if any(len(values[ticker,date])!=3 for date in dates): raise ValueError('Missing paired seed/date')
        matrix.append([np.mean(values[ticker,date]) for date in dates])
    matrix=np.asarray(matrix); n=matrix.shape[1]; length=min(block,n); rng=np.random.default_rng(7)
    estimates=[]
    for first in range(0,draws,100):
        size=min(100,draws-first)
        starts=rng.integers(n,size=(size,math.ceil(n/length)))
        indices=((starts[:,:,None]+np.arange(length))%n).reshape(size,-1)[:,:n]
        estimates.extend(matrix[:,indices].mean((0,2)).tolist())
    return dict(block=block,draws=draws,seed=7,difference=float(matrix.mean()),
                ci025=float(np.quantile(estimates,.025)),ci975=float(np.quantile(estimates,.975)))
