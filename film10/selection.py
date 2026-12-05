"""Validation-only configuration selection; complete candidate pools, deterministic ties."""
import itertools
import math

import numpy as np

from film10 import common as c


def candidates(modes=('gate','head')):
    return sorted(itertools.product(modes,c.WINDOWS,c.DIMS),key=lambda p:(p[2],p[1],p[0]))


def key(row): return (row['mode'],row['W'],row['d_qk'])


def select(rows,tickers,pool):
    """One choice for all seeds, based on the equally weighted mean validation MSE."""
    lookup={}
    for row in rows:
        identity=(row['ticker'],row['seed'],key(row))
        if identity in lookup: raise ValueError('Duplicate metric row')
        if not math.isfinite(row['val_mse']): raise ValueError('Nonfinite validation MSE')
        lookup[identity]=row
    missing=[dict(ticker=t,seed=s,mode=p[0],W=p[1],d_qk=p[2])
             for t,s,p in itertools.product(tickers,c.SEEDS,pool) if (t,s,p) not in lookup]
    if missing: return dict(status='incomplete',missing=missing,candidates=[list(p) for p in pool])
    def mean(p,seed=None):
        return float(np.mean([lookup[t,s,p]['val_mse'] for t,s in itertools.product(tickers,c.SEEDS if seed is None else (seed,))]))
    rank=sorted(pool,key=lambda p:(mean(p),p[2],p[1],p[0])); winner=rank[0]
    scores=[mean(p) for p in rank]
    seed_ranks={s:sorted(pool,key=lambda p:(mean(p,s),p[2],p[1],p[0])) for s in c.SEEDS}
    seed_regrets=[None if mean(seed_ranks[s][0],s)==0 else
                  100*(mean(winner,s)-mean(seed_ranks[s][0],s))/mean(seed_ranks[s][0],s) for s in c.SEEDS]
    return dict(status='full',winner=list(winner),val_mse=scores[0],
        candidates=[list(p) for p in pool],ranking=[dict(mode=p[0],W=p[1],d_qk=p[2],val_mse=mean(p)) for p in rank],
        matching_seed_winners=sum(seed_ranks[s][0]==winner for s in c.SEEDS),
        seed_ranks={str(s):seed_ranks[s].index(winner)+1 for s in c.SEEDS},
        individual_seed_winners={str(s):list(seed_ranks[s][0]) for s in c.SEEDS},
        margin_pct=None if len(scores)<2 or scores[1]==0 else 100*(scores[1]-scores[0])/scores[1],
        max_seed_regret_pct=None if any(v is None for v in seed_regrets) else max(seed_regrets),
        checkpoints=[dict(ticker=t,seed=s,mode=winner[0],W=winner[1],d_qk=winner[2],
            path=lookup[t,s,winner]['checkpoint'],best_epoch=lookup[t,s,winner]['best_epoch'])
            for t,s in itertools.product(tickers,c.SEEDS)])


def improvement(candidate,control): return None if control==0 else 100*(control-candidate)/control
