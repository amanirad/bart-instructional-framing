"""Matched individual M0–M4 scores for the chronological 20/10 design."""
import numpy as np
import pandas as pd
from src.models import baselines
from src.prediction.par4_block import loglik_last10
from src.prediction.fixed_target_block import m4_block_loglik, summarize_chains


def score_person(pumps, explosion, par4_draws, fixed_draws):
    """Train M1/M2 on 20 balloons, score all five on the same last ten.

    M3/M4 draws must originate from a First20 fit. These are conditional
    block scores given observed histories, not simulated trajectories.
    """
    p = np.asarray(pumps); e = np.asarray(explosion)
    if p.shape != (30,) or e.shape != (30,):
        raise ValueError('Expected 30 chronological trials')
    if (par4_draws.ndim != 3 or fixed_draws.ndim != 3 or
        par4_draws.shape[0] != 4 or fixed_draws.shape[0] != 4 or
        par4_draws.shape[2] != 4 or fixed_draws.shape[2] != 2):
        raise ValueError('Expected chain × draw × parameter arrays')
    frame = pd.DataFrame({'pumps':p,'explosion':e})
    s,f = baselines.decision_counts(frame.iloc[:20])
    b = baselines.score_test(baselines.fit_logistic(s,f), baselines.constant_probability(s,f), frame.iloc[20:])
    m3 = np.stack([loglik_last10(p,e,c) for c in par4_draws])
    m4 = np.stack([m4_block_loglik(p[20:],e[20:],c[:,0],c[:,1]) for c in fixed_draws])
    a = summarize_chains(m3); d = summarize_chains(m4)
    return {'M0':b['random'],'M1':b['constant'],'M2':b['logistic'],
            'M3':a['pooled_lpd'],'M4':d['pooled_lpd'],
            'M3_minus_M4':a['pooled_lpd']-d['pooled_lpd'],
            'test_opportunities':int(np.sum(p[20:]+1-e[20:])),
            'M3_integration':a,'M4_integration':d}
