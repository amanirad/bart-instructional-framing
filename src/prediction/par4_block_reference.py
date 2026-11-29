"""Pure reference implementation of first-20 Par4 posterior predictive scoring.

This module exists to freeze/test the later 20/10 scorer; it does not read
participant records or perform a new inference job. The main heldout estimand
is the **per-participant, ten-balloon block** marginal log score integrated
once over a *shared* parameter draw across balloons 21..30. Test histories are
updated with observed outcomes between balloons, without refitting the model.
"""
from __future__ import annotations
import math
import numpy as np
from scipy.special import betaln, logsumexp


def policy_loglik_draws(pumps, explosion, posterior_draws, train_count=20):
    """Return one 10-balloon conditional action log-likelihood per posterior draw.

    pumps, explosion: one individual's 30 sequential balloon records (burst=1).
    posterior_draws: array [S,4] containing phi, eta, gam, tau in this order;
    rows must stay paired. There is no stochastic state reset at the holdout.
    """
    pumps=np.asarray(pumps,dtype=int)
    explosion=np.asarray(explosion,dtype=int)
    draws=np.asarray(posterior_draws,dtype=float)
    if (pumps.shape!=(30,) or explosion.shape!=(30,) or draws.ndim!=2
            or draws.shape[1]!=4 or draws.shape[0]<1 or not 1<=train_count<30):
        raise ValueError('Expected one participant, 30 balloons, S x 4 draws')
    if np.any(pumps<0) or np.any(pumps>128) or np.any((explosion!=0)&(explosion!=1)):
        raise ValueError('Invalid balloon records')
    if np.any((explosion==1)&(pumps==0)) or np.any((explosion==0)&(pumps>=128)):
        raise ValueError('Impossible balloon choice/censoring')
    phi,eta,gam,tau=draws.T
    if (np.any(~np.isfinite(draws)) or np.any(phi<=0) or np.any(phi>=1)
            or np.any(eta<=0) or np.any(gam<=0) or np.any(tau<=0)):
        raise ValueError('Invalid Par4 draw support')
    nsucc=int(np.sum(pumps[:train_count]-explosion[:train_count]))
    npump=int(np.sum(pumps[:train_count]))
    score=np.zeros(draws.shape[0])
    for k in range(train_count,30):
        p=int(pumps[k]); burst=int(explosion[k])
        pb=1.-(phi+eta*nsucc)/(1.+eta*npump)
        if np.any(pb<=0) or np.any(pb>=1) or np.any(~np.isfinite(pb)):
            raise ValueError('History-dependent burst belief outside domain')
        omega=-gam/np.log1p(-pb)
        if p:
            pump_indices=np.arange(1,p+1,dtype=float)
            logits=tau[:,None]*(omega[:,None]-pump_indices[None,:])
            score+=np.sum(-np.logaddexp(0,-logits),axis=1)
        if burst==0:
            stop_logits=tau*(omega-(p+1))
            score+=-np.logaddexp(0,stop_logits)
        nsucc+=p-burst
        npump+=p
    return score


def block_marginal_log_score(pumps, explosion, posterior_draws):
    per_draw=policy_loglik_draws(pumps, explosion, posterior_draws)
    return float(logsumexp(per_draw)-math.log(per_draw.size))


def beta_bernoulli_block_log_score(train_continue, train_stop,
                                   heldout_continue, heldout_stop,
                                   alpha0=0.5,beta0=0.5):
    """Exact integrated M1 choice-path log score, NO binomial coefficient.

    This is a prior-defined sensitivity to the previously reported plug-in
    Jeffreys-smoothed M1 policy, not a silent replacement of archived scores.
    """
    counts=(train_continue,train_stop,heldout_continue,heldout_stop)
    if any(int(x)!=x or x<0 for x in counts) or alpha0<=0 or beta0<=0:
        raise ValueError('Invalid Beta-Bernoulli counts/prior')
    a=alpha0+train_continue; b=beta0+train_stop
    return float(betaln(a+heldout_continue,b+heldout_stop)-betaln(a,b))
