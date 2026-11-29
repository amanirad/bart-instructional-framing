"""No-learning M4 conditional-choice scoring and model-comparison summaries.

The reference M3 implementation is copied byte-for-byte from the executed,
SHA-verified 10 November B-v2 scorer. M4 uses the same observed voluntary
pump and cash-out decisions and the same burst censoring rule, with no feedback
updates. The probability of a whole ten-balloon path is integrated over aligned
*joint* person-level posterior draws before taking the log.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.special import log_expit, logsumexp


def m4_block_loglik(pumps, explosions, omega, tau):
    """Conditional last10 log likelihood for an M4 posterior draw vector.

    `pumps`, `explosions` are ten chronological observed balloons; explosion=1
    represents an external burst (no observed voluntary stop). `omega` and
    `tau` are aligned (S,) draws from ONE person's hierarchical posterior.
    """
    p = np.asarray(pumps)
    e = np.asarray(explosions)
    omega = np.asarray(omega, dtype=np.float64)
    tau = np.asarray(tau, dtype=np.float64)
    if p.shape != (10,) or e.shape != (10,) or omega.ndim != 1 or tau.shape != omega.shape:
        raise ValueError('M4 requires ten balloons and matched 1D omega/tau draws')
    if not (np.isfinite(p).all() and np.isfinite(e).all()
            and np.isfinite(omega).all() and np.isfinite(tau).all()):
        raise ValueError('Nonfinite M4 inputs')
    if (np.any(p < 0) or np.any(p > 128) or np.any(p != np.floor(p))
            or np.any((e != 0) & (e != 1))
            or np.any((e == 1) & (p == 0))
            or np.any(omega <= 0) or np.any(tau <= 0)):
        raise ValueError('Invalid pump/burst code or M4 parameter support')
    output = np.zeros(omega.size, dtype=np.float64)
    for n, exploded in zip(p.astype(int), e.astype(int)):
        if n:
            levels = np.arange(1, n+1, dtype=np.float64)
            output += np.sum(log_expit(tau[:,None] * (omega[:,None] - levels[None,:])), axis=1)
        if not exploded:
            output += log_expit(-tau * (omega - (n + 1)))
    if not np.isfinite(output).all() or np.any(output > 1e-8):
        raise ArithmeticError('M4 invalid log probabilities')
    return output


def summarize_chains(loglik_by_chain):
    """Summaries for four equally long chains, not an MCMC convergence test.

    The likelihood weight ESS is NOT bulk/tail ESS or a rigorous MCSE. The
    chain/half-chain spread describes sensitivity of posterior integration.
    """
    x = np.asarray(loglik_by_chain, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != 4 or x.shape[1] < 2 or x.shape[1] % 2:
        raise ValueError('Expected four chains, even positive draw count')
    if not np.isfinite(x).all() or np.any(x > 1e-8):
        raise ValueError('Invalid chain log-likelihoods')
    def lme(a):
        return float(logsumexp(a) - math.log(a.size))
    pooled = lme(x.ravel())
    chains = [lme(a) for a in x]
    halves = [[lme(a[:len(a)//2]), lme(a[len(a)//2:])] for a in x]
    normalized = np.exp(x - logsumexp(x))
    weight_ess = float(1.0 / np.sum(normalized**2))
    chain_weights = np.exp(np.array(chains) - pooled) / 4
    if not math.isclose(float(np.sum(chain_weights)),1.0,rel_tol=0,abs_tol=1e-9):
        raise ArithmeticError('Chain score decomposition invalid')
    return {
        'pooled_lpd': pooled,
        'chain_lpd': chains,
        'half_chain_lpd': halves,
        'likelihood_weight_ess': weight_ess,
        'max_chain_weight': float(np.max(chain_weights)),
        'max_draw_weight': float(np.max(normalized)),
        'half_chain_spread': float(np.max(halves)-np.min(halves)),
    }


def paired_bootstrap(delta, n_replicates=10000, seed=20261115):
    """Percentile CI for mean within-condition person-block difference, participant resampling.

    This measures variability across the 60 condition-specific participants conditional on the
    fitted models; it is not integration MCSE or posterior predictive coverage.
    """
    d = np.asarray(delta, dtype=np.float64)
    if d.shape != (60,) or not np.isfinite(d).all():
        raise ValueError('Expected 60 paired person-block differences')
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, 60, size=(n_replicates, 60))
    means = np.mean(d[ids], axis=1)
    q = np.quantile(means, [.025, .975])
    return {'method':'paired-person nonparametric percentile bootstrap',
            'n_persons':60,'n_resamples':n_replicates,'seed':seed,
            'mean_delta_95pct': [float(x) for x in q],
            'sum_delta_60_person_95pct': [float(x*60) for x in q],
            'interpretation':'between-person bootstrap conditional on two already fitted models; not predictive MCSE'}
