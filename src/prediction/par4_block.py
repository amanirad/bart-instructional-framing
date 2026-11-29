"""Verified conditional voluntary-choice scoring for hBayesDM bart_par4.

For each balloon k and subject j, the official Stan source computes
    s = (phi + eta*n_succ) / (1 + eta*n_pump)
    omega = -gamma/log(s)
    Pr(continue at l) = logistic(tau*(omega-l))
for l=1,...,pumps+1-explosion. Observed bursts censor stopping.

Training observations affect the sufficient-statistic history but not the
held-out log score. The entire 10-balloon sequence receives ONE conditional
likelihood per joint posterior draw, then posterior integration follows.
"""
import numpy as np
from scipy.special import log_expit, logsumexp


def loglik_last10(pumps, explosions, draws, n_training=20):
    """Evaluate an observed BART action path conditional on history.

    Parameters
    ----------
    pumps, explosions : (30,) integer arrays
        Real chronological balloons; explosion=1 means external burst.
    draws : (S,4) array
        Aligned posterior draws in the order phi, eta, gamma, tau.
    n_training : int
        Number of preceding balloons used only for belief-history updates.

    Returns
    -------
    (S,) float array of held-out block conditional log likelihoods.
    """
    p = np.asarray(pumps)
    e = np.asarray(explosions)
    theta = np.asarray(draws, dtype=np.float64)
    if p.shape != (30,) or e.shape != (30,) or theta.ndim != 2 or theta.shape[1] != 4:
        raise ValueError('Expected 30 balloons and S x 4 joint posterior matrix')
    if not 0 <= n_training <= 30:
        raise ValueError('Invalid chronological training split')
    if (not np.isfinite(p).all() or not np.isfinite(e).all()
            or np.any(p < 0) or np.any(np.floor(p) != p)
            or np.any((e != 0) & (e != 1)) or np.any((e == 1) & (p == 0))):
        raise ValueError('Invalid balloon/voluntary-stop coding')
    if not np.isfinite(theta).all():
        raise ValueError('Nonfinite posterior values')
    phi, eta, gam, tau = theta.T
    if (np.any(phi <= 0) or np.any(phi >= 1) or np.any(eta <= 0)
            or np.any(gam <= 0) or np.any(tau <= 0)):
        raise ValueError('Posterior parameter outside official parameter support')
    n_succ = 0
    n_pump = 0
    output = np.zeros(len(theta), dtype=float)
    for k, (pump, burst) in enumerate(zip(p, e)):
        pump = int(pump); burst = int(burst)
        if k >= n_training:
            # log(survival) = log(phi+eta*n_succ) - log(1+eta*n_pump).
            # s in (0,1) for valid histories and model parameter support.
            log_s = np.log(phi + eta * n_succ) - np.log1p(eta * n_pump)
            if not np.isfinite(log_s).all() or np.any(log_s >= 0):
                raise ArithmeticError('Non-finite/degenerate survival belief')
            omega = -gam / log_s
            # Every observed pump is a voluntary continue action.
            if pump:
                l = np.arange(1, pump + 1, dtype=float)
                logits = tau[:, None] * (omega[:, None] - l[None, :])
                output += log_expit(logits).sum(axis=1)
            # A voluntary stop is observed ONLY for a cashout; bursts are
            # exogenous censoring and add no stop probability factor.
            if burst == 0:
                output += log_expit(-tau * (omega - (pump + 1)))
        # The exact official Stan across-balloon history update, including
        # *observed* held-out balloons. Never score training decisions.
        n_succ += pump - burst
        n_pump += pump
    if not np.isfinite(output).all():
        raise ArithmeticError('Nonfinite predictive action log likelihood')
    return output


def log_marginal(block_loglik):
    """Monte Carlo posterior mean of block probability on log scale."""
    x = np.asarray(block_loglik, dtype=float)
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
        raise ValueError('Expected finite log-likelihood vector')
    return float(logsumexp(x) - np.log(x.size))


def summarise_chain_scores(loglik_four_chains):
    """One participant's full-chain and half-chain score sensitivity.

    Posterior likelihood-weight ESS measures importance-weight concentration,
    NOT MCMC effective sample size or an estimate of numerical MCSE.
    """
    x = np.asarray(loglik_four_chains, dtype=float)
    if x.shape != (4, 2000) or not np.isfinite(x).all():
        raise ValueError('Expected four x 2000 finite block-loglik scores')
    pooled = log_marginal(x.ravel())
    chains = [log_marginal(z) for z in x]
    halves = [[log_marginal(z[:1000]), log_marginal(z[1000:])] for z in x]
    chain_weights = np.exp(np.asarray(chains) - pooled) / 4
    all_weights = np.exp(x - pooled - np.log(x.size))
    weight_ess = 1 / float(np.sum(all_weights**2))
    if not np.isclose(chain_weights.sum(), 1, atol=1e-10):
        raise ArithmeticError('Invalid posterior-chain weight decomposition')
    return {'pooled_lpd': pooled, 'chain_lpd': chains, 'half_chain_lpd': halves,
            'max_chain_weight': float(chain_weights.max()),
            'max_draw_weight': float(all_weights.max()),
            'likelihood_weight_ess': weight_ess}
