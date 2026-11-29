"""The prespecified Par4-generated, M4-fitted cross-model analysis.

The fitted model is deliberately different from the generating model.
We summarize its posterior parameters without treating them as recovered truths.
"""
from __future__ import annotations
import math
import numpy as np
N, T, P = 60, 30, 129
CHAINS, ITER, WARMUP = 4, 2000, 1000
SEED, ADAPT_DELTA, MAX_TREEDEPTH = 2026111307, .95, 12


def log_continue(x: float) -> float:
    if x >= 0:
        return -math.log1p(math.exp(-x))
    return x - math.log1p(math.exp(x))

def independent_loglik(p: int, b: int, omega: float, tau: float) -> float:
    """Choice likelihood; burst censors the otherwise terminal stop."""
    assert 0 <= p <= 128 and b in (0, 1) and (p or not b)
    return math.fsum(log_continue(tau * (omega - i)) for i in range(1, p + 1)) + (
        log_continue(-tau * (omega - (p + 1))) if b == 0 else 0.0)

def postdraws(fit):
    import numpy as np
    a = np.asarray(fit.extract(permuted=False, inc_warmup=False), dtype=np.float64)
    names = list(fit.flatnames)
    assert a.ndim == 3 and a.shape[:2] == (ITER - WARMUP, CHAINS)
    if a.shape[2] == len(names) + 1 and "lp__" not in names:
        names.append("lp__")
    assert a.shape[2] == len(names) and np.isfinite(a).all()
    assert len(names) == len(set(names))
    pos = {n: i for i, n in enumerate(names)}
    needed = ["mu_log_omega", "sigma_log_omega", "mu_log_tau", "sigma_log_tau"]
    for n in ("omega0", "tau"):
        needed.extend("%s[%d]" % (n, i) for i in range(1, N+1))
    assert all(n in pos for n in needed), "STOP: posterior missing individual parameters"
    sampled = {n: a[:, :, pos[n]].T.copy() for n in needed[:4]}
    for n in ("omega0", "tau"):
        ix = [pos["%s[%d]" % (n, i)] for i in range(1, N+1)]
        sampled[n] = a[:, :, ix].transpose(1, 0, 2).copy()
    return a, names, sampled

def diagnostics(fit, sampled):
    import numpy as np
    import arviz as az
    diag = {"by_chain": [], "parameter": {},
            "diagnostic_method": "arviz rank_rhat/bulk_ess/tail_ess; PyStan2 sampler_params"}
    chains = fit.get_sampler_params(inc_warmup=False)
    assert len(chains) == CHAINS
    for idx, chain in enumerate(chains, 1):
        energies = np.asarray(chain["energy__"], dtype=float)
        assert np.isfinite(energies).all() and len(energies) == ITER - WARMUP
        ef = np.var(energies)
        bfmi = float(np.mean(np.diff(energies) ** 2) / ef) if ef > 0 else 0.0
        diag["by_chain"].append({
            "chain": idx, "divergences": int(np.sum(chain["divergent__"])),
            "treedepth_hits": int(np.sum(np.asarray(chain["treedepth__"]) >= MAX_TREEDEPTH)),
            "bfmi": bfmi, "max_treedepth": int(np.max(chain["treedepth__"]))})
    posterior = az.from_dict(posterior=sampled).posterior
    r, bulk, tail = az.rhat(posterior, method="rank"), az.ess(posterior, method="bulk"), az.ess(posterior, method="tail")
    for name in sampled:
        rank, essb, esst = np.asarray(r[name]), np.asarray(bulk[name]), np.asarray(tail[name])
        assert np.isfinite(rank).all() and np.isfinite(essb).all() and np.isfinite(esst).all()
        diag["parameter"][name] = {
            "max_rank_rhat": float(rank.max()),
            "min_bulk_ess": float(essb.min()),
            "min_tail_ess": float(esst.min())}
    return diag, chains

def diagnostic_gate(diag):
    problems = []
    for d in diag["by_chain"]:
        for key, failure in (
            ("divergences", d["divergences"] != 0),
            ("treedepth_hits", d["treedepth_hits"] != 0),
            ("bfmi", d["bfmi"] <= .3)):
            if failure:
                problems.append("chain%d %s" % (d["chain"], key))
    for name, item in diag["parameter"].items():
        if item["max_rank_rhat"] >= 1.01:
            problems.append(name + ": rank Rhat >=1.01")
        if item["min_bulk_ess"] < 400:
            problems.append(name + ": bulk ESS <400")
        if item["min_tail_ess"] < 400:
            problems.append(name + ": tail ESS <400")
    return ("SAMPLER_QA_PASS" if not problems else "SAMPLER_QA_FAIL_PRESERVED", problems)
