"""Fixed-target recovery summaries and sampler diagnostics.

The original unpermuted draw tensor is kept in iteration × chain × scalar
order. ArviZ receives the chain × draw order for rank-normalized R-hat and
bulk/tail ESS. The coverage indicator compares each generating value with
its posterior equal-tailed interval.
"""
import numpy as np

CHAINS = 4
ITER = 2000
WARMUP = 1000
MAX_TREEDEPTH = 12


def chains_and_parameters(fit) -> tuple[np.ndarray, list[str], dict]:
    """Extract *unpermuted* posterior draws, preserving exact chain identity."""
    arr = np.asarray(fit.extract(permuted=False, inc_warmup=False), dtype=np.float64)
    names = list(fit.flatnames)
    assert arr.ndim == 3 and arr.shape[:2] == (ITER - WARMUP, CHAINS), \
        f"Unexpected PyStan draw shape {arr.shape}"
    if arr.shape[2] == len(names) + 1 and "lp__" not in names:
        names.append("lp__")
    assert arr.shape[2] == len(names), f"flatnames/draws mismatch: {arr.shape}, {len(names)}"
    assert len(set(names)) == len(names), "duplicate posterior flatnames"
    assert np.isfinite(arr).all(), "nonfinite posterior draws"
    positions = {name: idx for idx, name in enumerate(names)}
    required = ["mu_log_omega", "sigma_log_omega", "mu_log_tau", "sigma_log_tau"]
    required += [f"omega0[{i}]" for i in range(1, 61)]
    required += [f"tau[{i}]" for i in range(1, 61)]
    assert all(name in positions for name in required), "required posterior fields missing"

    # ArviZ convention: (chain, draw[, participant]).
    sampled = {}
    for key in ("mu_log_omega", "sigma_log_omega", "mu_log_tau", "sigma_log_tau"):
        sampled[key] = arr[:, :, positions[key]].T.copy()
    for key in ("omega0", "tau"):
        indices = [positions[f"{key}[{i}]"] for i in range(1, 61)]
        sampled[key] = arr[:, :, indices].transpose(1, 0, 2).copy()
    return arr, names, sampled


def diagnostics(fit, sampled: dict) -> dict:
    diagnostic_list = fit.get_sampler_params(inc_warmup=False)
    assert len(diagnostic_list) == CHAINS
    per_chain = []
    for c, chain in enumerate(diagnostic_list, 1):
        div = np.asarray(chain["divergent__"], dtype=int)
        depth = np.asarray(chain["treedepth__"], dtype=int)
        energies = np.asarray(chain["energy__"], dtype=float)
        assert len(div) == ITER-WARMUP and len(depth) == len(div) and len(energies) == len(div)
        assert np.isfinite(energies).all()
        denom = float(np.var(energies))
        bfmi = (float(np.mean(np.diff(energies)**2)) / denom) if denom > 0 else 0.0
        per_chain.append({"chain": c, "divergences": int(div.sum()),
                          "treedepth_hits": int(np.sum(depth >= MAX_TREEDEPTH)),
                          "max_observed_treedepth": int(depth.max()), "bfmi": bfmi,
                          "mean_accept_stat": float(np.mean(chain["accept_stat__"]))
                          if "accept_stat__" in chain else None})
    result = {"chains": per_chain, "rank_bulk_tail": "PENDING", "diagnostic_method": None}
    try:
        import arviz as az
        posterior = az.from_dict(posterior=sampled).posterior
        rh = az.rhat(posterior, method="rank")
        bulk = az.ess(posterior, method="bulk")
        tail = az.ess(posterior, method="tail")
        details = {}
        for key in sampled:
            r = np.asarray(rh[key], dtype=float)
            b = np.asarray(bulk[key], dtype=float)
            t = np.asarray(tail[key], dtype=float)
            assert np.isfinite(r).all() and np.isfinite(b).all() and np.isfinite(t).all()
            details[key] = {"max_rank_rhat": float(r.max()),
                            "min_bulk_ess": float(b.min()),
                            "min_tail_ess": float(t.min())}
        result["diagnostic_method"] = {"library": "arviz", "version": az.__version__,
                                       "rhat": "rank", "ess": ["bulk", "tail"]}
        result["rank_bulk_tail"] = details
    except (ImportError, ModuleNotFoundError):
        result["diagnostic_method"] = "ArviZ unavailable; unpermuted chain draws retained for independent QA"
    return result


def compute_recovery(sampled: dict, provenance: dict) -> tuple[list[list[object]], list[list[object]]]:
    """Numerical recovery at individual and hyperparameter levels ."""
    rows = []
    for key, truth_key in (("omega0", "true_omega0"), ("tau", "true_tau")):
        draw = sampled[key].reshape(-1, 60)
        truths = provenance[truth_key]
        for idx in range(60):
            v = draw[:, idx]
            actual = truths[idx]
            q025, median, q975 = np.quantile(v, [0.025, .5, .975])
            avg = float(v.mean())
            rows.append([idx+1, key, actual, avg, float(median), float(q025),
                         float(q975), avg - actual, float(q975 - q025),
                         int(q025 <= actual <= q975)])
    hyper = []
    for key in ("mu_log_omega", "sigma_log_omega", "mu_log_tau", "sigma_log_tau"):
        draw = sampled[key].ravel()
        actual = provenance["true_hyperparameters"][key]
        q025, median, q975 = np.quantile(draw, [0.025, .5, .975])
        hyper.append([key, actual, float(draw.mean()), float(median),
                      float(q025), float(q975), float(draw.mean())-actual,
                      int(q025 <= actual <= q975)])
    return rows, hyper


def qa_gate(diag: dict) -> tuple[str, list[str]]:
    problems = []
    for c in diag["chains"]:
        if c["divergences"] != 0: problems.append(f"chain{c['chain']}: divergences")
        if c["treedepth_hits"] != 0: problems.append(f"chain{c['chain']}: treedepth hits")
        if c["bfmi"] <= .3: problems.append(f"chain{c['chain']}: BFMI <= .3")
    if not isinstance(diag["rank_bulk_tail"], dict):
        problems.append("rank Rhat and bulk/tail ESS not independently computed")
        return "SAMPLER_QA_INCOMPLETE", problems
    for key, d in diag["rank_bulk_tail"].items():
        if d["max_rank_rhat"] >= 1.01: problems.append(f"{key}: rank Rhat >=1.01")
        if d["min_bulk_ess"] < 400: problems.append(f"{key}: bulk ESS <400")
        if d["min_tail_ess"] < 400: problems.append(f"{key}: tail ESS <400")
    return ("SAMPLER_QA_PASS" if not problems else "SAMPLER_QA_FAILED"), problems
