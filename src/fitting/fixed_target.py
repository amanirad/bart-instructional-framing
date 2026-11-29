"""Hierarchical fixed-target fitting and posterior export (M4).

The scalar-axis mapping is checked against named PyStan extracts. We archive
chain CSVs, posterior draws and sampler diagnostics before evaluating model
adequacy. The first-20 and full-session fits use the same Stan definition.
"""
from pathlib import Path
from collections.abc import Mapping
import csv
import hashlib
import json
import math
import numpy as np

CHAINS = 4
ITER = 2000
WARMUP = 1000
TREEDEPTH = 12
STAN_SHA = '35bc8289b28b27e71fccf336ab3edea8cdff9b9a73d60c9e642a5d887fbbaf6b'


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def log_p1(value: float) -> float:
    return (-math.log1p(math.exp(-value)) if value >= 0
            else value - math.log1p(math.exp(value)))


def balloon_loglik(pumps: int, explosion: int, omega: float, tau: float) -> float:
    total = sum(log_p1(tau * (omega - level))
                for level in range(1, pumps + 1))
    if explosion == 0:
        total += log_p1(-tau * (omega - (pumps + 1)))
    return total


def verified_stan_scalar_mapping(fit, draws, n_balloons):
    """Validate every scalar-axis label and test selected values against named Stan extracts.

    PyStan 2's unpermuted draws can include an extra lp__ column that
    ``fit.flatnames`` does not enumerate. Never guess the extra column's
    position except the documented trailing lp__ convention; verify several
    named extraction values before accepting any candidate mapping.
    """
    import numpy as np

    if draws.ndim != 3 or draws.shape[1] != CHAINS or draws.shape[0] != ITER-WARMUP:
        raise AssertionError(f"Unexpected postwarmup shape: {draws.shape}")
    if not np.isfinite(draws).all():
        raise AssertionError("Nonfinite posterior draws")

    raw = [str(x) for x in fit.flatnames]
    sim = [str(x) for x in fit.sim.get("fnames_oi", [])]
    possibilities = (sim, sim + ["lp__"], raw, raw + ["lp__"])
    required = (
        "mu_log_omega", "sigma_log_tau", "omega0[1]", "tau[60]",
        "log_lik_balloon[1,1]", f"log_lik_balloon[60,{n_balloons}]",
        "log_lik_person[60]", "lp__"
    )
    # Extract only the quantities needed to substantiate the scalar-axis order.
    # The balloon log-likelihood matrix is read once and promptly released.
    requested = ("mu_log_omega", "sigma_log_tau", "omega0", "tau",
                 "log_lik_balloon", "log_lik_person")
    named = fit.extract(pars=list(requested), permuted=False, inc_warmup=False)
    if not isinstance(named, Mapping) or not set(requested).issubset(named):
        raise AssertionError("PyStan named extracts unavailable")
    indices = {
        "mu_log_omega": ("mu_log_omega", ()),
        "sigma_log_tau": ("sigma_log_tau", ()),
        "omega0[1]": ("omega0", (0,)),
        "tau[60]": ("tau", (59,)),
        "log_lik_balloon[1,1]": ("log_lik_balloon", (0, 0)),
        f"log_lik_balloon[60,{n_balloons}]": ("log_lik_balloon", (59, n_balloons-1)),
        "log_lik_person[60]": ("log_lik_person", (59,))
    }
    checked = set()
    for proposed in possibilities:
        if len(proposed) != draws.shape[2] or len(set(proposed)) != len(proposed):
            continue
        if not set(required).issubset(proposed) or proposed[-1] != "lp__":
            continue
        idx = {name: i for i, name in enumerate(proposed)}
        matched = True
        for label, (base, subscripts) in indices.items():
            array = np.asarray(named[base], dtype=float)
            if array.shape[:2] != draws.shape[:2]:
                raise AssertionError(f"Named extract shape mismatch for {base}: {array.shape}")
            test = array[(slice(None), slice(None)) + subscripts]
            if test.shape != draws.shape[:2]:
                raise AssertionError(f"Indexed extract shape mismatch for {label}")
            if not np.array_equal(test, draws[:, :, idx[label]]):
                matched = False
                break
            checked.add(label)
        if matched and len(checked) == len(indices):
            return proposed, {
                "scalar_names_count": len(proposed),
                "flatnames_count": len(raw),
                "fnames_oi_count": len(sim),
                "independently_checked_name_values": sorted(checked),
                "exact_draw_equality": True,
                "lp_last": True
            }
    raise AssertionError(
        "No candidate scalar names match unpermuted posterior and named PyStan extracts; "
        f"draw columns={draws.shape[2]}, flatnames={len(raw)}, fnames_oi={len(sim)}"
    )


def checked_sampler_archives(sampler, n_draws):
    """Normalize PyStan2's list of per-chain OrderedDicts and validate shapes."""
    import numpy as np
    fields = {"accept_stat__", "stepsize__", "treedepth__", "n_leapfrog__",
              "divergent__", "energy__"}
    if len(sampler) != CHAINS:
        raise AssertionError("Sampler chain count mismatch")
    result = {}
    for c, chain in enumerate(sampler, 1):
        if not isinstance(chain, Mapping) or not fields.issubset(chain):
            raise AssertionError("Sampler must be a PyStan2 per-chain mapping")
        for param, values in chain.items():
            arr = np.asarray(values, dtype=float)
            if arr.shape != (n_draws,) or not np.isfinite(arr).all():
                raise AssertionError(f"Invalid sampler array: chain {c}, {param}")
            result[f"chain{c:02d}__{param}"] = arr
    return result


def verify_persisted_chain_csv(private):
    """Record evidence that four retained private Stan CSVs exist after HMC."""
    import csv
    chain_dir = private / "stan_chain_csv"
    paths = sorted(chain_dir.glob("m4_draws*.csv"))
    if len(paths) != CHAINS:
        raise AssertionError(f"Expected four persisted Stan CSVs; found {len(paths)}")
    receipts = []
    for p in paths:
        if p.is_symlink() or not p.is_file() or p.stat().st_size < 1000:
            raise AssertionError(f"Missing/invalid persisted Stan CSV: {p.name}")
        with p.open(newline="", encoding="utf-8") as stream:
            header = next((line for line in stream if not line.startswith("#") and line.strip()), "")
        columns = next(csv.reader([header])) if header else []
        if "lp__" not in columns or "energy__" not in columns:
            raise AssertionError(f"Unexpected Stan CSV header: {p.name}")
        receipts.append({"file": p.name, "bytes": p.stat().st_size,
                         "sha256": sha256(p), "column_count": len(columns)})
    return receipts


def summarize_chains(draws, name_index, sampler):
    import numpy as np
    import arviz as az

    def scalar(name):
        return draws[:, :, name_index[name]].T
    posterior = {}
    for name in ("mu_log_omega", "sigma_log_omega", "mu_log_tau", "sigma_log_tau"):
        posterior[name] = scalar(name)
    for name in ("z_omega", "z_tau", "omega0", "tau"):
        posterior[name] = np.stack([scalar(f"{name}[{j}]") for j in range(1, 61)], axis=-1)
    idata = az.from_dict(posterior=posterior)
    rh = az.rhat(idata, method="rank")
    ess_bulk = az.ess(idata, method="bulk")
    ess_tail = az.ess(idata, method="tail")
    all_rows = []
    summary = {"max_rank_rhat": 0, "min_bulk_ess": float("inf"),
               "min_tail_ess": float("inf")}
    for var, arr in posterior.items():
        value = np.asarray(arr)
        dims = value.shape[2:]
        n = int(np.prod(dims)) if dims else 1
        for j in range(n):
            name = f"{var}[{j+1}]" if dims else var
            post = value.reshape(CHAINS * (ITER-WARMUP), n)[:, j]
            rhat = float(np.asarray(rh[var]).reshape(-1)[j])
            bulk = float(np.asarray(ess_bulk[var]).reshape(-1)[j])
            tail = float(np.asarray(ess_tail[var]).reshape(-1)[j])
            assert np.isfinite([rhat, bulk, tail]).all()
            all_rows.append({"parameter": name, "mean": float(post.mean()),
                             "sd": float(post.std(ddof=1)),
                             "q025": float(np.quantile(post, 0.025)),
                             "median": float(np.median(post)),
                             "q975": float(np.quantile(post, 0.975)),
                             "rank_rhat": rhat, "bulk_ess": bulk, "tail_ess": tail})
            summary["max_rank_rhat"] = max(summary["max_rank_rhat"], rhat)
            summary["min_bulk_ess"] = min(summary["min_bulk_ess"], bulk)
            summary["min_tail_ess"] = min(summary["min_tail_ess"], tail)
    assert len(all_rows) == 244  # four hyper, 120 z, 120 effective individual parameters
    chain_reports = []
    for c, params in enumerate(sampler, 1):
        energy = np.asarray(params["energy__"], dtype=float)
        depths = np.asarray(params["treedepth__"], dtype=int)
        divergent = np.asarray(params["divergent__"], dtype=int)
        assert energy.shape == (ITER-WARMUP,)
        assert np.isfinite(energy).all()
        var_energy = float(np.var(energy, ddof=1))
        bfmi = float(np.mean(np.diff(energy) ** 2) / var_energy) if var_energy > 0 else 0
        chain_reports.append({"chain": c, "divergences": int(divergent.sum()),
                              "treedepth_hits": int(np.sum(depths >= TREEDEPTH)),
                              "bfmi": bfmi, "max_observed_treedepth": int(depths.max())})
    summary["chains"] = chain_reports
    summary["diagnostic_method"] = "ArviZ rank Rhat, bulk/tail ESS; sample BFMI from postwarmup sampler energy"
    summary["thresholds"] = {"max_rank_rhat_lt": 1.01, "min_bulk_ess_gte": 400,
                             "min_tail_ess_gte": 400, "divergences": 0,
                             "treedepth_hits": 0, "bfmi_gt": 0.3}
    summary["screen_pass"] = (
        summary["max_rank_rhat"] < 1.01 and summary["min_bulk_ess"] >= 400
        and summary["min_tail_ess"] >= 400
        and all(x["divergences"] == x["treedepth_hits"] == 0 and x["bfmi"] > 0.3
                for x in chain_reports))
    return all_rows, summary


def validate_generated_likelihood(draws, name_index, stan_data):
    """Cross-check generated likelihood against direct Python decision log probabilities."""
    max_error = 0.0
    count = 0
    for iteration, chain in ((0, 0), (31, 1), (237, 2), (941, 3)):
        for sid in (1, 3, 17, 60):
            omega = float(draws[iteration, chain, name_index[f"omega0[{sid}]"]])
            tau = float(draws[iteration, chain, name_index[f"tau[{sid}]"]])
            personal = 0.0
            for trial in range(1, stan_data["T"]+1):
                observed = float(draws[iteration, chain,
                                       name_index[f"log_lik_balloon[{sid},{trial}]"]])
                n = stan_data["pumps"][sid-1][trial-1]
                e = stan_data["explosion"][sid-1][trial-1]
                reference = balloon_loglik(n, e, omega, tau)
                max_error = max(max_error, abs(observed-reference))
                personal += reference
                count += 1
            computed = float(draws[iteration, chain, name_index[f"log_lik_person[{sid}]"]])
            max_error = max(max_error, abs(computed-personal))
    return {"checked_balloon_scores": count, "max_abs_error": max_error,
            "pass": max_error <= 1e-8}


def fit_session(stan_data, model_path, directory, seed, adapt_delta):
    """Run the recorded M4 configuration for a prepared 20- or 30-balloon session.

    We retain the four original Stan chain CSVs before accessing the fit object.
    The generated likelihood is checked on observed choices, including the
    terminal voluntary stop only for an unburst balloon. Failed diagnostics
    are written with the fit; no automatic resampling is performed.
    """
    from importlib.metadata import version
    import pystan
    if version('pystan') != '2.19.1.1':
        raise RuntimeError('Require PyStan 2.19.1.1 for this fitting routine')
    model_path, directory = Path(model_path), Path(directory)
    if sha256(model_path) != STAN_SHA:
        raise ValueError('M4 Stan source differs from the fitted model')
    if stan_data['N'] != 60 or stan_data['T'] not in (20, 30):
        raise ValueError('Expected 60 subjects and 20 or 30 balloons')
    directory.mkdir(mode=0o700)
    (directory / 'stan_chain_csv').mkdir()
    model = pystan.StanModel(model_code=model_path.read_text(),
                             model_name='bart_fixed_target', verbose=False)
    fit = model.sampling(data=stan_data, iter=ITER, warmup=WARMUP,
                         chains=CHAINS, n_jobs=CHAINS, seed=seed,
                         init='random',
                         sample_file=str(directory / 'stan_chain_csv/m4_draws.csv'),
                         control={'adapt_delta': adapt_delta, 'max_treedepth': TREEDEPTH})
    chain_csv_receipt = verify_persisted_chain_csv(directory)
    draws = np.asarray(fit.extract(permuted=False, inc_warmup=False))
    names, mapping_qa = verified_stan_scalar_mapping(fit, draws, stan_data['T'])
    index = {name: i for i, name in enumerate(names)}
    with (directory / 'posterior_chain_draws.npz').open('xb') as stream:
        np.savez_compressed(stream, draws=draws,
                            stan_full_names=np.asarray(names, dtype='U100'),
                            axis_description=np.asarray(['postwarmup_iteration', 'chain', 'stan_scalar_parameter']))
    sampler = fit.get_sampler_params(inc_warmup=False)
    checked = checked_sampler_archives(sampler, ITER-WARMUP)
    with (directory / 'sampler_draws_by_chain.npz').open('xb') as stream:
        np.savez_compressed(stream, **checked)
    rows, diagnostics = summarize_chains(draws, index, sampler)
    with (directory / 'parameter_diagnostics.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    loglik = validate_generated_likelihood(draws, index, stan_data)
    report = dict(model='M4', stan_sha256=STAN_SHA, N=60, T=stan_data['T'],
                  mcmc=dict(seed=seed, chains=CHAINS, iter=ITER, warmup=WARMUP,
                            init='random', adapt_delta=adapt_delta, max_treedepth=TREEDEPTH),
                  diagnostics=diagnostics, generated_loglik_check=loglik,
                  parameter_axis_mapping=mapping_qa, chain_csv_receipt=chain_csv_receipt,
                  screen_pass=bool(diagnostics['screen_pass'] and loglik['pass']))
    with (directory / 'fit_report.json').open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    return report
