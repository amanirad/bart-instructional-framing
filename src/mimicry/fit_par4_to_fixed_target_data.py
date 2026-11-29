"""The prespecified M4-generated, Par4-fitted cross-model analysis.

The original hBayesDM 1.1.1 wrapper did not expose a Stan sampler seed.
For this cross-fit only, we scoped a seed hook to one PyStan sampling call.
The hook also saves the chain-aligned output before hBayesDM postprocessing.
"""
from __future__ import annotations
from contextlib import contextmanager
from unittest.mock import patch
from pathlib import Path
import csv
import hashlib
import inspect
import json
import math

N, T, P = 60, 30, 8
CHAIN, ITER, WARMUP = 4, 4000, 2000
HMC_SEED, ADAPT_DELTA, TREEDEPTH = 2026111313, .95, 10
PARAMS = ['mu_phi','mu_eta','mu_gam','mu_tau','sigma','phi','eta','gam','tau','log_lik']
MONITORED = PARAMS[:-1]


def digest(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()

def read_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))

def write_json_new(p: Path, obj: dict) -> None:
    with p.open("x", encoding="utf-8") as f:
        json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")

def log_sigmoid(x: float) -> float:
    return -math.log1p(math.exp(-x)) if x >= 0 else x - math.log1p(math.exp(x))

def stan_equivalent_person_ll(theta: tuple[float, float, float, float],
                              trials: list[tuple[int, int]]) -> float:
    """Official Par4 conditional choices, including observed history/censoring.

    Burst thresholds are deliberately absent: the likelihood conditions on
    observed pump choices; a burst terminates the balloon exogenously.
    """
    phi, eta, gam, tau = theta
    assert 0 < phi < 1 and eta > 0 and gam > 0 and tau > 0
    successes = pumps_before = 0
    ll = 0.0
    for pumps, burst in trials:
        assert 0 <= pumps <= 128 and burst in (0, 1)
        assert (pumps > 0 or burst == 0)
        survival = (phi + eta * successes) / (1 + eta * pumps_before)
        assert 0 < survival < 1
        omega = -gam / math.log(survival)
        ll += math.fsum(log_sigmoid(tau * (omega - level))
                        for level in range(1, pumps + 1))
        if burst == 0:
            ll += log_sigmoid(-tau * (omega - (pumps + 1)))
        successes += pumps - burst
        pumps_before += pumps
    return ll

def official_settings() -> dict:
    return {"niter": ITER, "nwarmup": WARMUP, "nchain": CHAIN,
            "ncore": CHAIN, "nthin": 1, "inits": "random", "ind_pars": "mean",
            "model_regressor": False, "vb": False, "inc_postpred": False,
            "adapt_delta": ADAPT_DELTA, "stepsize": 1,
            "max_treedepth": TREEDEPTH}

def random_seed_plan() -> dict:
    """One explicit PyStan HMC seed; no VB or auxiliary RNG stage.

    Stan/PyStan internally derives distinct streams for four chains. The
    original hBayesDM wrapper cannot forward a user-supplied seed. We
    therefore intercept only StanModel.sampling for this single invocation.
    """
    return {"hmc_seed": HMC_SEED,
            "initialization": "official hBayesDM inits=random; PyStan seeded random initialization",
            "vb_initialization": "NOT_PERFORMED",
            "hmc_sampling": "official sm.sampling, seeded",
            "seed_injection": "scoped PyStan StanModel.sampling method wrapper"}

def snapshot_raw_fit(fit, private: Path) -> dict:
    """Archive the sampler output before postprocessing.

    Save the complete, chain-aligned PyStan 2 posterior output (including lp__
    when present) and sampler diagnostics, without guessing latent Stan names.
    Keep raw data even when subsequent name/diagnostic/likelihood QA fails.
    """
    import numpy as np
    assert private.is_dir()
    raw = np.asarray(fit.extract(permuted=False, inc_warmup=False), dtype=np.float64)
    assert raw.ndim == 3 and raw.shape[:2] == (ITER - WARMUP, CHAIN), (
        "STOP: raw PyStan posterior dimensions", raw.shape)
    # Capture data FIRST.  It remains available if metadata QA later fails.
    target = private / "posterior_unpermuted_selected_float64.npz"
    with target.open("xb") as stream:
        np.savez_compressed(stream, draws=raw)
    labels = [str(x) for x in fit.sim.get("fnames_oi", ())]
    if len(labels) == raw.shape[2] - 1 and "lp__" not in labels:
        labels.append("lp__")
    meta = {"flatnames": labels,
            "shape_draw_chain_parameter": list(raw.shape),
            "extraction": "fit.extract(permuted=False,inc_warmup=False)",
            "captured_before_hbayesdm_return": True,
            "observed_fnames_oi": [str(x) for x in fit.sim.get("fnames_oi", ())],
            "posterior_sha256": digest(target),
            "labels_match_shape": len(labels) == raw.shape[2],
            "retained_model": "official_hbayesdm_1.1.1_bart_par4"}
    write_json_new(private / "posterior_flatnames.json", meta)
    # Save all raw HMC statistics BEFORE any rank diagnostics or likelihood QA.
    sampler = fit.get_sampler_params(inc_warmup=False)
    assert len(sampler) == CHAIN, "STOP: sampler chain count"
    with (private / "sampler_params_postwarmup.npz").open("xb") as stream:
        np.savez_compressed(stream, **{
            "chain%d__%s" % (i+1, k): np.asarray(v)
            for i, chain in enumerate(sampler) for k, v in chain.items()})
    write_json_new(private / "EARLY_POSTERIOR_CAPTURE.json", {
        "status": "POSTERIOR_AND_SAMPLER_CAPTURED_BEFORE_POSTPROCESSING",
        "posterior_sha256": digest(target),
        "flatnames_sha256": digest(private / "posterior_flatnames.json"),
        "sampler_sha256": digest(private / "sampler_params_postwarmup.npz"),
        "raw_shape": list(raw.shape),
        "model_names_verified_later": False})
    assert len(labels) == raw.shape[2], "STOP: PyStan name count mismatch; raw saved"
    assert len(set(labels)) == len(labels), "STOP: duplicate PyStan names; raw saved"
    return meta

@contextmanager
def seeded_pystan_calls(stan_model_class, capture_dir: Path = None):
    """Add exactly one seed to one official sampling call, then restore API."""
    sampling_original = stan_model_class.sampling
    trace = {"vb_calls": 0, "hmc_calls": 0, "hmc_seed_requested": HMC_SEED,
             "initialization": "random", "prior_vb_failure": True}

    def seeded_sampling(self, *args, **kwargs):
        assert trace["hmc_calls"] == 0, "STOP: multiple MCMC sampling calls"
        assert "seed" not in kwargs, "STOP: unexpected seed supplied upstream"
        assert kwargs.get("init") == "random", "STOP: unexpected initialization"
        assert kwargs.get("chains") == CHAIN, "STOP: chain count changed"
        assert kwargs.get("iter") == ITER, "STOP: iterations changed"
        assert kwargs.get("warmup") == WARMUP, "STOP: warmup changed"
        assert kwargs.get("thin") == 1, "STOP: thinning changed"
        assert kwargs.get("n_jobs") == CHAIN, "STOP: number of cores changed"
        assert kwargs.get("control") == {
            "adapt_delta": ADAPT_DELTA, "stepsize": 1,
            "max_treedepth": TREEDEPTH}, "STOP: HMC controls changed"
        trace["hmc_calls"] += 1
        arguments = dict(kwargs, seed=HMC_SEED)
        if capture_dir is not None:
            assert "sample_file" not in arguments, "STOP: unexpected sample_file"
            assert capture_dir.is_dir(), "STOP: private provenance directory missing"
            # Native Stan chain CSVs provide an extra preservation layer if
            # process postprocessing fails or raw export cannot finish.
            arguments["sample_file"] = str(capture_dir / "native_stan_chain_samples.csv")
        fit = sampling_original(self, *args, **arguments)
        if capture_dir is not None:
            snapshot_raw_fit(fit, capture_dir)
            trace["early_posterior_capture"] = "COMPLETE"
        return fit

    with patch.object(stan_model_class, "sampling", seeded_sampling):
        yield trace

def verify_seed_hook_source() -> dict:
    """Pin installed official interfaces; require native random-init path."""
    import pystan
    from hbayesdm.base import TaskModel
    assert pystan.__version__ == "2.19.1.1"
    sig = inspect.signature(pystan.StanModel.sampling)
    assert "seed" in sig.parameters and "init" in sig.parameters
    source = inspect.getsource(TaskModel._fit_stan_model)
    init_source = inspect.getsource(TaskModel._prepare_gen_init)
    run_source = inspect.getsource(TaskModel._run)
    assert "sm.sampling(" in source and "seed=" not in source
    assert "return 'random'" in init_source
    assert "self._prepare_gen_init(inits, n_subj)" in run_source
    base = Path(inspect.getfile(TaskModel))
    stanmodel = Path(inspect.getfile(pystan.StanModel))
    return {"hbayesdm_base_sha256": digest(base),
            "pystan_model_sha256": digest(stanmodel),
            "sampling_signature": str(sig),
            "prior_VB_failed": True}

def expected_flatnames() -> list[str]:
    """Stan declaration order for monitored variables, omitting huge y_pred GQ."""
    vector_sizes = {"sigma": 4, "phi": N, "eta": N,
                    "gam": N, "tau": N, "log_lik": N}
    out = []
    for p in PARAMS:
        size = vector_sizes.get(p)
        if size is None:
            out.append(p)
        else:
            out.extend("%s[%d]" % (p, j) for j in range(1, size+1))
    return out

def extract_monitored(fit, private: Path):
    """Read already-preserved samples; independently align official variables.

    The official wrapper does not retain latent `mu_pr`. Query fit.sim first
    and align names with the immediately saved unpermuted posterior.
    """
    import numpy as np
    available = list(fit.sim["pars_oi"])
    missing = [var for var in PARAMS if var not in available]
    assert not missing, ("STOP: official fit missing retained variables", missing, available)
    meta = read_json(private / "posterior_flatnames.json")
    names = meta["flatnames"]
    with np.load(private / "posterior_unpermuted_selected_float64.npz",
                 allow_pickle=False) as z:
        raw = np.asarray(z["draws"], dtype=np.float64)
    assert list(raw.shape) == meta["shape_draw_chain_parameter"]
    assert len(names) == raw.shape[2]
    assert len(set(names)) == len(names)
    expected = expected_flatnames()
    absent = [key for key in expected if key not in names]
    assert not absent, ("STOP: missing official retained posterior columns", absent[:10])
    index = {label: i for i, label in enumerate(names)}
    assert np.all(np.isfinite(raw[:, :, [index[n] for n in expected]])), \
        "STOP: nonfinite official posterior; archive preserved"
    monitored = {}
    # Joint permuted extraction is needed for same-draw Stan/Python log_lik QA.
    perm = fit.extract(pars=PARAMS, permuted=True)
    for var in PARAMS:
        cols = [name for name in expected
                if name == var or name.startswith(var + "[")]
        vals = raw[:, :, [index[n] for n in cols]]
        perm_vals = np.asarray(perm[var], dtype=np.float64).reshape(-1, len(cols))
        assert perm_vals.shape[0] == (ITER-WARMUP)*CHAIN
        assert np.all(np.isfinite(perm_vals))
        assert np.allclose(np.mean(vals, axis=(0, 1)),
                           np.mean(perm_vals, axis=0), atol=1e-6, rtol=1e-5), \
            ("STOP: posterior permutation/alignment check", var)
        if var in MONITORED:
            by_chain = vals.transpose(1, 0, 2).copy()
            monitored[var] = by_chain[..., 0] if len(cols) == 1 else by_chain
    return raw, names, monitored, perm

def diagnostics(fit, monitored):
    import numpy as np
    import arviz as az
    sampler = fit.get_sampler_params(inc_warmup=False)
    assert len(sampler) == CHAIN
    result = {"by_chain": [], "parameter": {},
              "method": "ArviZ rank Rhat, bulk/tail ESS, PyStan sampler params"}
    for i, item in enumerate(sampler, 1):
        d = np.asarray(item["divergent__"])
        t = np.asarray(item["treedepth__"])
        e = np.asarray(item["energy__"], dtype=float)
        assert len(d) == len(t) == len(e) == ITER-WARMUP
        var = float(np.var(e))
        bfmi = float(np.mean(np.diff(e)**2)/var) if var > 0 else 0.0
        assert math.isfinite(bfmi)
        result["by_chain"].append({
            "chain": i, "divergences": int(np.sum(d)),
            "treedepth_hits": int(np.sum(t >= TREEDEPTH)),
            "max_observed_treedepth": int(np.max(t)), "bfmi": bfmi})
    posterior = az.from_dict(posterior=monitored).posterior
    rh = az.rhat(posterior, method="rank")
    eb = az.ess(posterior, method="bulk")
    et = az.ess(posterior, method="tail")
    for key in monitored:
        rank = np.asarray(rh[key], dtype=float)
        bulk = np.asarray(eb[key], dtype=float)
        tail = np.asarray(et[key], dtype=float)
        assert np.isfinite(rank).all() and np.isfinite(bulk).all() and np.isfinite(tail).all()
        result["parameter"][key] = {
            "max_rank_rhat": float(rank.max()),
            "min_bulk_ess": float(bulk.min()),
            "min_tail_ess": float(tail.min())}
    return result, sampler

def sampler_gate(diag):
    problems = []
    for row in diag["by_chain"]:
        if row["divergences"] != 0:
            problems.append("chain%d:divergences" % row["chain"])
        if row["treedepth_hits"] != 0:
            problems.append("chain%d:treedepth_hits" % row["chain"])
        if row["bfmi"] <= .3:
            problems.append("chain%d:bfmi<=0.3" % row["chain"])
    for name, row in diag["parameter"].items():
        if row["max_rank_rhat"] >= 1.01:
            problems.append(name + ":rank_rhat>=1.01")
        if row["min_bulk_ess"] < 400:
            problems.append(name + ":bulk_ess<400")
        if row["min_tail_ess"] < 400:
            problems.append(name + ":tail_ess<400")
    return ("SAMPLER_QA_PASS" if not problems else "SAMPLER_QA_FAIL_PRESERVED", problems)

def validate_stan_loglik(perm, trials_by_person):
    """Compare official generated person log_lik to an independent Python sum."""
    import numpy as np
    idxs = (0, 300, 1500, 4000, 7999)
    subjects = (1, 9, 22, 60)
    errors = []
    for draw in idxs:
        for subj in subjects:
            j = subj - 1
            theta = tuple(float(perm[k][draw, j])
                          for k in ("phi", "eta", "gam", "tau"))
            manual = stan_equivalent_person_ll(theta, trials_by_person[j])
            stan = float(perm["log_lik"][draw, j])
            assert math.isfinite(manual) and math.isfinite(stan)
            errors.append(abs(manual - stan))
    err = max(errors)
    assert err < 1e-7, "STOP: official Stan/Python likelihood mismatch"
    return {"comparisons": len(errors), "max_absolute_loglik_error": err,
            "validation": "same posterior draws / same observed histories"}

def write_csv_new(path: Path, header: list[str], records: list[list]) -> None:
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(records)

def output_summaries(private, monitored, diag):
    import numpy as np
    posterior_rows = []
    for name in ("phi", "eta", "gam", "tau"):
        data = monitored[name].reshape(-1, N)
        for i in range(N):
            col = data[:, i]
            q = np.quantile(col, [.025, .5, .975])
            posterior_rows.append([name, i+1, float(np.mean(col)),
                                   float(q[0]), float(q[1]), float(q[2])])
    write_csv_new(private / "off_diagonal_posterior_descriptives.csv",
                  ["parameter", "subjID", "posterior_mean", "q025", "median", "q975"],
                  posterior_rows)
    group_rows = []
    for name in ("sigma", "mu_phi", "mu_eta", "mu_gam", "mu_tau"):
        x = np.asarray(monitored[name])
        if x.ndim == 2:
            x = x[..., None]
        for k in range(x.shape[-1]):
            col = x[:, :, k].reshape(-1)
            q = np.quantile(col, [.025, .5, .975])
            group_rows.append([name, k+1, float(np.mean(col)),
                               float(q[0]), float(q[1]), float(q[2])])
    write_csv_new(private / "group_posterior_descriptives.csv",
                  ["parameter", "index", "posterior_mean", "q025", "median", "q975"],
                  group_rows)
    diags = []
    for name, values in diag["parameter"].items():
        diags.append([name, values["max_rank_rhat"],
                      values["min_bulk_ess"], values["min_tail_ess"]])
    write_csv_new(private / "parameter_diagnostics.csv",
                  ["parameter", "max_rank_rhat", "min_bulk_ess", "min_tail_ess"], diags)
    return {"individual_rows": len(posterior_rows), "group_rows": len(group_rows),
            "diagnostic_variable_groups": len(diags)}
