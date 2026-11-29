"""Fit the official hBayesDM Par4 model and preserve posterior chain identity.

The same fitting and extraction procedure was used for the full sessions and
first-20-balloon training blocks. Only the recorded sampling settings and
NumPy initialization seed differ. We save the sampler fields and the original
unpermuted draw tensor before obtaining parameter summaries. PyStan 2 returns
an ndarray only when `pars` is omitted from an unpermuted extraction.
"""
import csv
import hashlib
import json
import math
import re
import time
from pathlib import Path
from importlib.metadata import version


def verify_installed_model():
    """Check the package version and the actual files used by the study."""
    import hbayesdm
    if version('hbayesdm') != '1.1.1' or version('pystan') != '2.19.1.1':
        raise RuntimeError('Require hBayesDM 1.1.1 and PyStan 2.19.1.1')
    root = Path(hbayesdm.__file__).resolve().parent
    files = {
        'common/stan_files/bart_par4.stan': 'c1c0e08474d04cdf6e939034322361fe657f1f7a0c2c60d21e7836a1feecb447',
        'models/_bart_par4.py': '20daa3c7279b3e83f8e3c8d072da0a3327af4bd69a026322414949e62102c7c7',
        'preprocess_funcs.py': 'e2a96dce4782bf8e62845d1bd2997f70f64b2d96118cef55b1449f1fe5cabd91',
    }
    for path, expected in files.items():
        if sha(root / path) != expected:
            raise RuntimeError(f'Installed package file differs from the study: {path}')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def json_new(path, obj):
    with path.open('x', encoding='utf-8') as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        fh.write('\n')


def float_or_none(x):
    z = float(x)
    return z if math.isfinite(z) else None


def fit_one(cond, datafile, directory, FIT_SETTINGS, numpy_seed):
    import numpy as np
    from hbayesdm.models import bart_par4
    verify_installed_model()
    directory.mkdir(mode=0o700)
    np.random.seed(numpy_seed)
    # np.random.seed seeds NumPy but does NOT guarantee deterministic PyStan
    # chain RNGs with the public hBayesDM 1.1.1 wrapper.
    started = time.time()
    result = bart_par4(data=str(datafile), **FIT_SETTINGS)
    elapsed = time.time() - started
    fit = getattr(result, 'fit', None)
    if fit is None:
        fit = getattr(result, '_TaskModel__fit', None)
    if fit is None or not hasattr(fit, 'get_sampler_params'):
        raise RuntimeError('Official wrapper fit object unavailable; no silent fallback')
    # CRITICAL: persist original per-chain samples before summary statistics.
    # PyStan 2.19: permuted=False returns an ndarray ONLY when pars=None.
    # With pars=selected the returned object is an OrderedDict, not an ndarray.
    sampler = fit.get_sampler_params(inc_warmup=False)
    if len(sampler) != FIT_SETTINGS['nchain']:
        raise RuntimeError('Expected exactly four sampler chains')
    sampler_arrays = {}
    for chain_idx, chain_fields in enumerate(sampler, start=1):
        for field_name, value in chain_fields.items():
            arr = np.asarray(value)
            if arr.dtype.kind not in 'biuf':
                raise RuntimeError('Unexpected nonnumeric sampler field')
            sampler_arrays['chain%02d__%s' % (chain_idx, field_name)] = arr
    with (directory / 'sampler_draws_by_chain.npz').open('xb') as fh:
        np.savez_compressed(fh, **sampler_arrays)

    full_names = [str(x) for x in fit.sim.get('fnames_oi', [])]
    raw = fit.extract(permuted=False, inc_warmup=False)  # NO pars argument
    if not isinstance(raw, np.ndarray):
        raise RuntimeError('Unexpected PyStan nonpermuted extraction type: ' + type(raw).__name__)
    chain_draws = np.asarray(raw, dtype=float)
    expected_iterations = FIT_SETTINGS['niter'] - FIT_SETTINGS['nwarmup']
    if (chain_draws.ndim != 3
            or chain_draws.shape[0] != expected_iterations
            or chain_draws.shape[1] != FIT_SETTINGS['nchain']
            or chain_draws.shape[2] != len(full_names)):
        raise RuntimeError('PyStan chain draws and fnames_oi dimensions do not align')
    # Write chain evidence first, even if subsequent convergence checks fail.
    with (directory / 'posterior_chain_draws.npz').open('xb') as fh:
        np.savez_compressed(
            fh, draws=chain_draws,
            stan_full_names=np.asarray(full_names, dtype='U'),
            axis_description=np.asarray(
                ['postwarmup_iteration', 'chain', 'scalar_parameter'], dtype='U'))
    if not np.isfinite(chain_draws).all():
        raise RuntimeError('Nonfinite chain values: raw chain archive retained for diagnosis')

    divergences = [int(np.sum(s['divergent__'])) for s in sampler]
    treedepth = [int(np.sum(s['treedepth__'] >= FIT_SETTINGS['max_treedepth'])) for s in sampler]
    bfmi = []
    for sampled in sampler:
        e = np.asarray(sampled['energy__'], dtype=float)
        v = float(np.var(e))
        bfmi.append(float(np.mean(np.diff(e)**2) / v) if v > 0 else None)
    available = set(fit.sim['pars_oi'])
    desired = ['mu_phi', 'mu_eta', 'mu_gam', 'mu_tau', 'sigma',
               'phi', 'eta', 'gam', 'tau']
    selected = [v for v in desired if v in available]
    if len(selected) < 5 or not all(p in selected for p in ('phi', 'eta', 'gam', 'tau')):
        raise RuntimeError('Official expected individual parameters are absent')
    summary = fit.summary(pars=selected)
    cols = list(summary['summary_colnames'])
    names = list(summary['summary_rownames'])
    values = np.asarray(summary['summary'])
    for required in ('mean', 'sd', 'Rhat', 'n_eff'):
        if required not in cols:
            raise RuntimeError('Missing diagnostic column ' + required)
    diagnostics = []
    if len(names) != len(values):
        raise RuntimeError('Stan summary parameter axis mismatch')
    for name, v in zip(names, values):
        diagnostics.append({'parameter': str(name),
                            'mean': float_or_none(v[cols.index('mean')]),
                            'sd': float_or_none(v[cols.index('sd')]),
                            'rhat': float_or_none(v[cols.index('Rhat')]),
                            'ess': float_or_none(v[cols.index('n_eff')])})
    if len(diagnostics) != 248:
        raise RuntimeError('Unexpected number of individual+group parameter diagnostics')
    # Both the sampler and unpermuted chain archives have already been saved.
    posterior = fit.extract(pars=selected, permuted=True)
    for diagnostic in diagnostics:
        label = diagnostic['parameter']
        match = re.fullmatch(r'([A-Za-z][A-Za-z0-9_]*)(?:\[(\d+)\])?', label)
        if match is None or match.group(1) not in posterior:
            raise RuntimeError('Cannot map Stan summary row to posterior draws: ' + label)
        values = np.asarray(posterior[match.group(1)], dtype=float)
        if match.group(2) is not None:
            index = int(match.group(2)) - 1
            if values.ndim != 2 or not (0 <= index < values.shape[1]):
                raise RuntimeError('Unexpected individual posterior shape: ' + label)
            values = values[:, index]
        if values.ndim != 1 or not np.isfinite(values).all():
            raise RuntimeError('Missing/nonfinite posterior samples for ' + label)
        q025, median, q975 = np.quantile(values, [0.025, 0.5, 0.975])
        diagnostic['median'] = float(median)
        diagnostic['q025'] = float(q025)
        diagnostic['q975'] = float(q975)
    with (directory / 'parameter_diagnostics.csv').open('x', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=['parameter', 'mean', 'sd', 'median',
                                           'q025', 'q975', 'rhat', 'ess'])
        w.writeheader(); w.writerows(diagnostics)
    with (directory / 'posterior_draws.npz').open('xb') as fh:
        np.savez_compressed(fh, **{name: np.asarray(arr) for name, arr in posterior.items()})
    rhats = [d['rhat'] for d in diagnostics]
    ess = [d['ess'] for d in diagnostics]
    diag_pass = (all(x is not None and x < 1.01 for x in rhats)
                 and all(x is not None and x >= 400 for x in ess)
                 and all(x is not None and x > 0.3 for x in bfmi)
                 and sum(divergences) == 0 and sum(treedepth) == 0)
    seed_actual = None
    if hasattr(fit, 'get_seed'):
        try:
            raw_seed = fit.get_seed()
            if raw_seed is not None:
                seed_actual = int(raw_seed)
        except (TypeError, ValueError, RuntimeError):
            seed_actual = None
    report = {'condition': cond, 'fit_status': 'FIT_REQUIRES_DIAGNOSTIC_REVIEW',
              'fit_elapsed_seconds': elapsed, 'model': 'official hBayesDM 1.1.1 bart_par4',
              'model_and_priors_modified': False,
              'input_csv_sha256': sha(datafile), 'fit_settings': FIT_SETTINGS,
              'seed_attempt_numpy': numpy_seed,
              'pystan_reported_sampler_seed': seed_actual,
              'seed_control_limitation': 'Public hBayesDM 1.1.1 wrapper does not expose per-chain sampler seed: full deterministic replay NOT established',
              'diagnostics': {'rhat_max': max(x for x in rhats if x is not None),
                              'ess_min': min(x for x in ess if x is not None),
                              'bfmi_by_chain': bfmi,
                              'divergences_by_chain': divergences,
                              'treedepth_hits_by_chain': treedepth,
                              'screen_pass': diag_pass,
                              'screen_thresholds': {'rhat_lt': 1.01, 'ess_gte': 400,
                                                    'bfmi_gt': 0.3, 'divergences': 0,
                                                    'treedepth_hits': 0}},
              'posterior_adequacy': 'NOT_ASSESSED_BY_CONVERGENCE_SCREEN',
              'chain_archive': {'unpermuted_postwarmup_shape': list(chain_draws.shape),
                                'stan_fnames_stored': len(full_names),
                                'axis_mapping_to_names': 'REQUIRES_POSTFIT_QA',
                                'sampler_fields_archived': len(sampler_arrays)},
              'fit_vs_baselines': 'NOT_ASSESSED',
              'posterior_predictive_check': 'NOT_RUN'}
    json_new(directory / 'fit_report.json', report)
    return report
