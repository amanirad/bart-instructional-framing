"""Fit the M4 synthetic cohort using the recorded PyStan2 call."""
from pathlib import Path
from importlib.metadata import version
import csv
import json
import numpy as np
from src.fitting.fixed_target import sha256, STAN_SHA
from src.recovery import fixed_target_summary as summary


def fit_replicate(data, model_path, directory, replicate, provenance):
    """Preserve original chain order and derive recovery tables.

    `provenance` must contain the fixed individual truths and generating
    hyperparameters for the selected synthetic cohort. They are not inferred
    from the fitted values.
    """
    import pystan
    if version('pystan')!='2.19.1.1' or sha256(Path(model_path))!=STAN_SHA:
        raise ValueError('Unexpected sampler or M4 source')
    if replicate not in range(1,11):
        raise ValueError('Expected one of the ten recovery replicates')
    seed = 20261115 if replicate == 1 else 20261116+replicate
    directory=Path(directory);directory.mkdir(mode=0o700)
    model=pystan.StanModel(model_code=Path(model_path).read_text(),model_name='bart_fixed_target')
    fit=model.sampling(data=data,chains=4,iter=2000,warmup=1000,thin=1,n_jobs=4,seed=seed,
                       control={'adapt_delta':.95,'max_treedepth':12},refresh=100)
    draws,names,sampled=summary.chains_and_parameters(fit)
    with (directory/'posterior_unpermuted_all_float64.npz').open('xb') as stream:
        np.savez_compressed(stream,draws=draws)
    (directory/'posterior_flatnames.json').write_text(json.dumps(dict(flatnames=names,shape_draw_chain_parameter=list(draws.shape)),indent=2))
    diagnostics=summary.diagnostics(fit,sampled)
    status,problems=summary.qa_gate(diagnostics)
    individual,hyper=summary.compute_recovery(sampled,provenance)
    for name,header,rows in (
        ('individual_posterior_recovery.csv',['subjID','parameter','true','posterior_mean','posterior_median','ci025','ci975','bias','ci_width','true_in_95ci'],individual),
        ('hyperparameter_recovery.csv',['parameter','true','posterior_mean','posterior_median','ci025','ci975','bias','true_in_95ci'],hyper)):
        with (directory/name).open('x',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(header);writer.writerows(rows)
    report=dict(status=status,problems=problems,replicate=replicate,seed=seed,diagnostics=diagnostics)
    (directory/'fit_report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    return report
