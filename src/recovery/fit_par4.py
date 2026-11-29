"""Recover Par4 parameters using the original official-wrapper configuration."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from src.fitting.par4 import verify_installed_model
from src.recovery.par4_summary import summarize
from src.recovery.par4_simulator import likelihood_stan_equivalent


def fit_replicate(datafile, truthfile, fullfile, directory, replicate):
    """Fit the 30-balloon recovery input; retain joint permuted draws.

    The third replicate used random initialization after variational
    initialization failed. The remaining nine use variational initialization.
    No sampler seed was established for these original calls.
    """
    verify_installed_model()
    from hbayesdm.models import bart_par4
    if replicate not in range(1,11):
        raise ValueError('Expected one of the ten recovery replicates')
    directory = Path(directory)
    directory.mkdir(mode=0o700)
    settings = dict(niter=4000, nwarmup=2000, nchain=4, ncore=4, nthin=1,
                    inits='random' if replicate == 3 else 'vb', ind_pars='mean',
                    model_regressor=False, vb=False, inc_postpred=False,
                    adapt_delta=.95, stepsize=1, max_treedepth=10)
    result = bart_par4(data=str(datafile), **settings)
    fit = getattr(result,'fit',None)
    if fit is None:
        fit = getattr(result,'_TaskModel__fit',None)
    if fit is None:
        raise RuntimeError('Official PyStan fit unavailable')
    sampler = fit.get_sampler_params(inc_warmup=False)
    assert len(sampler)==4
    divergences = [int(np.sum(s['divergent__'])) for s in sampler]
    depths = [int(np.sum(s['treedepth__']>=10)) for s in sampler]
    bfmi = [float(np.mean(np.diff(s['energy__'])**2)/np.var(s['energy__']))
            if np.var(s['energy__'])>0 else float('nan') for s in sampler]
    parameters = ['phi','eta','gam','tau']
    table = fit.summary(pars=parameters+['mu_phi','mu_eta','mu_gam','mu_tau','sigma'])
    diagnostics = pd.DataFrame(np.asarray(table['summary']),columns=table['summary_colnames'])
    diagnostics.insert(0,'parameter',table['summary_rownames'])
    diagnostics.to_csv(directory/'parameter_diagnostics.csv',index=False)
    posterior = fit.extract(pars=parameters+['log_lik'],permuted=True)
    for par in parameters:
        assert posterior[par].shape == (8000,60)
    with (directory/'individual_posterior_draws.npz').open('xb') as stream:
        np.savez_compressed(stream,**{p:posterior[p] for p in parameters})
    # Check generated log_lik against the same draw and observed history.
    full = pd.read_csv(fullfile)
    errors=[]
    for draw in (0,300,1500,4000,7999):
        for sid in (1,9,22,60):
            rows=full.loc[(full.subjID==sid)&(full.trial_index<=30)].sort_values('trial_index')
            rec=list(rows[['trial_index','pumps','explosion','burst_threshold']].itertuples(index=False,name=None))
            assert len(rec)==30
            theta=tuple(float(posterior[p][draw,sid-1]) for p in parameters)
            errors.append(abs(likelihood_stan_equivalent(theta,rec)-posterior['log_lik'][draw,sid-1]))
    assert max(errors)<1e-7
    individual, summary=summarize(posterior,pd.read_csv(truthfile))
    individual.to_csv(directory/'individual_recovery.csv',index=False)
    summary.to_csv(directory/'recovery_summary.csv',index=False)
    screen = (diagnostics['Rhat'].notna().all() and diagnostics['n_eff'].notna().all()
              and diagnostics['Rhat'].max()<1.01 and diagnostics['n_eff'].min()>=400
              and sum(divergences)==0 and sum(depths)==0 and np.all(np.asarray(bfmi)>=.3))
    report=dict(settings=settings,screen_pass=bool(screen),divergences=divergences,
                treedepth_hits=depths,bfmi=bfmi,max_stan_python_loglik_error=float(max(errors)))
    with (directory/'recovery_report.json').open('x') as stream:
        json.dump(report,stream,indent=2)
    return report
