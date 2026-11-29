"""Full-session Par4 posterior predictive checks for the two instruction conditions.

The simulation uses the same joint participant draw for each generated session.
We sample independent discrete-uniform thresholds as in the original analysis.
The observed-history calibration is calculated separately and does not draw
new thresholds. All simulated participant-level trajectories stay in the
caller-designated output location.
"""
import numpy as np
from .policy import (SEED, N_DRAWS, N_PEOPLE, N_BALLOONS, REPLICATES, CONDITIONS, PARAMS,
                     METRICS, DIFF_METRICS, PUMP_BANDS, simulate_session,
                     aggregate_metrics, exposure_by_band, predictive_summary,
                     conditional_action_calibration)


def run_ppc(observed, posteriors):
    """Return the original five predictive summary tables and simulated arrays."""
    if set(observed) != set(CONDITIONS) or set(posteriors) != set(CONDITIONS):
        raise ValueError('Both condition-specific observations and posteriors are required')
    for cond in CONDITIONS:
        if any(np.asarray(observed[cond][key]).shape != (N_PEOPLE,N_BALLOONS)
               for key in ('pumps','burst')):
            raise ValueError('Unexpected observed session dimensions')
        if any(np.asarray(posteriors[cond][key]).shape != (N_DRAWS,N_PEOPLE)
               or not np.isfinite(posteriors[cond][key]).all() for key in PARAMS):
            raise ValueError('Require the original permuted Full30 posterior arrays')
    rng=np.random.default_rng(SEED)
    draw_indices=rng.integers(0,N_DRAWS,size=(2,REPLICATES),dtype=np.int16)
    sim_pumps=np.empty((2,REPLICATES,N_PEOPLE,N_BALLOONS),dtype=np.uint8)
    sim_bursts=np.empty_like(sim_pumps)
    sim_thresholds=np.empty_like(sim_pumps)
    simulated={cond:{key:np.empty(REPLICATES,dtype=np.float64) for key in METRICS}
               for cond in CONDITIONS}
    by_balloon={cond:np.empty((REPLICATES,N_BALLOONS,2),dtype=np.float64)
                for cond in CONDITIONS}
    by_band={cond:np.full((REPLICATES,len(PUMP_BANDS)),np.nan,dtype=np.float64)
             for cond in CONDITIONS}
    for ci,cond in enumerate(CONDITIONS):
        for r in range(REPLICATES):
            draw=int(draw_indices[ci,r])
            params={p:posteriors[cond][p][draw,:] for p in PARAMS}
            pumps,burst,thresholds=simulate_session(params,rng)
            sim_pumps[ci,r],sim_bursts[ci,r],sim_thresholds[ci,r]=pumps,burst,thresholds
            summary=aggregate_metrics(pumps,burst)
            for metric in METRICS:
                simulated[cond][metric][r]=summary[metric]
            by_balloon[cond][r,:,0]=pumps.mean(axis=0)
            by_balloon[cond][r,:,1]=burst.mean(axis=0)
            for band_index,entry in enumerate(exposure_by_band(pumps,burst)):
                if entry['continuation_fraction'] is not None:
                    by_band[cond][r,band_index]=entry['continuation_fraction']
    report={"metrics":{},"condition_differences":{},"policy_calibration":[]}
    for cond in CONDITIONS:
        obs=aggregate_metrics(observed[cond]['pumps'],observed[cond]['burst'])
        report['metrics'][cond]={metric:predictive_summary(simulated[cond][metric],obs[metric])
                                 for metric in METRICS}
    obs_a=aggregate_metrics(observed['A']['pumps'],observed['A']['burst'])
    obs_b=aggregate_metrics(observed['B']['pumps'],observed['B']['burst'])
    for metric in DIFF_METRICS:
        difference=simulated['A'][metric]-simulated['B'][metric]
        report['condition_differences'][metric]=predictive_summary(
            difference,obs_a[metric]-obs_b[metric])

    # Full-distribution checks on the exact stopping/continuation opportunities.
    band_rows=[]
    for cond in CONDITIONS:
        observed_bands=exposure_by_band(observed[cond]['pumps'],observed[cond]['burst'])
        for k,band in enumerate(observed_bands):
            v=by_band[cond][:,k]
            valid=v[np.isfinite(v)]
            row={**band,'condition':cond,'replicates_with_exposure':int(valid.size)}
            if valid.size>=int(.95*REPLICATES) and band['opportunities']>0:
                row.update({'replication_mean_continue':float(np.mean(valid)),
                            'replication_q025':float(np.quantile(valid,.025)),
                            'replication_q975':float(np.quantile(valid,.975))})
            else:
                row.update({'replication_mean_continue':None,'replication_q025':None,
                            'replication_q975':None})
            band_rows.append(row)
    report['policy_calibration']=conditional_action_calibration(observed,posteriors,draw_indices)

    trajectories=[]
    for cond in CONDITIONS:
        for t in range(N_BALLOONS):
            for feature,kind in (('mean_pumps','pumps'),('burst_fraction','burst')):
                values=by_balloon[cond][:,t,0 if kind=='pumps' else 1]
                observed_value=float(np.mean(observed[cond][kind][:,t]))
                trajectories.append({'condition':cond,'balloon':t+1,'metric':feature,
                                     **predictive_summary(values,observed_value)})
    return ({'ppc_condition_metrics': [dict(condition=c,metric=m,**report['metrics'][c][m])
                                        for c in CONDITIONS for m in METRICS],
             'ppc_condition_differences': [dict(metric=m,**report['condition_differences'][m])
                                           for m in DIFF_METRICS],
             'ppc_balloon_trajectories': trajectories,
             'ppc_stop_continue_bands': band_rows,
             'ppc_observed_history_calibration': report['policy_calibration']},
            dict(pumps=sim_pumps, burst=sim_bursts, thresholds=sim_thresholds, draw_indices=draw_indices))
