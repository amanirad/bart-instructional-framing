"""Aggregate archived recovery estimates without rerunning any fit."""
import numpy as np
import pandas as pd

PARAMETERS = ("phi", "eta", "gam", "tau")


METRICS = (
    "pearson_r", "spearman_rho", "regression_slope",
    "regression_intercept", "bias", "mae", "rmse", "predictive_R2",
    "credible_interval_coverage95",
)


EXPECTED_MEAN_R = dict(phi=0.4962042, eta=0.6549089, gam=0.8083944, tau=0.8260052)


NESTED_N = (10, 15, 20, 30, 40, 60, 100, 150, 200)


def diagnostics_ok(report):
    try:
        return (
            report["status"] == "DIAGNOSTICS_PASS"
            and float(report["max_rhat"]) < 1.01
            and float(report["min_ess"]) >= 400
            and sum(report["divergences"]) == 0
            and sum(report["treedepth_hits"]) == 0
            and min(report["bfmi"]) >= 0.3
            and float(report["max_stan_python_loglik_error"]) < 1e-7
        )
    except (KeyError, TypeError, ValueError):
        return False


def aggregate(per_rep):
    """Original ten-replication summary of all nine recovery metrics."""
    assert len(per_rep)==40 and not per_rep.duplicated(['replication','parameter']).any()
    agg_rows = []
    for par in PARAMETERS:
        d = per_rep.loc[per_rep.parameter == par]
        assert set(d.replication)==set(range(1,11))
        for metric in METRICS:
            values = d[metric].to_numpy(dtype=float)
            agg_rows.append({'parameter':par,'metric':metric,'mean':values.mean(),
                'sd_between_replicates':values.std(ddof=1),'median':np.median(values),
                'min':values.min(),'max':values.max(),'n_replicates':len(values)})
        assert abs(d.pearson_r.mean()-EXPECTED_MEAN_R[par])<1e-5
    return pd.DataFrame(agg_rows)


def nested_summary(table):
    """Retain the final exploratory audit, including the failed n=60 point.

    The 60-balloon values originate in a terminal audit at four-decimal
    precision; an original complete report is absent. No missing estimates
    or diagnostic outcomes are imputed.
    """
    assert table.n_balloons.tolist()==list(NESTED_N)
    assert table.loc[~table.all_diagnostics_pass,'n_balloons'].tolist()==[15,60,100,150,200]
    assert not bool(table.loc[table.n_balloons==60,'report_exists'].iloc[0])
    return table.copy()
