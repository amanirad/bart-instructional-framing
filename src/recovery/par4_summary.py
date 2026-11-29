"""Summarize the 30-balloon Par4 recovery posterior against fixed truths.

The correlation, bias, RMSE, regression and interval coverage are computed
across the same 60 generating vectors in each replicate.
"""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def summarize(posterior, truth):
    """Return individual estimates and parameter-wise recovery metrics."""
    truth = truth.sort_values('subjID')
    assert truth.subjID.tolist() == list(range(1, 61))
    # Individual parameter recovery
    recovery = []
    individual = pd.DataFrame({"subjID": range(1, 61)})

    for par in ('phi', 'eta', 'gam', 'tau'):
        samples = posterior[par]
        estimated = samples.mean(axis=0)
        ci = np.quantile(samples, [0.025, 0.975], axis=0)
        actual = truth[par].to_numpy(dtype=float)

        for j in range(60):
            individual.loc[j, f"{par}_true"] = actual[j]
            individual.loc[j, f"{par}_estimate"] = estimated[j]
            individual.loc[j, f"{par}_lower95"] = ci[0, j]
            individual.loc[j, f"{par}_upper95"] = ci[1, j]

        r = float(pearsonr(actual, estimated)[0])
        rho = float(spearmanr(actual, estimated)[0])
        slope, intercept = np.polyfit(actual, estimated, 1)

        error = estimated - actual
        rmse = float(np.sqrt(np.mean(error**2)))
        bias = float(np.mean(error))
        mae = float(np.mean(np.abs(error)))
        coverage = float(
            np.mean((actual >= ci[0]) & (actual <= ci[1]))
        )
        denominator = float(np.sum((actual-actual.mean())**2))
        predictive_r2 = float(
            1 - np.sum(error**2)/denominator
        )

        recovery.append({
            "parameter": par,
            "pearson_r": r,
            "spearman_rho": rho,
            "regression_slope": float(slope),
            "regression_intercept": float(intercept),
            "bias": bias,
            "mae": mae,
            "rmse": rmse,
            "predictive_R2": predictive_r2,
            "credible_interval_coverage95": coverage
        })


    return individual, pd.DataFrame(recovery)
