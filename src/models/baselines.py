"""Individual constant and pump-index continuation policies.

The index-based model uses a fixed normal prior for MAP estimation.
Bursts contribute continuation decisions but no voluntary terminal stop.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit, logit

def decision_counts(df):
    pumps = df["pumps"].to_numpy(dtype=int)
    bursts = df["explosion"].to_numpy(dtype=int)

    assert len(df) > 0
    assert np.all(pumps >= 0)
    assert np.isin(bursts, [0, 1]).all()

    max_l = int(np.max(pumps + 1 - bursts))
    successes = np.zeros(max_l, dtype=float)
    stops = np.zeros(max_l, dtype=float)

    for p, burst in zip(pumps, bursts):
        successes[:p] += 1
        if burst == 0:
            stops[p] += 1

    assert int(successes.sum()) == int(pumps.sum())
    assert int(stops.sum()) == int(np.sum(bursts == 0))

    return successes, stops


def random_loglik(s, f):
    return float(-(s.sum() + f.sum()) * np.log(2))


def constant_probability(s, f):
    # Jeffreys Beta(0.5, 0.5) prior.
    # Posterior predictive mean after training.
    return float((s.sum() + 0.5) /
                 (s.sum() + f.sum() + 1))


def constant_loglik(p, s, f):
    return float(
        s.sum() * np.log(p)
        + f.sum() * np.log1p(-p)
    )


def logistic_loglik(theta, s, f):
    x = (np.arange(len(s), dtype=float) + 1 - 25) / 25
    z = theta[0] + theta[1] * x
    return float(
        np.sum(s * log_expit(z) + f * log_expit(-z))
    )


def fit_logistic(s, f):
    # MAP with independently fixed N(0, 3^2) priors.
    # This prevents infinite estimates under separation.
    p = constant_probability(s, f)
    initial = np.array([logit(p), -0.5])

    x = (np.arange(len(s), dtype=float) + 1 - 25) / 25

    def objective(theta):
        z = theta[0] + theta[1] * x
        n = s + f

        ll = np.sum(
            s * log_expit(z) + f * log_expit(-z)
        )
        penalty = np.sum(theta ** 2) / 18

        error = n * expit(z) - s
        gradient = np.array([
            np.sum(error),
            np.sum(error * x)
        ]) + theta / 9

        return -ll + penalty, gradient

    result = minimize(
        objective,
        initial,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 500, "ftol": 1e-11}
    )

    assert result.success, result.message
    assert np.isfinite(result.x).all()

    return result.x


def score_test(theta, p, df):
    s, f = decision_counts(df)

    return {
        "random": random_loglik(s, f),
        "constant": constant_loglik(p, s, f),
        "logistic": logistic_loglik(theta, s, f),
        "pump_decisions": int(s.sum()),
        "stop_decisions": int(f.sum())
    }
