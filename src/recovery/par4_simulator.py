"""Sequential Par4 simulator used in the recovery studies.

Each simulated threshold is the first pump attempt that bursts the balloon.
A burst contributes a continue decision but no voluntary stop. The simulator
updates the cumulative history after the end of each balloon.
"""
import math
import numpy as np
from scipy.special import expit, log_expit

CAP = 128


def omega_from_history(phi, eta, gam, n_success, n_pumps):
    assert 0 < phi < 1
    assert eta > 0 and gam > 0
    assert 0 <= n_success <= n_pumps

    perceived_burst = (
        (1.0 - phi) + eta * (n_pumps - n_success)
    ) / (1.0 + eta * n_pumps)

    assert 0 < perceived_burst < 1

    return -gam / math.log1p(-perceived_burst)


def simulate_subject(rng, parameters, n_trials, cap=CAP):
    phi, eta, gam, tau = parameters
    assert tau > 0 and n_trials >= 1

    n_success = 0
    n_pumps = 0
    records = []
    online_loglik = 0.0

    for trial in range(1, n_trials + 1):
        # Classical BART: independently draw burst threshold.
        threshold = int(rng.integers(1, cap + 1))

        omega = omega_from_history(
            phi, eta, gam, n_success, n_pumps
        )

        for level in range(1, cap + 1):
            x = tau * (omega - level)
            probability_pump = expit(x)

            if rng.random() >= probability_pump:
                online_loglik += float(log_expit(-x))
                pumps = level - 1
                explosion = 0
                break

            online_loglik += float(log_expit(x))

            if level == threshold:
                pumps = level
                explosion = 1
                break
        else:
            raise AssertionError("Balloon did not terminate")

        if explosion:
            assert pumps == threshold
        else:
            assert pumps < threshold

        n_success += pumps - explosion
        n_pumps += pumps

        records.append(
            (trial, pumps, explosion, threshold)
        )

    return records, online_loglik


def likelihood_stan_equivalent(parameters, records):
    phi, eta, gam, tau = parameters
    n_success = 0
    n_pumps = 0
    ll = 0.0

    for trial, pumps, explosion, threshold in records:
        omega = omega_from_history(
            phi, eta, gam, n_success, n_pumps
        )

        for level in range(1, pumps + 1):
            x = tau * (omega - level)
            ll += float(log_expit(x))

        if explosion == 0:
            x = tau * (omega - (pumps + 1))
            ll += float(log_expit(-x))

        n_success += pumps - explosion
        n_pumps += pumps

    return ll


def likelihood_independent(parameters, records):
    phi, eta, gam, tau = parameters
    n_success = 0
    n_pumps = 0
    ll = 0.0

    for trial, pumps, explosion, threshold in records:
        survival = (
            phi + eta * n_success
        ) / (1 + eta * n_pumps)

        omega = -gam / math.log(survival)

        for level in range(
            1, pumps + 2 - explosion
        ):
            decision = int(level <= pumps)
            x = tau * (omega - level)
            # Numerically stable independent logistic log likelihood.
            if decision:
                ll -= float(np.logaddexp(0.0, -x))
            else:
                ll -= float(np.logaddexp(0.0, x))

        n_success += pumps - explosion
        n_pumps += pumps

    return ll
