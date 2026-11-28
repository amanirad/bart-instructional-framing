"""Independent four-parameter BART decision likelihood.

Raw outcome:
    0 = burst
    1 = voluntary cashout

Pumps include the burst-producing attempt.
History resets for each participant and condition.

This is a conditional choice likelihood, not a full
generative likelihood for the balloon environment.
"""

import numpy as np
from scipy.special import log_expit


def belief_and_target(phi, eta, gamma, successes, attempts):

    if not (0.0 < phi < 1.0 and eta >= 0 and gamma > 0):
        raise ValueError("Invalid cognitive parameters")

    if not (0 <= successes <= attempts):
        raise ValueError("Inconsistent history")

    log_survival = (
        np.log(phi + eta * successes)
        - np.log1p(eta * attempts)
    )

    if not (np.isfinite(log_survival) and log_survival < 0):
        raise FloatingPointError("Invalid survival belief")

    burst_probability = -np.expm1(log_survival)
    target = -gamma / log_survival

    return float(burst_probability), float(target)


def trial_ll(pumps, burst, target, tau):

    if (
        int(pumps) != pumps
        or pumps < 0
        or burst not in (0, 1)
    ):
        raise ValueError("Invalid trial")

    if not (
        np.isfinite(target)
        and target > 0
        and np.isfinite(tau)
        and tau > 0
    ):
        raise ValueError("Invalid target or tau")

    pumps = int(pumps)
    burst = int(burst)

    if burst == 1 and pumps == 0:
        raise ValueError(
            "Burst requires a pump attempt"
        )

    levels = np.arange(1, pumps + 1, dtype=float)

    log_probability = float(
        np.sum(
            log_expit(tau * (target - levels))
        )
    )

    if burst == 0:
        stop_level = pumps + 1
        log_probability += float(
            log_expit(
                -tau * (target - stop_level)
            )
        )

    return log_probability


def session_ll(trials, phi, eta, gamma, tau):

    successes = 0
    attempts = 0

    total = 0.0
    per_trial = []

    for pumps, raw_outcome in trials:

        if raw_outcome not in (0, 1):
            raise ValueError("Unknown outcome")

        burst = int(raw_outcome == 0)

        _, target = belief_and_target(
            phi, eta, gamma, successes, attempts
        )

        value = trial_ll(
            int(pumps), burst, target, tau
        )

        per_trial.append(value)
        total += value

        successes += int(pumps) - burst
        attempts += int(pumps)

    return float(total), np.asarray(per_trial)
