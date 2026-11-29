"""Synthetic data generator for the no-learning BART policy (JRU reduced M4).

This module models *voluntary choices* and a separately sampled exogenous
burst threshold. The Uniform{1,...,128} threshold is a documented SYNTHETIC
assumption; it has not been confirmed against the historical experiment.
"""
from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from typing import Iterable

CAP = 128
SEED_ROOT = 20261114
N_SUBJECTS = 60
N_BALLOONS = 30

# Pinned to the existing M4 Stan implementation, not tuned to observations.
PRIOR_MU_W = 0.6204743941273715
PRIOR_SD_MU_W = 1.6309947432718657
PRIOR_SD_SIGMA_W = 0.3658691102245467
PRIOR_MU_T = 0.0
PRIOR_SD_MU_T = 1.0
PRIOR_SD_SIGMA_T = 0.2


@dataclass(frozen=True)
class Truth:
    subject_id: int
    omega0: float
    tau: float
    scenario: str

    def validate(self) -> None:
        if self.subject_id < 1 or not math.isfinite(self.omega0) or not math.isfinite(self.tau):
            raise ValueError("Invalid subject ID or nonfinite parameter")
        if self.omega0 <= 0 or self.tau <= 0:
            raise ValueError("omega0 and tau must be positive")


@dataclass(frozen=True)
class Episode:
    subject_id: int
    balloon_index: int
    pumps: int
    explosion: int
    threshold: int
    log_likelihood: float


def deterministic_seed(*parts: object) -> int:
    """Derive independent reproducible 64-bit streams; no Python hash salt."""
    msg = '|'.join(str(p) for p in parts).encode('utf-8')
    return int.from_bytes(hashlib.sha256(msg).digest()[:8], 'big')


def log_continue(x: float) -> float:
    """log(sigmoid(x)) stable at large positive and negative logits."""
    if x >= 0:
        return -math.log1p(math.exp(-x))
    return x - math.log1p(math.exp(x))


def log_stop(x: float) -> float:
    """log(1-sigmoid(x)) stable at large positive and negative logits."""
    return log_continue(-x)


def logistic(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def reference_choice_loglik(omega0: float, tau: float, pumps: int, explosion: int) -> float:
    """Independent softplus-based choice likelihood, conditional on burst censoring.

    Excludes exogenous threshold probability because this is the conditional
    choice likelihood used for M3/M4 comparisons. A voluntarily stopped balloon
    contributes one final stop decision at level pumps+1. A burst does not.
    """
    if not (math.isfinite(omega0) and omega0 > 0 and math.isfinite(tau) and tau > 0):
        raise ValueError("Invalid truth parameters")
    if not (0 <= pumps <= CAP and explosion in (0, 1)):
        raise ValueError("Invalid episode outcome")
    if explosion and pumps == 0:
        raise ValueError("Burst before any attempted pump")
    if not explosion and pumps == CAP:
        raise ValueError("Voluntary stop after the cap is not possible in this environment")

    def softplus(z: float) -> float:
        return max(0.0, z) + math.log1p(math.exp(-abs(z)))

    ll = 0.0
    for level in range(1, pumps + 1):
        ll -= softplus(-tau * (omega0 - level))
    if not explosion:
        ll -= softplus(tau * (omega0 - (pumps + 1)))
    return ll


def generated_choice_loglik(omega0: float, tau: float, pumps: int, explosion: int) -> float:
    ll = sum(log_continue(tau * (omega0 - level)) for level in range(1, pumps + 1))
    if explosion == 0:
        ll += log_stop(tau * (omega0 - (pumps + 1)))
    return ll


def simulate_balloon(subject: Truth, balloon_index: int, decision_rng: random.Random,
                     threshold_rng: random.Random, cap: int = CAP) -> Episode:
    subject.validate()
    if not (1 <= cap <= CAP) or balloon_index < 1:
        raise ValueError("Invalid cap or balloon index")
    threshold = threshold_rng.randint(1, cap)
    ll = 0.0
    for level in range(1, cap + 1):
        x = subject.tau * (subject.omega0 - level)
        if decision_rng.random() >= logistic(x):
            ll += log_stop(x)
            pumps = level - 1
            explosion = 0
            break
        ll += log_continue(x)
        if level == threshold:
            pumps = level
            explosion = 1
            break
    else:
        raise AssertionError("Episode lacked terminal event")
    if explosion:
        assert pumps == threshold
    else:
        assert pumps < threshold
    assert abs(ll - reference_choice_loglik(subject.omega0, subject.tau, pumps, explosion)) < 1e-10
    return Episode(subject.subject_id, balloon_index, pumps, explosion, threshold, ll)


def make_prior_truths(seed_root: int = SEED_ROOT) -> tuple[list[Truth], dict[str, float | int]]:
    """ONE independent 60-person cohort from the pinned hierarchical M4 prior.

    This is a deterministic Python-stdlib draw from the distribution specified
    by the Stan hyperpriors. It is not claimed to reproduce historical NumPy
    stream outputs or to match the M3 induced prior exactly.
    """
    gr = random.Random(deterministic_seed(seed_root, 'prior', 'group'))
    mu_w = gr.gauss(PRIOR_MU_W, PRIOR_SD_MU_W)
    sig_w = abs(gr.gauss(0.0, PRIOR_SD_SIGMA_W))
    mu_t = gr.gauss(PRIOR_MU_T, PRIOR_SD_MU_T)
    sig_t = abs(gr.gauss(0.0, PRIOR_SD_SIGMA_T))
    truths = []
    for sid in range(1, N_SUBJECTS + 1):
        pr = random.Random(deterministic_seed(seed_root, 'prior', 'participant', sid))
        zw = pr.gauss(0, 1)
        zt = pr.gauss(0, 1)
        truth = Truth(sid, math.exp(mu_w + sig_w * zw), math.exp(mu_t + sig_t * zt), 'prior_consistent')
        truth.validate()
        truths.append(truth)
    hyper = {'mu_log_omega': mu_w, 'sigma_log_omega': sig_w,
             'mu_log_tau': mu_t, 'sigma_log_tau': sig_t, 'n_subjects': len(truths)}
    return truths, hyper


def make_matched_truths(rows: Iterable[dict[str, str]]) -> list[Truth]:
    """Match the initial M3 policy; do not treat M3 phi/gamma as M4 recovered targets."""
    truths: list[Truth] = []
    for row in rows:
        sid = int(row['subjID'])
        phi, gamma, tau = float(row['phi']), float(row['gam']), float(row['tau'])
        if not (0 < phi < 1 and gamma > 0 and tau > 0):
            raise ValueError(f"Invalid M3 truth for subject {sid}")
        omega0 = -gamma / math.log(phi)
        truth = Truth(sid, omega0, tau, 'm3_initial_policy_matched')
        truth.validate()
        truths.append(truth)
    truths.sort(key=lambda x: x.subject_id)
    if [t.subject_id for t in truths] != list(range(1, N_SUBJECTS + 1)):
        raise ValueError("Expected exactly one truth for each ID 1...60")
    return truths


def simulate_cohort(truths: list[Truth], scenario: str, replicate: int,
                    seed_root: int = SEED_ROOT, n_balloons: int = N_BALLOONS) -> list[Episode]:
    """Independent streams for choices and bursts, scoped to scenario/replicate/person.

    Threshold streams intentionally do not depend on scenario, so the same
    person/replication uses common exogenous thresholds under both generative
    policies. Cross-scenario results are therefore statistically dependent.
    """
    if replicate < 1 or n_balloons != N_BALLOONS:
        raise ValueError("Only positive replication index and N=30 supported")
    if [t.subject_id for t in truths] != list(range(1, N_SUBJECTS + 1)):
        raise ValueError("Exactly 60 sorted truths required")
    episodes: list[Episode] = []
    for truth in truths:
        if truth.scenario != scenario:
            raise ValueError("Scenario/truth mismatch")
        decision_rng = random.Random(deterministic_seed(seed_root, scenario, replicate,
                                                       truth.subject_id, 'choice'))
        threshold_rng = random.Random(deterministic_seed(seed_root, replicate,
                                                        truth.subject_id, 'threshold'))
        for balloon_index in range(1, n_balloons + 1):
            episodes.append(simulate_balloon(truth, balloon_index, decision_rng, threshold_rng))
    if len(episodes) != N_SUBJECTS * N_BALLOONS:
        raise AssertionError("Unexpected data size")
    return episodes


def validate_episodes(truths: list[Truth], episodes: list[Episode]) -> dict[str, object]:
    if len(episodes) != N_SUBJECTS * N_BALLOONS:
        raise ValueError("Incorrect episode count")
    by_id = {t.subject_id: t for t in truths}
    for index, ep in enumerate(episodes):
        sid = index // N_BALLOONS + 1
        balloon = index % N_BALLOONS + 1
        if ep.subject_id != sid or ep.balloon_index != balloon:
            raise ValueError("Subject order or balloon order corrupted")
        if not (1 <= ep.threshold <= CAP and 0 <= ep.pumps <= CAP and ep.explosion in (0, 1)):
            raise ValueError("Invalid episode")
        if (ep.explosion and ep.pumps != ep.threshold) or (not ep.explosion and ep.pumps >= ep.threshold):
            raise ValueError("Burst/stop threshold inconsistency")
        truth = by_id[sid]
        independent = reference_choice_loglik(truth.omega0, truth.tau, ep.pumps, ep.explosion)
        if not (math.isfinite(ep.log_likelihood) and abs(independent-ep.log_likelihood) < 1e-10):
            raise ValueError("Independent choice likelihood failed")
    return {'subjects': N_SUBJECTS, 'balloons_per_subject': N_BALLOONS,
            'rows': len(episodes), 'bursts': sum(ep.explosion for ep in episodes),
            'total_pumps': sum(ep.pumps for ep in episodes),
            'sum_choice_log_likelihood': sum(ep.log_likelihood for ep in episodes)}
