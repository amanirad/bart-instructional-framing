"""Generate the fixed-truth Par4 trajectories with the recorded seed streams."""
import numpy as np
import pandas as pd
from src.recovery import par4_simulator as sim

SEED_ROOT = 20261021
BALLOON_COUNTS = (10, 15, 20, 30, 40, 60, 100, 150, 200)


def independent_ll(theta, records):
    phi, eta, gam, tau = theta
    S = P = 0
    total = 0.0

    for trial, pumps, explosion, threshold in records:
        burst = 1.0 - (phi + eta * S) / (1.0 + eta * P)
        assert 0.0 < burst < 1.0

        omega = -gam / np.log1p(-burst)
        levels = np.arange(1, pumps + 1)
        logits = tau * (omega - levels)

        total += float(
            np.sum(-np.logaddexp(0.0, -logits))
        )

        if not explosion:
            stop_logit = tau * (omega - (pumps + 1))
            total += float(-np.logaddexp(0.0, stop_logit))

        S += pumps - explosion
        P += pumps

    return total


def generate_replicate(truth, replicate):
    """Generate a 200-balloon path for each of the 60 fixed generating vectors."""
    truth = truth.sort_values('subjID')
    if replicate not in range(1,11) or truth.subjID.tolist() != list(range(1,61)):
        raise ValueError('Invalid replicate or generating cohort')
    all_records = []
    for row in truth.itertuples(index=False):
        sid = int(row.subjID)
        theta = tuple(float(getattr(row, p)) for p in ('phi','eta','gam','tau'))
        rng = np.random.default_rng(np.random.SeedSequence([SEED_ROOT, replicate, sid]))
        records, online_ll = sim.simulate_subject(rng, theta, n_trials=200, cap=128)
        difference = abs(online_ll - independent_ll(theta, records))
        assert np.isfinite(difference) and difference < 1e-7
        for trial, pumps, explosion, threshold in records:
            assert (pumps == threshold if explosion else pumps < threshold)
            all_records.append((sid, trial, pumps, explosion, threshold))
    full = pd.DataFrame(all_records, columns=['subjID','trial_index','pumps','explosion','burst_threshold'])
    assert len(full) == 12000
    prefixes = {n: full.loc[full.trial_index <= n,['subjID','pumps','explosion']].reset_index(drop=True)
                for n in BALLOON_COUNTS}
    return full, prefixes
