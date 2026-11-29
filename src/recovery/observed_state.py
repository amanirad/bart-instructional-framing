"""Conditional choice prediction, composite recovery and local information.

Prediction evaluates the observed history beyond the fitted 30 balloons.
Local information is evaluated at generating parameter values on the observed
choice opportunities; it is not a proof of structural identifiability.
"""
import numpy as np
import pandas as pd
from scipy.special import expit, logit

PARAMETERS = ("phi", "eta", "gam", "tau")


SUBJECTS = (2, 3, 7, 28, 58)


def per_decision(theta, person):
    """Observed-choice log scores and pump probabilities, partitioned at balloon 30."""
    phi, eta, gam, tau = map(float, theta)
    S = P = 0
    score = np.zeros(2)
    probability = [[], []]
    for row in person.itertuples(index=False):
        trial = int(row.trial_index)
        pumps, explosion = int(row.pumps), int(row.explosion)
        partition = 0 if trial <= 30 else 1
        d = np.log1p(eta * P) - np.log(phi + eta * S)
        if not (0 < d and np.isfinite(d)):
            raise ValueError("Nonpositive belief denominator")
        # Every chosen pump contributes a pump event. An unburst balloon
        # contributes one observed stopping event at the next pump level.
        levels = np.arange(1, pumps + 1, dtype=float)
        z = tau * (gam / d - levels)
        score[partition] += -np.logaddexp(0, -z).sum()
        probability[partition].extend(expit(z).tolist())
        if explosion == 0:
            z_stop = tau * (gam / d - (pumps + 1))
            score[partition] += -np.logaddexp(0, z_stop)
            probability[partition].append(float(expit(z_stop)))
        S += pumps - explosion
        P += pumps
    return score, [np.asarray(x) for x in probability]


def weighted_gradients(person, theta, n):
    """Return square-root-information-weighted 2D and 4D logit derivatives."""
    phi, eta, gam, tau = map(float, theta)
    S = P = 0
    two, four = [], []
    for row in person.itertuples(index=False):
        if int(row.trial_index) > n:
            break
        pumps, explosion = int(row.pumps), int(row.explosion)
        A = phi + eta * S
        B = 1 + eta * P
        d = np.log(B) - np.log(A)
        assert A > 0 and B > 0 and d > 0
        levels = np.arange(1, pumps + (1 - explosion) + 1, dtype=float)
        z = tau * (gam / d - levels)
        K = tau * gam / d
        G = np.empty((len(levels), 4))
        G[:, 0] = tau * gam * phi * (1 - phi) / (d * d * A)
        G[:, 1] = -tau * gam * eta * (P / B - S / A) / (d * d)
        G[:, 2] = K
        G[:, 3] = z
        weight = np.sqrt(expit(z) * expit(-z))
        WG = weight[:, None] * G
        two.append(WG[:, 2:4])
        four.append(WG)
        S += pumps - explosion
        P += pumps
    return np.vstack(two), np.vstack(four)


def local_information(person, theta, n):
    two, four = weighted_gradients(person, theta, n)
    cond_s = np.linalg.svd(two, compute_uv=False)
    conditional = float(cond_s[-1] ** 2)
    full_s = np.linalg.svd(four, compute_uv=False)
    full_min = float(full_s[-1] ** 2)
    nuisance = four[:, :2]
    U, s, _ = np.linalg.svd(nuisance, full_matrices=False)
    threshold = max(1e-12, float(s[0]) * 1e-10)
    rank = int((s > threshold).sum())
    Q = U[:, :rank]
    residual = two - Q @ (Q.T @ two)
    eff_s = np.linalg.svd(residual, compute_uv=False)
    effective = float(eff_s[-1] ** 2)
    I2 = two.T @ two
    similarity = float(I2[0, 1] / np.sqrt(I2[0, 0] * I2[1, 1]))
    condition = float((cond_s[0] / cond_s[-1]) ** 2) if cond_s[-1] > 0 else float("inf")
    assert effective <= conditional * (1 + 1e-6) + 1e-10
    return {
        "n_balloons": n, "n_observed_decisions": len(two),
        "conditional_min_information_eigenvalue": conditional,
        "effective_min_information_eigenvalue": effective,
        "full_four_parameter_min_information_eigenvalue": full_min,
        "remaining_information_fraction": effective / conditional if conditional > 0 else np.nan,
        "conditional_2D_sensitivity_cosine": similarity,
        "conditional_2D_condition_number": condition,
        "nuisance_rank": rank,
    }


def check_gradients(theta):
    phi, eta, gam, tau = map(float, theta)
    x = np.array([logit(phi), np.log(eta), np.log(gam), np.log(tau)])

    def z_logit(x0, S, P, level):
        ph = expit(x0[0])
        et, ga, ta = np.exp(x0[1:])
        d = np.log1p(et * P) - np.log(ph + et * S)
        return ta * (ga / d - level)

    for S, P, level in ((0, 0, 1), (2, 3, 2)):
        A = phi + eta * S
        B = 1 + eta * P
        d = np.log(B) - np.log(A)
        analytical = np.array([
            tau * gam * phi * (1 - phi) / (d * d * A),
            -tau * gam * eta * (P / B - S / A) / (d * d),
            tau * gam / d, tau * (gam / d - level),
        ])
        step = 1e-5
        numerical = np.array([
            (z_logit(x + step * np.eye(4)[j], S, P, level) -
             z_logit(x - step * np.eye(4)[j], S, P, level)) / (2 * step)
            for j in range(4)
        ])
        np.testing.assert_allclose(analytical, numerical, rtol=1e-4, atol=1e-6)


def analyse_replicate(rep, truth, full, draws):
    """Use the original posterior draws of the 30-balloon fit of this replicate."""
    if rep not in range(1,11) or len(full)!=12000:
        raise ValueError('Unexpected recovery replication')
    truth = truth.set_index('subjID').sort_index()
    assert np.array_equal(truth.index, np.arange(1,61))
    for p in PARAMETERS:
        assert draws[p].shape==(8000,60) and np.isfinite(draws[p]).all()
        assert np.all(draws[p]>0)
    assert np.all(draws['phi']<1)
    predictions, composites, information = [], [], []
    for sid in SUBJECTS:
        person = full.loc[full.subjID == sid].sort_values("trial_index")
        assert person.trial_index.tolist() == list(range(1, 201))
        true = truth.loc[sid, list(PARAMETERS)].to_numpy(dtype=float)
        fit_mean = np.array([np.mean(draws[p][:, sid - 1]) for p in PARAMETERS])
        true_ll, true_prob = per_decision(true, person)
        fit_ll, fit_prob = per_decision(fit_mean, person)
        assert all(len(a) == len(b) for a, b in zip(true_prob, fit_prob))
        eval_n = len(true_prob[1])
        assert eval_n > 0
        predictions.append({
            "replication": rep, "subjID": sid,
            "train_delta_log_score_fitted_minus_true": fit_ll[0] - true_ll[0],
            "eval_delta_log_score_fitted_minus_true": fit_ll[1] - true_ll[1],
            "eval_delta_log_score_per_decision": (fit_ll[1] - true_ll[1]) / eval_n,
            "eval_absolute_mean_pump_probability_difference":
                float(np.abs(true_prob[1] - fit_prob[1]).mean()),
            "eval_n_observed_decisions": eval_n,
        })
        for n in (30, 200):
            entry = local_information(person, true, n)
            entry.update({"replication": rep, "subjID": sid})
            information.append(entry)

        phi = draws["phi"][:, sid - 1]
        gam = draws["gam"][:, sid - 1]
        tau = draws["tau"][:, sid - 1]
        kappa = gam * tau
        p_first = expit(tau * (gam / (-np.log(phi)) - 1))
        k_true = true[2] * true[3]
        first_true = float(expit(true[3] * (true[2] / (-np.log(true[0])) - 1)))
        k_lo, k_hi = np.quantile(kappa, [.025, .975])
        p_lo, p_hi = np.quantile(p_first, [.025, .975])
        composites.append({
            "replication": rep, "subjID": sid,
            "true_gamma_tau": k_true, "posterior_mean_gamma_tau": float(kappa.mean()),
            "gamma_tau_q025": float(k_lo), "gamma_tau_q975": float(k_hi),
            "gamma_tau_95_covered": bool(k_lo <= k_true <= k_hi),
            "true_initial_pump_probability": first_true,
            "posterior_mean_initial_pump_probability": float(p_first.mean()),
            "initial_pump_probability_q025": float(p_lo),
            "initial_pump_probability_q975": float(p_hi),
            "initial_probability_95_covered": bool(p_lo <= first_true <= p_hi),
            "posterior_corr_gamma_tau": float(np.corrcoef(gam, tau)[0, 1]),
            "posterior_corr_phi_gamma_tau": float(np.corrcoef(phi, kappa)[0, 1]),
        })
    return pd.DataFrame(predictions), pd.DataFrame(composites), pd.DataFrame(information)
