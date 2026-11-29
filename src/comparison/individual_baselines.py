"""Individual baseline scores on the final corrected condition-specific inputs."""
import numpy as np
import pandas as pd
from src.models import baselines

EXPECTED_COLUMNS = [
    "condition", "subjID", "train_trials", "test_trials",
    "train_pump_probability", "train_logistic_intercept", "train_logistic_slope",
    "test_pump_decisions", "test_stop_decisions",
    "test_ll_random", "test_ll_constant", "test_ll_logistic",
    "full_ll_random", "full_ll_constant", "full_ll_logistic"
]


SCORE_METHODS = {
    "M0_random": ("random", "fixed P(pump)=0.5"),
    "M1_individual_constant": ("constant", "Jeffreys Beta posterior-mean plug-in"),
    "M2_pump_index_logistic": ("logistic", "normal-prior MAP plug-in"),
}


def demand(ok, message):
    if not bool(ok):
        raise AssertionError("STOP: " + message)


def score_person(df, funcs):
    """Repeat the exact preexisting scoring definitions without refitting M3/M4."""
    demand(len(df) == 30, "expected 30 balloons per individual")
    train, test = df.iloc[:20], df.iloc[20:30]
    s_tr, f_tr = funcs["decision_counts"](train)
    s_full, f_full = funcs["decision_counts"](df)
    p_train = funcs["constant_probability"](s_tr, f_tr)
    theta_train = funcs["fit_logistic"](s_tr, f_tr)
    heldout = funcs["score_test"](theta_train, p_train, test)
    p_full = funcs["constant_probability"](s_full, f_full)
    theta_full = funcs["fit_logistic"](s_full, f_full)
    return {
        "train_pump_probability": p_train,
        "train_logistic_intercept": theta_train[0],
        "train_logistic_slope": theta_train[1],
        "test_pump_decisions": heldout["pump_decisions"],
        "test_stop_decisions": heldout["stop_decisions"],
        "test_ll_random": heldout["random"],
        "test_ll_constant": heldout["constant"],
        "test_ll_logistic": heldout["logistic"],
        "full_ll_random": funcs["random_loglik"](s_full, f_full),
        "full_ll_constant": funcs["constant_loglik"](p_full, s_full, f_full),
        "full_ll_logistic": funcs["logistic_loglik"](theta_full, s_full, f_full)
    }


def validate_data(df, condition):
    demand(list(df) == ["subjID", "pumps", "explosion"],
           "source column schema mismatch " + condition)
    demand(len(df) == 1800, "expected 1800 balloons for " + condition)
    demand(df.subjID.nunique() == 60, "expected 60 subject blocks for " + condition)
    ids = list(range(1, 61)) if condition == "A" else list(range(61, 121))
    demand(sorted(df.subjID.unique().tolist()) == ids, "subject-ID range " + condition)
    demand(df.groupby("subjID").size().eq(30).all(), "30 balloons each " + condition)
    demand(df.pumps.ge(0).all(), "negative pumps " + condition)
    demand(df.explosion.isin([0, 1]).all(), "unknown burst code " + condition)
    demand(not ((df.pumps == 0) & (df.explosion == 1)).any(),
           "zero pumps with explosion " + condition)
    for sid in ids:
        subset = df[df.subjID == sid]
        demand(subset.index.to_numpy().tolist() == list(range((sid - ids[0]) * 30,
                                                              (sid - ids[0] + 1) * 30)),
               "participant block ordering " + condition)


def compare(a_data, b_data):
    """Apply the original individual MAP and Jeffreys policy to each session.

    The source inputs must retain chronological order and their original
    condition-specific model indices. Only the corrected input is scored.
    """
    records = []
    aggregate = []
    for condition, data in (('A', a_data), ('B', b_data)):
        validate_data(data, condition)
        if (not data.pumps.between(0, 128).all() or
                (data.pumps != np.floor(data.pumps)).any() or
                ((data.pumps == 128) & (data.explosion == 0)).any()):
            raise ValueError('Invalid corrected pump count')
        for sid, person in data.groupby('subjID', sort=False):
            records.append(dict(condition=condition, subjID=int(sid), train_trials=20,
                                test_trials=10, **score_person(person, vars(baselines))))
        subset = pd.DataFrame([r for r in records if r['condition'] == condition])
        full_n = int((data.pumps + 1 - data.explosion).sum())
        test_n = int(subset.test_pump_decisions.sum() + subset.test_stop_decisions.sum())
        for model, (suffix, estimator) in SCORE_METHODS.items():
            for kind, denominator in (('full', full_n), ('test', test_n)):
                score = float(subset[f'{kind}_ll_{suffix}'].sum())
                aggregate.append(dict(condition=condition, model=model,
                    score_window='Full30_in_sample' if kind=='full' else 'Last10_after_First20',
                    scoring_estimator=estimator, conditional_log_likelihood_sum=score,
                    decision_opportunities=denominator,
                    conditional_log_likelihood_per_opportunity=score/denominator,
                    subject_condition_blocks=60,
                    warning='legacy plug-in scoring; not common posterior predictive/model selection score'))
    return pd.DataFrame(records, columns=EXPECTED_COLUMNS), pd.DataFrame(aggregate)
