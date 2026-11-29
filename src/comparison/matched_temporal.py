"""Paired First20/Last10 score comparisons from saved participant scores."""
from __future__ import annotations
import math
import numpy as np
from scipy import stats

EXPECTED_TOT_A = -1311.9947750902356


EXPECTED_TOT_B = -1597.1508884696264


EXPECTED_EVENT_COUNTS = {'A': 27641, 'B': 22066}


BASELINE_COLUMNS = {
    'M0': 'm0_last10_log_score',
    'M1_group': 'm1_group_first20_last10_log_score',
    'M1_person': 'm1_person_first20_last10_log_score',
    'M2_group': 'm2_group_first20_last10_log_score',
}


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise RuntimeError('STOP: ' + reason)


def map_people(rows: list[dict], *, condition: str | None, label: str) -> dict[int,dict]:
    subset = [r for r in rows if condition is None or r['condition'] == condition]
    require(len(subset) == 60, label + ': exactly 60 person-condition rows required')
    result = {}
    for r in subset:
        raw = r['person_id_private']
        ident = int(raw)
        require(str(ident) == str(raw).strip() and ident not in result and 1 <= ident <= 60,
                label + ': invalid or duplicated participant key')
        result[ident] = r
    require(set(result) == set(range(1,61)), label + ': incomplete participant mapping')
    return result


def numeric(rows: dict[int,dict], key: str) -> np.ndarray:
    try:
        values = np.array([float(rows[i][key]) for i in range(1,61)], dtype=float)
    except (KeyError,TypeError,ValueError) as exc:
        raise RuntimeError('STOP: missing or nonnumeric field: '+key) from exc
    require(np.isfinite(values).all(), 'nonfinite field: '+key)
    return values


def person_interval(delta: np.ndarray) -> dict:
    """Descriptive person-level t interval conditional on *fixed fitted* policies."""
    data=np.asarray(delta,dtype=float)
    require(data.shape == (60,) and np.isfinite(data).all(), 'bad paired score differences')
    mean=float(np.mean(data))
    se=float(np.std(data,ddof=1)/math.sqrt(60))
    edge=float(stats.t.ppf(.975,59)*se)
    return {
        'mean_person_gain':mean,
        '95pct_t_interval_conditional_on_fitted_models':[mean-edge,mean+edge],
        'median_person_gain':float(np.median(data)),
        'positive_people':int(np.sum(data > 1e-10)),
        'negative_people':int(np.sum(data < -1e-10)),
        'ties':int(np.sum(abs(data)<=1e-10)),
        'total_gain':float(data.sum()),
    }


def analysis(results: dict) -> dict:
    comparisons={}
    for c in 'AB':
        values=results[c]
        block={}
        for model,arr in values['baseline'].items():
            block[model] = person_interval(values['par4']-arr)
            block[model]['baseline_total']=float(arr.sum())
        block['Par4_exploratory_or_accepted_total']=float(values['par4'].sum())
        block['test_opportunities']=int(values['opportunities'].sum())
        comparisons[c]=block
    paired={}
    for model in BASELINE_COLUMNS:
        a=results['A']['par4']-results['A']['baseline'][model]
        b=results['B']['par4']-results['B']['baseline'][model]
        paired[model]=person_interval(a-b)
        wins_a=(a>1e-10);wins_b=(b>1e-10)
        paired[model]['R1_person_win_crosstab']={
            'both_conditions':int(np.sum(wins_a & wins_b)),
            'A_only':int(np.sum(wins_a & ~wins_b)),
            'B_only':int(np.sum(~wins_a & wins_b)),
            'neither':int(np.sum(~wins_a & ~wins_b)),
        }
    return {'study':'JRU 2026-150','reviewer_linkage':['R1','R2'],
            'status':'DESCRIPTIVE_MATCHED_HELDOUT_AUDIT_NOT_CONFIRMATORY_MODEL_RANKING',
            'people_independent_units':60,
            'model_scores':comparisons,
            'A_minus_B_paired_person_gain_differences':paired,
            'score_units':'conditional ten-balloon per-person block log predictive scores; positive Par4-minus-baseline gains favor Par4',
            'limitations':[
                'A-v4 uses an exploratory posterior from an archived strict HMC failure (1727 max-treedepth hits in chain 1); this is not a confirmatory comparison.',
                'B-v2 first20 MCMC/score passed independent QA, but participant-level predictive integration has a few low weight-ESS cases in both conditions.',
                'Par4 scores are posterior-integrated over each person’s 10-balloon sequence, while M0/M1/M2 use fixed or plug-in policies.',
                'Condition-pooled M2 lacks subject-level heterogeneity represented by Par4; this is NOT a complexity/flexibility-matched comparison.',
                'Intervals describe variability across the 60 paired participants conditional on fitted pooled models; they omit refitting, posterior and score Monte Carlo uncertainty.',
                'Only one chronological 20/10 split was used; no model mimicry or prediction under alternate split verified.',
                'Choice likelihood conditions on observed opportunities and exogenous burst censoring; this does not compare actual earnings.',
                'Participant IDs and rows are intentionally not printed; preserve private results in original versioned source archives.',
            ],
            'new_fits_or_scoring':False,'writes':False}


def compare(baseline_rows, par4_a_rows, par4_b_rows):
    """Align all 60 held-out opportunity counts before comparing models."""
    results = {}
    require(len(baseline_rows)==120, 'Expected 120 baseline rows')
    for cond, rows, expected in (('A',par4_a_rows,EXPECTED_TOT_A),
                                  ('B',par4_b_rows,EXPECTED_TOT_B)):
        baseline = map_people(baseline_rows,condition=cond,label='baseline '+cond)
        par4 = map_people(rows,condition=None,label='Par4 '+cond)
        n = numeric(baseline,'test_opportunities')
        np.testing.assert_array_equal(n,numeric(par4,'heldout_opportunities'))
        require(np.all(n>0) and np.all(n==np.floor(n)) and n.sum()==EXPECTED_EVENT_COUNTS[cond], 'Unexpected opportunity counts')
        score = numeric(par4,'pooled_lpd')
        require(np.all(score<=1e-7) and abs(score.sum()-expected)<1e-7,'Unexpected Par4 score')
        scores = {key:numeric(baseline,col) for key,col in BASELINE_COLUMNS.items()}
        require(all(np.all(v<=1e-7) for v in scores.values()),'Positive log score')
        results[cond] = dict(par4=score,baseline=scores,opportunities=n.astype(int))
    return analysis(results)
