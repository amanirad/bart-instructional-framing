"""Retrospective Full30 block scores using the archived likelihood draws.

Integrate the entire participant block before comparing hierarchical policies.
The fixed or plug-in baseline scores remain separately labelled.
"""
from pathlib import Path
import hashlib
import math
import numpy as np
import pandas as pd
from scipy.special import logsumexp

A_HASH = '0d7c5ea5780166fd6de7ee355fea8cfb94c5035eef71e1d7c0b0d8afd58e9b98'


B_HASH = 'fddc8117a86caeb54f178dead5b5ffd8c5f1c1f794b69bed49ae2cfc733ef33a'


M4_STAN_HASH = '35bc8289b28b27e71fccf336ab3edea8cdff9b9a73d60c9e642a5d887fbbaf6b'


REPORTED = {
    'A': {'m3': -3772.103418211, 'm4': -4020.041248145, 'n': 80590,
          'm0': -55860.731281326, 'm1': -5025.110453522, 'm2': -4022.313574317,
          'wins': 52, 'median': 3.261187472, 'min': -2.753500503, 'max': 16.447345026},
    'B': {'m3': -4489.028937409, 'm4': -4714.658143729, 'n': 64863,
          'm0': -44959.605572660, 'm1': -5617.739475581, 'm2': -4677.456432999,
          'wins': 53, 'median': 2.905445330, 'min': -0.959303624, 'max': 20.338401777},
}


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def close(a, b, *, tol=2e-6):
    if not (math.isfinite(float(a)) and abs(float(a) - float(b)) <= tol):
        raise AssertionError('STOP: NUMERIC RECONCILIATION FAILURE')


def integrated_block_score(draw_matrix):
    """Compute log E_posterior[p(y_subject | theta)] for each subject block.

    The posterior was fitted on y_subject: this is intentionally *leave-in*.
    """
    assert draw_matrix.ndim == 2 and draw_matrix.shape[1] == 60
    assert draw_matrix.shape[0] >= 400
    assert np.isfinite(draw_matrix).all()
    assert np.max(draw_matrix) < 1e-7
    out = logsumexp(draw_matrix, axis=0) - np.log(draw_matrix.shape[0])
    assert np.isfinite(out).all()
    assert (out + 1e-8 >= draw_matrix.mean(axis=0)).all()
    return out


def load_model_blocks(path, model):
    expected_columns = 309 if model == 'M3' else 2105
    label = 'log_lik' if model == 'M3' else 'log_lik_person'
    with np.load(path, allow_pickle=False) as archive:
        assert {'stan_full_names', 'draws'}.issubset(set(archive.files))
        labels = [str(x) for x in archive['stan_full_names']]
        assert len(labels) == expected_columns == len(set(labels))
        indices = [labels.index('{}[{}]'.format(label, j)) for j in range(1, 61)]
        d = archive['draws']
        assert d.shape == (1000, 4, expected_columns), (model, d.shape)
        only = np.array(d[:, :, indices], copy=True, dtype=np.float64).reshape(4000, 60)
    return integrated_block_score(only)


def assemble(paths):
    baseline = pd.read_csv(paths['baseline_private'])
    aggregate_baseline = pd.read_csv(paths['baseline_public'])
    assert len(baseline) == 120 and not baseline.duplicated(['condition', 'subjID']).any()
    assert len(aggregate_baseline) == 12
    assert not aggregate_baseline.duplicated(['condition', 'model', 'score_window']).any()
    assert set(baseline['condition']) == {'A', 'B'}
    combined = []
    descriptions = []
    separate = []
    for cond in ('A', 'B'):
        data = pd.read_csv(paths[cond + '_data'])
        assert data.columns.tolist() == ['subjID', 'pumps', 'explosion']
        assert len(data) == 1800
        expected_ids = list(range(1, 61)) if cond == 'A' else list(range(61, 121))
        assert sorted(data.subjID.unique().tolist()) == expected_ids
        assert data.groupby('subjID').size().eq(30).all()
        assert data.pumps.ge(0).all()
        assert data.explosion.isin([0, 1]).all()
        assert data.loc[data.explosion == 1, 'pumps'].gt(0).all()
        assert int(data.pumps.sum()) == (79634 if cond == 'A' else 63711)
        assert int(data.explosion.sum()) == (844 if cond == 'A' else 648)
        n_by_subject = data.assign(choices=data.pumps + 1 - data.explosion).groupby('subjID')['choices'].sum()
        assert n_by_subject.index.tolist() == expected_ids
        n = int(n_by_subject.sum())
        assert n == REPORTED[cond]['n']
        a = baseline.loc[baseline.condition == cond].sort_values('subjID')
        assert a.subjID.tolist() == expected_ids
        assert a.train_trials.eq(20).all() and a.test_trials.eq(10).all()
        m3 = load_model_blocks(paths['M3_' + cond + '_draws'], 'M3')
        m4 = load_model_blocks(paths['M4_' + cond + '_draws'], 'M4')
        delta = m3 - m4
        expected = REPORTED[cond]
        close(m3.sum(), expected['m3'])
        close(m4.sum(), expected['m4'])
        close(float(np.median(delta)), expected['median'])
        close(delta.min(), expected['min'])
        close(delta.max(), expected['max'])
        assert int((delta > 1e-8).sum()) == expected['wins']
        assert int((delta < -1e-8).sum()) == 60 - expected['wins']
        assert int((np.abs(delta) <= 1e-8).sum()) == 0
        assert np.isfinite(a[['full_ll_random', 'full_ll_constant', 'full_ll_logistic']].to_numpy(dtype=float)).all()
        for key, col, model in (
            ('m0', 'full_ll_random', 'M0_random'),
            ('m1', 'full_ll_constant', 'M1_individual_constant'),
            ('m2', 'full_ll_logistic', 'M2_pump_index_logistic'),
        ):
            old_total = float(a[col].sum())
            close(old_total, expected[key])
            match = aggregate_baseline.loc[
                (aggregate_baseline.condition == cond)
                & (aggregate_baseline.model == model)
                & (aggregate_baseline.score_window == 'Full30_in_sample')
            ]
            assert len(match) == 1
            close(float(match.iloc[0].conditional_log_likelihood_sum), old_total, tol=1e-7)
            assert int(match.iloc[0].decision_opportunities) == n
        close(float(a.full_ll_random.sum()), -n * np.log(2), tol=1e-6)

        for j, sid in enumerate(expected_ids):
            combined.append({
                'condition': cond, 'model_subjID_RESTRICTED': int(sid),
                'n_balloons': 30, 'n_decision_opportunities': int(n_by_subject.loc[sid]),
                'M0_fixed_random_legacy_plugin_ll': float(a.iloc[j].full_ll_random),
                'M1_individual_constant_legacy_plugin_ll': float(a.iloc[j].full_ll_constant),
                'M2_pump_index_logistic_MAP_plugin_ll': float(a.iloc[j].full_ll_logistic),
                'M3_Par4_posterior_integrated_leave_in_block_ll': float(m3[j]),
                'M4_no_learning_posterior_integrated_leave_in_block_ll': float(m4[j]),
                'M3_minus_M4_leave_in_block_ll': float(delta[j]),
            })
        descriptions.append({
            'condition': cond, 'n_participant_condition_blocks': 60,
            'n_balloons': 1800, 'n_conditional_choice_opportunities': n,
            'M3_integrated_leave_in_block_score_sum': float(m3.sum()),
            'M4_integrated_leave_in_block_score_sum': float(m4.sum()),
            'M3_minus_M4_leave_in_score_sum': float(delta.sum()),
            'M3_minus_M4_score_per_opportunity': float(delta.sum() / n),
            'M3_better_blocks': int((delta > 1e-8).sum()),
            'M4_better_blocks': int((delta < -1e-8).sum()),
            'near_ties': int((np.abs(delta) <= 1e-8).sum()),
            'median_person_block_delta': float(np.median(delta)),
            'minimum_person_block_delta': float(delta.min()),
            'maximum_person_block_delta': float(delta.max()),
            'scoring_status': 'DESCRIPTIVE_LEAVE_IN_NOT_COMPLEXITY_ADJUSTED',
        })
        for model, key, type_ in (
            ('M0_random', 'm0', 'FULL30_LEGACY_FIXED_PROBABILITY'),
            ('M1_individual_constant', 'm1', 'FULL30_LEGACY_POSTERIOR_MEAN_PLUGIN'),
            ('M2_pump_index_logistic', 'm2', 'FULL30_LEGACY_MAP_PLUGIN'),
            ('M3_official_Par4', 'm3', 'FULL30_POSTERIOR_INTEGRATED_LEAVE_IN_BLOCK'),
            ('M4_no_learning', 'm4', 'FULL30_POSTERIOR_INTEGRATED_LEAVE_IN_BLOCK'),
        ):
            separate.append({
                'condition': cond, 'model': model,
                'score_estimator': type_, 'total_log_score': float(expected[key]),
                'decision_opportunities': n,
                'log_score_per_opportunity': float(expected[key] / n),
                'not_a_joint_model_ranking': True,
            })
        print('CONDITION_{}_MATCHED_60_BLOCKS_PASS'.format(cond))
        print('CONDITION_{}_M3_MINUS_M4: {:.9f}; WINS: {}/60'.format(
            cond, float(delta.sum()), int((delta > 1e-8).sum())))

    individual = pd.DataFrame(combined)
    public = pd.DataFrame(descriptions)
    separate_table = pd.DataFrame(separate)
    assert len(individual) == 120 and len(public) == 2 and len(separate_table) == 10
    assert not individual.duplicated(['condition', 'model_subjID_RESTRICTED']).any()
    assert int(individual.n_decision_opportunities.sum()) == 145453
    assert int(public.n_conditional_choice_opportunities.sum()) == 145453
    assert set(separate_table.score_estimator) == {
        'FULL30_LEGACY_FIXED_PROBABILITY', 'FULL30_LEGACY_POSTERIOR_MEAN_PLUGIN',
        'FULL30_LEGACY_MAP_PLUGIN', 'FULL30_POSTERIOR_INTEGRATED_LEAVE_IN_BLOCK'}
    return paths, individual, public, separate_table
