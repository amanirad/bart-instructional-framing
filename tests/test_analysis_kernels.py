"""Small deterministic checks of the analysis kernels."""
import unittest
from unittest import mock
import numpy as np
import pandas as pd
from scipy import stats
from src.models import baselines
from src.behavioral.paired import paired_test
from src.behavioral.crossover import contrast
from src.posterior_predictive import policy


class AnalysisKernelTests(unittest.TestCase):
    def test_individual_baseline_counts(self):
        data = pd.DataFrame({'pumps': [0, 2, 4], 'explosion': [0, 0, 1]})
        s, f = baselines.decision_counts(data)
        self.assertEqual(s.sum(), 6)
        self.assertEqual(f.sum(), 2)
        self.assertAlmostEqual(baselines.random_loglik(s, f), -8*np.log(2))
        self.assertAlmostEqual(baselines.constant_probability(s, f), 6.5/9)
        theta = baselines.fit_logistic(s, f)
        scores = baselines.score_test(theta, baselines.constant_probability(s, f), data)
        self.assertTrue(np.isfinite(scores['logistic']))

    def test_paired_contrast(self):
        a = np.linspace(1., 60., 60)
        b = a - np.linspace(-2., 4., 60)
        got = paired_test(a.tolist(), b.tolist())
        want = stats.ttest_rel(a, b)
        self.assertAlmostEqual(got['t_statistic'], want.statistic)
        self.assertAlmostEqual(got['p_two_sided_t'], want.pvalue, places=9)

    def test_crossover_signs(self):
        order = np.repeat([1, 2], 30)
        b = np.linspace(1., 60., 60)
        a = b + 3. - np.where(order == 1, 1., -1.) + np.tile(np.linspace(-.5,.5,30),2)
        got = contrast(a, b, order)
        self.assertAlmostEqual(got['condition_A_minus_B']['estimate'], 3.)
        self.assertAlmostEqual(got['period_2_minus_1']['estimate'], 1.)

    def test_simulator_history_and_censoring(self):
        params = {'phi':np.full(60,.95), 'eta':np.full(60,.002),
                  'gam':np.full(60,1.), 'tau':np.full(60,.1)}
        a = policy.simulate_session(params, np.random.default_rng(42))
        b = policy.simulate_session(params, np.random.default_rng(42))
        for x,y in zip(a,b):
            np.testing.assert_array_equal(x,y)
        pumps, burst, thresholds = a
        self.assertTrue(np.all(np.where(burst==1,pumps==thresholds,pumps<thresholds)))
        success,total = policy.observed_histories(pumps, burst)
        np.testing.assert_array_equal(total[:,1],pumps[:,0])
        np.testing.assert_array_equal(success[:,1],pumps[:,0]-burst[:,0])
        bands = policy.exposure_by_band(pumps,burst)
        self.assertEqual(sum(x['continue_decisions'] for x in bands),int(pumps.sum()))
        self.assertEqual(sum(x['stop_decisions'] for x in bands),int((burst==0).sum()))

    def test_predictive_summaries_and_calibration(self):
        pumps = np.ones((60,30), dtype=int)
        burst = np.zeros_like(pumps)
        observed = {c: {'pumps':pumps, 'burst':burst} for c in ('A','B')}
        params = {k:np.full((2,60),v) for k,v in {'phi':.95,'eta':.002,'gam':1.,'tau':.1}.items()}
        post = {c:params for c in ('A','B')}
        self.assertEqual(set(policy.aggregate_metrics(pumps,burst)),set(policy.METRICS))
        with mock.patch.object(policy,'REPLICATES',2):
            rows = policy.conditional_action_calibration(observed,post,np.array([[0,1],[0,1]]))
            self.assertEqual(len(rows),14)
            self.assertEqual(rows[0]['observed_opportunities'],3600)
            self.assertIsNone(rows[-1]['posterior_mean_expected_continue'])
            self.assertTrue(policy.predictive_summary(np.array([0.,2.]),1.)['observed_within_95pct_predictive_interval'])


if __name__ == '__main__':
    unittest.main()
