"""Tests of the conditional choice likelihood and burst censoring."""
import unittest
import numpy as np
from scipy.special import log_expit
from src.models.par4 import belief_and_target, trial_ll, session_ll


class PolicyTests(unittest.TestCase):
    def test_initial_target(self):
        p, target = belief_and_target(.8, .1, 4., 0, 0)
        self.assertAlmostEqual(p, .2)
        self.assertAlmostEqual(target, -4. / np.log(.8))

    def test_censoring(self):
        target, tau = 20., .1
        for n in (1, 2, 30, 128):
            self.assertAlmostEqual(trial_ll(n, 1, target, tau),
                                   np.sum(log_expit(tau*(target-np.arange(1,n+1)))))
            self.assertAlmostEqual(trial_ll(n, 0, target, tau),
                                   trial_ll(n, 1, target, tau) + log_expit(-tau*(target-n-1)))
        with self.assertRaises(ValueError):
            trial_ll(0, 1, target, tau)

    def test_immediate_cashout(self):
        self.assertAlmostEqual(trial_ll(0, 0, 20., .1), log_expit(-1.9))

    def test_fixed_target_limit(self):
        trials = [(4, 1), (3, 0), (0, 1)]
        phi, gamma, tau = .8, 4., .1
        target = -gamma/np.log(phi)
        expected = sum(trial_ll(n, int(c == 0), target, tau) for n,c in trials)
        score, per_trial = session_ll(trials, phi, 0., gamma, tau)
        self.assertAlmostEqual(score, expected)
        self.assertAlmostEqual(score, per_trial.sum())

    def test_history(self):
        a, _ = belief_and_target(.8, .1, 4., 0, 1)
        b, _ = belief_and_target(.8, .1, 4., 1, 1)
        self.assertGreater(a, b)


if __name__ == '__main__':
    unittest.main()
