"""Regression checks for the transferred analysis functions, using small fixtures."""
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from src.models import baselines
from src.comparison import pooled_baselines, individual_baselines, full_session
from src.comparison.matched_temporal import person_interval
from scripts.replay_analysis import checked_receipt


class SavedAnalysisTests(unittest.TestCase):
    def test_opportunity_counts(self):
        pumps = np.array([0, 3, 3, 128])
        bursts = np.array([0, 0, 1, 1])
        c, n = pooled_baselines.event_counts(pumps, bursts)
        s, f = baselines.decision_counts(pd.DataFrame(dict(pumps=pumps, explosion=bursts)))
        np.testing.assert_array_equal(c, s)
        np.testing.assert_array_equal(n-c, f)
        self.assertEqual(n.sum(), pumps.sum()+2)
        self.assertAlmostEqual(pooled_baselines.bernoulli_score(c,n,.5), baselines.random_loglik(s,f))

    def test_invalid_cashout(self):
        with self.assertRaises(ValueError):
            pooled_baselines.event_counts(np.array([128]),np.array([0]))

    def test_individual_training_and_test_denominators(self):
        frame = pd.DataFrame(dict(pumps=np.tile([2,5,9],10),explosion=np.tile([0,1,0],10)))
        score = individual_baselines.score_person(frame,vars(baselines))
        test = frame.iloc[20:]
        n = int((test.pumps + 1-test.explosion).sum())
        self.assertEqual(score['test_pump_decisions']+score['test_stop_decisions'],n)
        self.assertAlmostEqual(score['test_ll_random'],-n*math.log(2))
        self.assertTrue(math.isfinite(score['test_ll_logistic']))

    def test_integrated_subject_block(self):
        draws = np.tile(np.repeat([-2.,-4.],200)[:,None],(1,60))
        expected = math.log((math.exp(-2)+math.exp(-4))/2)
        np.testing.assert_allclose(full_session.integrated_block_score(draws),expected)

    def test_person_interval(self):
        result = person_interval(np.arange(60,dtype=float)-20)
        self.assertEqual(result['positive_people'],39)
        self.assertEqual(result['negative_people'],20)
        self.assertEqual(result['ties'],1)
        self.assertAlmostEqual(result['mean_person_gain'],9.5)
        lo,hi = result['95pct_t_interval_conditional_on_fitted_models']
        self.assertAlmostEqual((lo+hi)/2,9.5)

    def test_original_condition_b_indices(self):
        from src.fitting.inputs import stan_data
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"B.csv"
            pd.DataFrame(dict(subjID=np.repeat(np.arange(61,121),20),pumps=1,explosion=0)).to_csv(p,index=False)
            data=stan_data(p,20,subject_ids=range(61,121))
            self.assertEqual((data["N"],data["T"]),(60,20))
            with self.assertRaises(ValueError):
                stan_data(p,20)

    def test_input_receipt(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); data=root/'fixture.csv'; data.write_bytes(b'test\n')
            receipt=root/'receipt.json'
            record=dict(analysis='behavior',inputs={'trials':dict(path=data.name,sha256=hashlib.sha256(data.read_bytes()).hexdigest())})
            receipt.write_text(json.dumps(record))
            _,paths=checked_receipt(receipt,'behavior')
            self.assertEqual(paths['trials'],data.resolve())
            data.write_bytes(b'changed\n')
            with self.assertRaises(ValueError):
                checked_receipt(receipt,'behavior')


if __name__ == '__main__':
    unittest.main()
