"""Input contracts and agreement between the archived Par4 scorers."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.prediction.inputs import load_trials, load_draws
from src.prediction.score import score_person
from src.prediction import par4_block, par4_block_reference

ROOT = Path(__file__).resolve().parents[1]

class PredictionAdapterTests(unittest.TestCase):
    def test_archived_synthetic_input(self):
        ids,p,e = load_trials(ROOT/'data/synthetic/par4/rep_01/bart_par4_n030.csv')
        self.assertEqual(p.shape,(60,30))
        self.assertEqual(e.shape,p.shape)
        draws = np.array([[.98,.0001,.8,.1],[.97,.0002,.9,.2]])
        np.testing.assert_allclose(par4_block.loglik_last10(p[0],e[0],draws),
            par4_block_reference.policy_loglik_draws(p[0],e[0],draws),rtol=0,atol=1e-8)
        m3 = np.tile(draws[None,:,:],(4,1,1))
        m4 = np.tile(np.array([[[40.,.1],[41.,.2]]]),(4,1,1))
        result = score_person(p[0],e[0],m3,m4)
        self.assertEqual(result['test_opportunities'],int(np.sum(p[0,20:]+1-e[0,20:])))
        self.assertTrue(all(np.isfinite(result[m]) for m in ('M0','M1','M2','M3','M4')))

    def test_draw_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'draws.npz'
            ids = np.arange(1,61)
            np.savez(path,draws=np.ones((4,2,60,2)),subject_ids=ids,parameter_names=['omega0','tau'])
            self.assertEqual(load_draws(path,ids,('omega0','tau')).shape,(4,2,60,2))
            with self.assertRaises(ValueError):
                load_draws(path,ids[::-1],('omega0','tau'))
            with self.assertRaises(ValueError):
                load_draws(path,ids,('tau','omega0'))
