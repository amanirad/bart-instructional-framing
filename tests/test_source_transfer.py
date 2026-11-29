"""Verify source identity, posterior indexing and the fitting input contract."""
import hashlib
import tempfile
import unittest
from pathlib import Path
import numpy as np
from scripts.export_posterior import export
from src.fitting.inputs import stan_data
from src.fitting.fixed_target import STAN_SHA
from src.recovery.par4_simulator import omega_from_history
from src.models.par4 import belief_and_target

ROOT = Path(__file__).resolve().parents[1]

class SourceTransferTests(unittest.TestCase):
    def test_stan_identity(self):
        path=ROOT/'src/models/hbayesdm/stan_files/bart_par4.stan'
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
            'c1c0e08474d04cdf6e939034322361fe657f1f7a0c2c60d21e7836a1feecb447')
        self.assertEqual(hashlib.sha256((ROOT/'src/models/fixed_target.stan').read_bytes()).hexdigest(),STAN_SHA)
        self.assertTrue((path.parent/'pre/license.stan').is_file())

    def test_original_installed_sources(self):
        for name,digest in [('python/_bart_par4.py','20daa3c7279b3e83f8e3c8d072da0a3327af4bd69a026322414949e62102c7c7'),
                            ('python/preprocess_funcs.py','e2a96dce4782bf8e62845d1bd2997f70f64b2d96118cef55b1449f1fe5cabd91')]:
            self.assertEqual(hashlib.sha256((ROOT/'src/models/hbayesdm'/name).read_bytes()).hexdigest(),digest)

    def test_posterior_axis_mapping(self):
        names=[f'{p}[{i}]' for p in ('tau','omega0') for i in range(1,61)]
        raw=np.arange(2*4*120,dtype=float).reshape(2,4,120)
        values=export(raw,names,('omega0','tau'))
        self.assertEqual(values.shape,(4,2,60,2))
        np.testing.assert_array_equal(values[3,1,12,:],raw[1,3,[72,12]])

    def test_archived_synthetic_input(self):
        p=ROOT/'data/synthetic/par4/rep_01/bart_par4_n030.csv'
        data=stan_data(p,30)
        self.assertEqual((data['N'],data['T'],data['P']),(60,30,129))
        self.assertEqual(len(data['pumps']),60)
        self.assertEqual(len(data['explosion'][0]),30)

    def test_belief_target(self):
        for s,n in ((0,0),(3,4),(71,75)):
            expected=belief_and_target(.83,.1,1.5,s,n)[1]
            self.assertAlmostEqual(omega_from_history(.83,.1,1.5,s,n),expected,places=11)
