"""Pure deterministic likelihood, integration and bootstrap validation.

These synthetic tests do NOT establish empirical heldout model superiority.
"""
import unittest
import numpy as np
from scipy.special import expit, logsumexp, log_expit

from src.prediction.fixed_target_block import m4_block_loglik, summarize_chains, paired_bootstrap
from src.prediction import par4_block as m3


class ForecastContractTests(unittest.TestCase):
    def test_m4_zero_stop_and_external_burst(self):
        omega=np.array([1.2, 5.1]); tau=np.array([.9, .21])
        p=np.zeros(10,dtype=int); e=np.zeros(10,dtype=int)
        np.testing.assert_allclose(m4_block_loglik(p,e,omega,tau),
                                   10*log_expit(-tau*(omega-1)),rtol=0,atol=1e-12)
        p[1]=2; e[1]=1
        reference=9*log_expit(-tau*(omega-1)) + log_expit(tau*(omega-1)) + log_expit(tau*(omega-2))
        np.testing.assert_allclose(m4_block_loglik(p,e,omega,tau),reference,atol=1e-12)

    def test_m4_static_policy_same_balloon_prob_independent_of_history(self):
        omega=np.array([4.0, 2.0]); tau=np.array([1.5,.5])
        p=np.ones(10,dtype=int); e=np.zeros(10,dtype=int)
        expected=10*(log_expit(tau*(omega-1))+log_expit(-tau*(omega-2)))
        np.testing.assert_allclose(m4_block_loglik(p,e,omega,tau),expected,atol=1e-12)

    def test_m4_invalid_inputs_stop(self):
        with self.assertRaises(ValueError):
            m4_block_loglik(np.ones(10,dtype=int),np.ones(10,dtype=int),np.array([1.]),np.array([-1.]))
        p=np.ones(10,dtype=int);p[0]=0
        with self.assertRaises(ValueError):
            m4_block_loglik(p,np.ones(10,dtype=int),np.array([1.]),np.array([1.]))

    def test_same_fixed_no_learning_likelihood_as_m3_when_eta_tends_to_zero(self):
        p=np.array([0,1,1,0,2,3,1,0,1,2]*3,dtype=int)
        e=np.zeros(30,dtype=int);e[3]=1;p[3]=1
        phi=.85; gam=.8; tau=.45; eta=1e-14
        theta=np.array([[phi,eta,gam,tau]])
        x=m3.loglik_last10(p,e,theta)
        omega=-gam/np.log(phi)
        y=m4_block_loglik(p[20:],e[20:],np.array([omega]),np.array([tau]))
        self.assertLess(abs(x[0]-y[0]),1e-7)

    def test_joint_path_integration_not_balloonwise_integration(self):
        # A counterexample: posterior integrate whole ten-balloon path first.
        draws=np.array([[-1.,-8.],[-8.,-1.]])
        correct=logsumexp(np.sum(draws,axis=1))-np.log(2)
        wrong=sum(logsumexp(draws[:,k])-np.log(2) for k in range(2))
        self.assertGreater(abs(correct-wrong),1.)

    def test_chain_and_weight_summary(self):
        x=np.array([[-1.,-2.,-3.,-4.],[-2.,-1.,-2.,-1.],
                    [-3.,-3.,-3.,-2.],[-1.,-1.,-1.,-1.]])
        got=summarize_chains(x)
        self.assertAlmostEqual(got['pooled_lpd'],float(logsumexp(x)-np.log(x.size)))
        self.assertGreaterEqual(got['likelihood_weight_ess'],1.)
        self.assertLessEqual(got['likelihood_weight_ess'],x.size+1e-9)
        self.assertAlmostEqual(got['max_chain_weight'],max(np.exp(np.array(got['chain_lpd'])-got['pooled_lpd'])/4))

    def test_paired_bootstrap_deterministic(self):
        delta=np.linspace(-5,5,60)
        a=paired_bootstrap(delta,n_replicates=100,seed=12)
        b=paired_bootstrap(delta,n_replicates=100,seed=12)
        self.assertEqual(a,b)
        self.assertEqual(a['n_persons'],60)

    def test_observed_opportunity_definition(self):
        p=np.array([0,1,2,3]);e=np.array([0,1,0,1])
        self.assertEqual(int(np.sum(p+1-e)),8)

if __name__=='__main__':unittest.main()
