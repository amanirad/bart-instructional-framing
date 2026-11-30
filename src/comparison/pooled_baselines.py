"""Condition-pooled M2 maximum likelihood and M0/M1 comparison.

The pooled logistic predictor uses (pump index - 64.5) / 64. This is
separate from the individual MAP baseline used in the Full30 comparison.
"""
from __future__ import annotations
import csv
import hashlib
import math
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, root as scipy_root
from scipy.special import expit, logit, xlogy

N_PEOPLE, N_BALLOONS, P_MAX = 60, 30, 128
X = (np.arange(1, P_MAX + 1, dtype=float) - 64.5) / 64.0


CORRECTED_SHA = 'aa3d9ebe57c1b7c93a121d0fa96c3084e43e16a3ea4c25d12bd9a480f7d1e1ba'


EMPIRICAL_SHA = '1526054f4d86a92db5b6f05289189a3040c8feb40a71028076b51f003e2adeba'


def verified_trial_hash(path: Path) -> str:
    """Accept the archived input or its verified five-field publication projection."""
    if not path.is_file() or path.is_symlink() or not 0 < path.stat().st_size <= 5_000_000:
        raise ValueError('Invalid trial input')
    digest = sha256(path)
    if digest not in (CORRECTED_SHA, EMPIRICAL_SHA):
        raise ValueError('Trial input differs from the verified study data')
    return digest


STAN_SHA = 'c1c0e08474d04cdf6e939034322361fe657f1f7a0c2c60d21e7836a1feecb447'


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def pinned(path: Path, expected: str, cap: int = 200_000_000) -> None:
    if not (path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= cap
            and sha256(path) == expected):
        raise RuntimeError(f'Immutable source missing/changed: {path}')


def load_observations(path: Path) -> dict:
    verified_trial_hash(path)
    arr = {c: {'pumps': np.full((N_PEOPLE, N_BALLOONS), -1, dtype=np.int16),
               'burst': np.full((N_PEOPLE, N_BALLOONS), -1, dtype=np.int8)}
           for c in ('A', 'B')}
    keys = set()
    with path.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        expected = {'condition', 'participant_id', 'trial_index', 'pumps_raw', 'outcome_raw'}
        if not expected.issubset(reader.fieldnames or []):
            raise RuntimeError('Corrected real data columns mismatch')
        for row in reader:
            c = row['condition']; i = int(row['participant_id'])
            t = int(row['trial_index']); p = int(row['pumps_raw'])
            cashout = int(row['outcome_raw'])
            key = (c, i, t)
            if (c not in arr or not (1 <= i <= N_PEOPLE) or not (1 <= t <= N_BALLOONS)
                or not (0 <= p <= P_MAX) or cashout not in (0, 1) or key in keys
                or (cashout == 0 and p == 0) or (cashout == 1 and p >= P_MAX)):
                raise RuntimeError('Invalid, duplicated, or out-of-range real balloon')
            keys.add(key)
            arr[c]['pumps'][i-1, t-1] = p
            arr[c]['burst'][i-1, t-1] = 1 - cashout
    if len(keys) != 3600:
        raise RuntimeError('Expected precisely 60 people x two conditions x 30 balloons')
    if (np.any(arr['A']['pumps'] < 0) or np.any(arr['B']['pumps'] < 0)
            or int(arr['A']['burst'].sum()) != 844 or int(arr['B']['burst'].sum()) != 648):
        raise RuntimeError('Corrected real-data completeness/burst total differs')
    return arr


def event_counts(pumps: np.ndarray, burst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Count continuation choices and observed opportunities at each pump index."""
    if pumps.ndim != 1 or burst.shape != pumps.shape:
        raise ValueError('Pumps/bursts must be aligned one-dimensional balloon arrays')
    n, c = np.zeros(P_MAX, dtype=np.int64), np.zeros(P_MAX, dtype=np.int64)
    for p, e in zip(pumps, burst):
        p, e = int(p), int(e)
        if not (0 <= p <= P_MAX and e in (0,1)) or (e and p < 1) or (not e and p >= P_MAX):
            raise ValueError('Invalid cashout/burst balloon')
        n[:p] += 1
        c[:p] += 1
        if not e:
            n[p] += 1
    return c, n


def bernoulli_score(continues: np.ndarray, exposures: np.ndarray, p: np.ndarray | float) -> float:
    q = np.broadcast_to(np.asarray(p, dtype=float), (P_MAX,))
    if np.any((q <= 0) | (q >= 1)):
        raise ValueError('Probabilities must be interior')
    return float(np.sum(xlogy(continues, q) + xlogy(exposures - continues, 1 - q)))


def m1_jeffreys(c: np.ndarray, n: np.ndarray) -> float:
    count = int(c.sum()); exp = int(n.sum())
    if exp <= 0:
        raise RuntimeError('Empty training block')
    return (count + 0.5) / (exp + 1)


def m1_mle_score(c: np.ndarray, n: np.ndarray) -> float:
    cont, exp = int(c.sum()), int(n.sum())
    if exp == 0:
        raise ValueError('Empty choice sequence')
    stop = exp - cont
    p = cont / exp
    return (cont * math.log(p) if cont else 0.) + (stop * math.log1p(-p) if stop else 0.)


def information(exposures: np.ndarray, theta: np.ndarray) -> np.ndarray:
    p = expit(theta[0] + theta[1] * X)
    w = exposures * p * (1-p)
    return np.array([[w.sum(), w @ X], [w @ X, w @ (X*X)]], dtype=float)


def fit_m2(c: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, dict]:
    """Evaluate the two-parameter pooled logistic likelihood for maximum likelihood estimation."""
    if n.sum() < 10:
        raise RuntimeError('Insufficient decision opportunities')
    def negll(t):
        z = t[0] + t[1]*X
        val = float(np.sum(n*np.logaddexp(0, z) - c*z))
        r = n*expit(z)-c
        return val, np.array([r.sum(), r@X])
    starting = np.array([logit(m1_jeffreys(c, n)), 0.])
    result = minimize(negll, starting, jac=True, method='L-BFGS-B',
                      bounds=[(-15,15),(-10,10)],
                      options={'ftol':1e-11,'gtol':1e-7,'maxiter':250})
    theta = np.asarray(result.x, float)
    fallback = bool(not result.success or np.max(np.abs(negll(theta)[1])) > 1e-5)
    if fallback:
        rt = scipy_root(lambda t: negll(t)[1], theta,
                        jac=lambda t: information(n,t),
                        method='hybr', options={'xtol':1e-10})
        theta = np.asarray(rt.x, float)
    grad = float(np.max(np.abs(negll(theta)[1])))
    eig = np.linalg.eigvalsh(information(n,theta))
    accepted = bool(np.isfinite(theta).all() and np.isfinite(eig).all()
                    and -15 < theta[0] < 15 and -10 < theta[1] < 10
                    and grad < 1e-4 and eig[0] > 1e-8)
    diagnosis = {'accepted': accepted, 'alpha':float(theta[0]),
                 'beta':float(theta[1]), 'gradient_max':grad,
                 'hessian_eigen_min':float(eig[0]),
                 'hessian_condition_number':float(eig[-1]/eig[0]) if eig[0]>0 else None,
                 'fallback_root_used':fallback,
                 'optimizer_reported_success':bool(result.success)}
    if not accepted:
        raise RuntimeError('M2 optimizer/Hessian quality gate failed: '+str(diagnosis))
    return theta, diagnosis


def par4_in_sample_score(pumps: np.ndarray, burst: np.ndarray,
                         phi:float, eta:float, gamma:float, tau:float) -> float:
    """Official history-dependent policy, evaluated at posterior-mean individual params.

    This is *in-sample* for all 30 balloons, not integrated posterior prediction
    nor leave-future-out scoring. Check fitted model source SHA before invocation.
    """
    n_succ = 0; n_pump = 0; score = 0.
    for p,e in zip(pumps,burst):
        p, e = int(p), int(e)
        burst_prob = (1-phi+eta*(n_pump-n_succ))/(1+eta*n_pump)
        if not (0<burst_prob<1):
            raise RuntimeError('Par4 history burst belief out of domain')
        omega = -gamma / math.log1p(-burst_prob)
        for l in range(1,p+1):
            z = tau * (omega-l)
            score -= float(np.logaddexp(0, -z))
        if e == 0:
            z = tau * (omega-(p+1))
            score -= float(np.logaddexp(0,z))
        n_succ += p-e
        n_pump += p
    return float(score)


def analyse(obs:dict, posterior:dict, *, strict_verified_totals:bool=True) -> tuple[dict,list[dict],list[dict],list[dict]]:
    agg={}; private_rows=[]; heldout=[]; fit_rows=[]
    wins=[]
    for cond in ('A','B'):
        x=obs[cond]; p=x['pumps']; e=x['burst']; para=posterior[cond]
        person = {}
        for i in range(N_PEOPLE):
            person[i]={}
            for block, sl in (('full',slice(None)), ('train',slice(0,20)),('test',slice(20,30))):
                person[i][block]=event_counts(p[i,sl], e[i,sl])
        totals={}
        for block in ('full','train','test'):
            totals[block]=(sum((person[i][block][0] for i in range(N_PEOPLE)), np.zeros(P_MAX,dtype=np.int64)),
                           sum((person[i][block][1] for i in range(N_PEOPLE)), np.zeros(P_MAX,dtype=np.int64)))
        t_full,d_full = fit_m2(*totals['full'])
        t_train,d_train=fit_m2(*totals['train'])
        # M1 is nested in M2 at beta=0, so a properly optimized training
        # likelihood cannot be smaller than the saturated constant-q MLE.
        for label,t in (('full',t_full),('train',t_train)):
            cc,nn=totals[label]
            m2ll=bernoulli_score(cc,nn,expit(t[0]+t[1]*X))
            if m2ll + 1e-5 < m1_mle_score(cc,nn):
                raise RuntimeError('Nested real training LL contract failed: '+cond+'/'+label)
        q_full=m1_jeffreys(*totals['full'])
        q_train=m1_jeffreys(*totals['train'])
        # Reporting: full M1 MLE, plus separately labeled smoothed M1 train estimates.
        q_full_mle = totals['full'][0].sum()/totals['full'][1].sum()
        for phase,diag in (('all30_descriptive',d_full),('first20_train',d_train)):
            fit_rows.append({'condition':cond,'fit_phase':phase,**diag})
        diff_m3_m0=[]; diff_m3_m1=[]
        for i in range(N_PEOPLE):
            c_full,n_full=person[i]['full']
            c_test,n_test=person[i]['test']
            c_train,n_train=person[i]['train']
            q_i=m1_jeffreys(c_train,n_train)
            ll_m0_full=-math.log(2.)*int(n_full.sum())
            ll_m1_person_full=m1_mle_score(c_full,n_full)
            ll_par4=par4_in_sample_score(p[i,:],e[i,:],
                                         float(para['phi'][i]), float(para['eta'][i]),
                                         float(para['gam'][i]), float(para['tau'][i]))
            ll_m0_test=-math.log(2.)*int(n_test.sum())
            ll_m1_pooled_test=bernoulli_score(c_test,n_test,q_train)
            ll_m1_person_test=bernoulli_score(c_test,n_test,q_i)
            ll_m2_pooled_test=bernoulli_score(c_test,n_test,expit(t_train[0]+t_train[1]*X))
            row={'condition':cond, 'person_id_private':i+1,
                 'train_opportunities':int(n_train.sum()),
                 'test_opportunities':int(n_test.sum()),
                 'n_all_opportunities':int(n_full.sum()),
                 'n_bursts':int(e[i,:].sum()),
                 'm0_all30_loglik':ll_m0_full,
                 'm1_person_full30_MLE_loglik':ll_m1_person_full,
                 'par4_posterior_mean_full30_loglik':ll_par4,
                 'm0_last10_log_score':ll_m0_test,
                 'm1_group_first20_last10_log_score':ll_m1_pooled_test,
                 'm1_person_first20_last10_log_score':ll_m1_person_test,
                 'm2_group_first20_last10_log_score':ll_m2_pooled_test}
            private_rows.append(row)
            diff_m3_m0.append(ll_par4-ll_m0_full)
            diff_m3_m1.append(ll_par4-ll_m1_person_full)
        c_full,n_full=totals['full']
        if strict_verified_totals and (int(c_full.sum()) != (79634 if cond=='A' else 63711)
                or int(n_full.sum()-c_full.sum()) != (956 if cond=='A' else 1152)):
            raise RuntimeError('A/B action count does not match verified contract')
        summed={key: float(sum(r[key] for r in private_rows if r['condition']==cond))
                for key in ('m0_last10_log_score','m1_group_first20_last10_log_score',
                            'm1_person_first20_last10_log_score','m2_group_first20_last10_log_score')}
        agg[cond]={
            'n_people':60,'all30_actions':int(n_full.sum()),
            'train_first20_actions':int(totals['train'][1].sum()),
            'test_last10_actions':int(totals['test'][1].sum()),
            'all30_continue':int(c_full.sum()), 'all30_voluntary_stops':int(n_full.sum()-c_full.sum()),
            'M0_all30_training_loglik':float(-math.log(2)*n_full.sum()),
            'M1_group_all30_MLE_q':float(q_full_mle),
            'M1_group_all30_MLE_loglik':m1_mle_score(c_full,n_full),
            'M1_group_all30_smoothed_q':float(q_full),
            'M1_person_all30_MLE_loglik':float(sum(
                m1_mle_score(*person[i]['full']) for i in range(N_PEOPLE))),
            'M2_group_all30_MLE_loglik':bernoulli_score(c_full,n_full,expit(t_full[0]+t_full[1]*X)),
            'Par4_full30_posterior_mean_loglik':float(sum(
                r['par4_posterior_mean_full30_loglik'] for r in private_rows if r['condition']==cond)),
            'Par4_full30_vs_M0_people_positive':int(sum(v>0 for v in diff_m3_m0)),
            'Par4_full30_vs_M0_people_negative':int(sum(v<0 for v in diff_m3_m0)),
            'Par4_full30_vs_M1_person_MLE_people_positive':int(sum(v>0 for v in diff_m3_m1)),
            'Par4_full30_vs_M1_person_MLE_people_negative':int(sum(v<0 for v in diff_m3_m1)),
            'Par4_full30_vs_M0_median_person_loglik_difference':float(np.median(diff_m3_m0)),
            'Par4_full30_vs_M1_person_MLE_median_person_loglik_difference':float(np.median(diff_m3_m1)),
            'M1_group_q_first20_train':float(q_train),
            'M2_group_alpha_first20_train':float(t_train[0]),
            'M2_group_beta_first20_train':float(t_train[1]),
            **summed,
        }
        if strict_verified_totals and abs(agg[cond]['M1_group_all30_MLE_loglik'] - (-5189.5667361 if cond=='A' else -5785.1648538))>1e-4:
            raise RuntimeError('Real M1 in-sample log-likelihood mismatch with verified gate')
        if strict_verified_totals and abs(agg[cond]['M1_person_all30_MLE_loglik'] - (-5024.5224437 if cond=='A' else -5617.3149741))>1e-4:
            raise RuntimeError('Real M1 individual in-sample log-likelihood mismatch with verified gate')
        for model,key in [('M0_fixed_half','m0_last10_log_score'),
                          ('M1_condition_pooled','m1_group_first20_last10_log_score'),
                          ('M1_person_smoothed','m1_person_first20_last10_log_score'),
                          ('M2_condition_pooled','m2_group_first20_last10_log_score')]:
            heldout.append({'condition':cond,'model':model,'train_balloons':20,'heldout_balloons':10,
                            'test_opportunities':agg[cond]['test_last10_actions'],
                            'test_balloon_records':600,
                            'heldout_log_score':summed[key],
                            'mean_log_prob_per_opportunity':summed[key]/agg[cond]['test_last10_actions'],
                            'log_score_per_balloon':summed[key]/600.})
    # Preserve crossover identity: conditions have the same 60 participants.
    aa={r['person_id_private']:r for r in private_rows if r['condition']=='A'}
    bb={r['person_id_private']:r for r in private_rows if r['condition']=='B'}
    if set(aa)!=set(bb) or len(aa)!=60:
        raise RuntimeError('Participant identity pairing failed during R1 aggregate')
    aw={i:aa[i]['par4_posterior_mean_full30_loglik']>aa[i]['m0_all30_loglik'] for i in aa}
    bw={i:bb[i]['par4_posterior_mean_full30_loglik']>bb[i]['m0_all30_loglik'] for i in bb}
    paired_win_counts={'both_conditions':sum(aw[i] and bw[i] for i in aa),
                       'only_A':sum(aw[i] and not bw[i] for i in aa),
                       'only_B':sum(not aw[i] and bw[i] for i in aa),
                       'neither':sum(not aw[i] and not bw[i] for i in aa)}
    if sum(paired_win_counts.values())!=60:
        raise RuntimeError('Paired win matrix must sum to 60 people')
    report={
        'study':'JRU 2026-150', 'reviewers':['R1','R2'], 'date':'2026-11-09',
        'status':'REAL_BASELINE_SCORE_GATE_COMPLETE_NOT_FINAL_MODEL_RANKING',
        'design':'60 paired participants, two conditions with 30 chronological balloons each',
        'real_data_sha256':CORRECTED_SHA,'official_Par4_stan_sha256':STAN_SHA,
        'models':{'M0':'fixed .5 continue; zero fitted parameters',
                  'M1_group':'condition-specific constant continuation probability (pooled)',
                  'M1_person':'individual training continuation probability with Jeffreys Beta(.5,.5) smoothing',
                  'M2':'condition-pooled logit(alpha_c+beta_c*(pump_index-64.5)/64), no feedback',
                  'M3':'official Par4 on full30 saved posterior means for DESCRIPTIVE in-sample action likelihood'},
        'history':'Risk sets condition on actually observed within-balloon actions; exogenous bursts contribute no voluntary stop; Par4 updates history after each balloon.',
        'evaluation':{'primary_baseline_gate':'last10 conditional action log score given first20 training only',
                      'Par4_R1_literal_check':'full30 in-sample plug-in posterior mean log likelihood versus random; NOT heldout, NOT complexity adjusted',
                      'no_cross_condition_independence_claim':True,
                      'Par4_last10_predictive_scores':'NOT ESTIMATED. Requires separately trained first20 posteriors.'},
        'conditions':agg,
        'paired_R1_Par4_vs_random_in_sample_win_counts':paired_win_counts,
        'limitations':[
            'This initial gate does not contain heldout Par4 estimates or final all-candidate ranking.',
            'The primary M2 model uses condition-pooled intercept and slope; it does not represent participant intercept heterogeneity.',
            'M1 person-smoothed and pooled M2 have differing heterogeneity: compare their heldout scores descriptively, not as a full fairness-adjusted final ranking.',
            'Par4 in-sample scores are plug-in at mean individual posterior parameters, not integrated log predictive density or marginal likelihood.',
            'Per-opportunity scores are conditional on observed risk sets. The exogenous burst probability is not a modelled outcome.',
            'One chronological 20/10 split is prespecified and has not been tuned on observed results.',
            'M2 individual beta recovery in the 30-balloon pilot was weak; no per-person M2 beta is fitted here.',
            'All individual-level scores remain in PRIVATE_FULL_PROVENANCE.'
        ],
        'no_MCMC':True, 'source_bundle_archived_in_stage_when_job_exported':True,
    }
    return report, private_rows, heldout, fit_rows
