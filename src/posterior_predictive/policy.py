"""Par4 policy and predictive summaries.

Forward simulation uses independent discrete-uniform explosion thresholds.
This simulation environment is not a verified reconstruction of the task.
"""
import math
import numpy as np
from scipy.special import expit

CONDITIONS = ('A', 'B')
PARAMS = ('phi', 'eta', 'gam', 'tau')

N_PEOPLE, N_BALLOONS, N_DRAWS = 60, 30, 4000
MAX_PUMPS, REPLICATES, SEED = 128, 500, 20261109
PUMP_BANDS = ((1,10), (11,20), (21,40), (41,60), (61,80), (81,100), (101,128))

METRICS = (
    'mean_pumps_all', 'bursts_per_person', 'adjusted_pumps_cashouts_only',
    'cashout_fraction', 'cashout_before_first_pump_fraction',
    'balloon_pump_q25', 'balloon_pump_median', 'balloon_pump_q75',
    'person_mean_pumps_q10', 'person_mean_pumps_median', 'person_mean_pumps_q90',
    'person_burst_count_q10', 'person_burst_count_median', 'person_burst_count_q90',
    'segment_01_10_mean_pumps', 'segment_11_20_mean_pumps',
    'segment_21_30_mean_pumps', 'segment_01_10_bursts_per_person',
    'segment_11_20_bursts_per_person', 'segment_21_30_bursts_per_person',
)


DIFF_METRICS = (
    'mean_pumps_all', 'bursts_per_person', 'adjusted_pumps_cashouts_only',
    'segment_01_10_mean_pumps', 'segment_11_20_mean_pumps',
    'segment_21_30_mean_pumps', 'segment_01_10_bursts_per_person',
    'segment_11_20_bursts_per_person', 'segment_21_30_bursts_per_person',
)


def action_state(phi: np.ndarray, eta: np.ndarray, gam: np.ndarray, tau: np.ndarray,
                 n_succ: np.ndarray, n_pump: np.ndarray) -> np.ndarray:
    """Return per-subject omega; algebraically stable version of official Stan rule.

    The fraction (1-phi+eta*(n_pump-n_succ))/(1+eta*n_pump) is algebraically
    equivalent to Stan's p_burst = 1-(phi+eta*n_succ)/(1+eta*n_pump).
    This avoids catastrophic cancellation near a prior survival belief of one.
    """
    denom = 1.0+eta*n_pump
    p_burst = (1.0-phi+eta*(n_pump-n_succ))/denom
    if (not np.isfinite(p_burst).all() or np.any(p_burst<=0)
            or np.any(p_burst>=1) or np.any(denom<=0)):
        raise RuntimeError('Nonfinite or boundary Par4 perceived burst probability')
    omega = -gam/np.log1p(-p_burst)
    if not np.isfinite(omega).all() or np.any(omega<=0):
        raise RuntimeError('Nonfinite or nonpositive Par4 desired pumps')
    return omega


def simulate_session(draw: dict, rng: np.random.Generator) -> tuple[np.ndarray,np.ndarray,np.ndarray]:
    """Simulate 30 balloons for all people using official action policy.

    Each independently generated threshold is the first attempted pump that
    would burst the balloon. Burst observations have pumps=threshold and
    explosion=1; a cashout after k successful pumps has pumps=k and explosion=0.
    """
    n_people = len(draw['phi'])
    pumps=np.zeros((n_people,N_BALLOONS),dtype=np.uint8)
    burst=np.zeros((n_people,N_BALLOONS),dtype=np.uint8)
    thresholds=rng.integers(1,MAX_PUMPS+1,size=(n_people,N_BALLOONS),dtype=np.uint8)
    n_succ=np.zeros(n_people,dtype=np.int64)
    n_pump=np.zeros(n_people,dtype=np.int64)
    for trial in range(N_BALLOONS):
        omega=action_state(draw['phi'],draw['eta'],draw['gam'],draw['tau'],n_succ,n_pump)
        active=np.ones(n_people,dtype=bool)
        for l in range(1,MAX_PUMPS+1):
            idx=np.flatnonzero(active)
            if len(idx)==0:
                break
            probability=expit(draw['tau'][idx]*(omega[idx]-l))
            continue_pump=rng.random(len(idx)) < probability
            cashout=idx[~continue_pump]
            burst_now=idx[continue_pump & (thresholds[idx,trial]==l)]
            pumps[cashout,trial]=l-1
            pumps[burst_now,trial]=l
            burst[burst_now,trial]=1
            active[cashout]=False
            active[burst_now]=False
        if np.any(active):
            raise RuntimeError('PPC simulator did not terminate by threshold 128')
        n_succ+=pumps[:,trial].astype(np.int64)-burst[:,trial].astype(np.int64)
        n_pump+=pumps[:,trial].astype(np.int64)
    return pumps,burst,thresholds


def aggregate_metrics(pumps: np.ndarray, burst: np.ndarray) -> dict[str,float]:
    if pumps.shape != (N_PEOPLE,N_BALLOONS) or burst.shape != pumps.shape:
        raise RuntimeError('Incorrect condition/trial array dimensions')
    if np.any(pumps>MAX_PUMPS) or np.any((burst!=0)&(burst!=1)):
        raise RuntimeError('Invalid simulated or observed outcome')
    successful=pumps[burst==0]
    if successful.size == 0:
        raise RuntimeError('No successful balloons; adjusted pumps undefined')
    person_mean=pumps.mean(axis=1)
    person_bursts=burst.sum(axis=1)
    result={'mean_pumps_all':float(pumps.mean()),
            'bursts_per_person':float(burst.sum()/N_PEOPLE),
            'adjusted_pumps_cashouts_only':float(successful.mean()),
            'cashout_fraction':float(np.mean(burst==0)),
            'cashout_before_first_pump_fraction':float(np.mean((burst==0)&(pumps==0))),
            'balloon_pump_q25':float(np.quantile(pumps,.25)),
            'balloon_pump_median':float(np.quantile(pumps,.5)),
            'balloon_pump_q75':float(np.quantile(pumps,.75)),
            'person_mean_pumps_q10':float(np.quantile(person_mean,.1)),
            'person_mean_pumps_median':float(np.quantile(person_mean,.5)),
            'person_mean_pumps_q90':float(np.quantile(person_mean,.9)),
            'person_burst_count_q10':float(np.quantile(person_bursts,.1)),
            'person_burst_count_median':float(np.quantile(person_bursts,.5)),
            'person_burst_count_q90':float(np.quantile(person_bursts,.9))}
    for a,b in ((1,10),(11,20),(21,30)):
        segment=slice(a-1,b)
        result[f'segment_{a:02d}_{b:02d}_mean_pumps']=float(pumps[:,segment].mean())
        result[f'segment_{a:02d}_{b:02d}_bursts_per_person']=float(burst[:,segment].sum()/N_PEOPLE)
    assert set(result)==set(METRICS)
    return result


def exposure_by_band(pumps: np.ndarray, burst: np.ndarray) -> list[dict]:
    result=[]
    for lo,hi in PUMP_BANDS:
        width=hi-lo+1
        continued=int(np.clip(pumps.astype(np.int32)-lo+1,0,width).sum())
        stopped=int(np.count_nonzero((burst==0)&(pumps+1>=lo)&(pumps+1<=hi)))
        exposure=continued+stopped
        result.append({'band_low':lo,'band_high':hi,'continue_decisions':continued,
                       'stop_decisions':stopped,'opportunities':exposure,
                       'continuation_fraction':float(continued/exposure) if exposure else None})
    return result


def observed_histories(pumps: np.ndarray, burst: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
    n_succ=np.zeros_like(pumps,dtype=np.int64)
    n_pump=np.zeros_like(pumps,dtype=np.int64)
    for t in range(1,N_BALLOONS):
        n_succ[:,t]=n_succ[:,t-1]+pumps[:,t-1]-burst[:,t-1]
        n_pump[:,t]=n_pump[:,t-1]+pumps[:,t-1]
    return n_succ,n_pump


def conditional_action_calibration(observed: dict,posteriors: dict,
                                   posterior_indices: np.ndarray) -> list[dict]:
    """Posterior expected continuation on actually observed decision opportunities.

    This conditions on each observed subject's pre-balloon history and at-risk
    exposure; it DOES NOT simulate complete new stop-time distributions.
    """
    output=[]
    levels=np.arange(1,MAX_PUMPS+1,dtype=np.float64)[None,:]
    for ci,cond in enumerate(CONDITIONS):
        p,b=observed[cond]['pumps'],observed[cond]['burst']
        succ,hist=observed_histories(p,b)
        observed_bands=exposure_by_band(p,b)
        expected=np.zeros((REPLICATES,len(PUMP_BANDS)),dtype=np.float64)
        for draw_idx in range(REPLICATES):
            idx=int(posterior_indices[ci,draw_idx])
            posterior={name:posteriors[cond][name][idx,:] for name in PARAMS}
            predicted=np.zeros(len(PUMP_BANDS),dtype=np.float64)
            for t in range(N_BALLOONS):
                omega=action_state(posterior['phi'],posterior['eta'],posterior['gam'],
                                   posterior['tau'],succ[:,t],hist[:,t])
                values=expit(posterior['tau'][:,None]*(omega[:,None]-levels))
                opportunity=(levels <= (p[:,t]+1-b[:,t])[:,None])
                for k,(lo,hi) in enumerate(PUMP_BANDS):
                    predicted[k]+=float(np.sum(values[:,lo-1:hi]*opportunity[:,lo-1:hi]))
            for k,observed_band in enumerate(observed_bands):
                count=observed_band['opportunities']
                expected[draw_idx,k]=predicted[k]/count if count else math.nan
        for k,band in enumerate(observed_bands):
            v=expected[:,k]
            v=v[np.isfinite(v)]
            output.append({'condition':cond,'band_low':band['band_low'],
                           'band_high':band['band_high'],
                           'observed_opportunities':band['opportunities'],
                           'observed_continue_fraction':band['continuation_fraction'],
                           'posterior_mean_expected_continue':float(v.mean()) if v.size else None,
                           'posterior_q025':float(np.quantile(v,.025)) if v.size else None,
                           'posterior_q975':float(np.quantile(v,.975)) if v.size else None,
                           'valid_parameter_draws':int(v.size),
                           'interpretation':'conditional on observed histories and exposures; parameter uncertainty only'})
    return output


def predictive_summary(replications: np.ndarray, observed_value: float) -> dict:
    if not np.isfinite(replications).all() or replications.shape != (REPLICATES,):
        raise RuntimeError('Invalid bounded posterior predictive replicate series')
    lower,upper=np.quantile(replications,[.025,.975])
    return {'observed':float(observed_value),
            'replication_mean':float(replications.mean()),
            'replication_median':float(np.median(replications)),
            'replication_q025':float(lower), 'replication_q975':float(upper),
            'observed_within_95pct_predictive_interval':bool(lower<=observed_value<=upper),
            'fraction_replicates_below_or_equal_observed':float(np.mean(replications<=observed_value)),
            'fraction_replicates_above_or_equal_observed':float(np.mean(replications>=observed_value)),
            'replicates':int(REPLICATES)}
