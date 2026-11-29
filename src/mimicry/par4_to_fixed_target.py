"""Cross-model predictive summaries for the prespecified synthetic replicate.

Group, subject, balloon, pump-level and ten-balloon-bin summaries retain the
same exposure denominators and quantile definitions as the study.
"""
import hashlib
import numpy as np
from src.posterior_predictive import synthetic_summary as ref

N, T, REP, PATHS, CAP = 60, 30, 1, 256, 128
SEED = 2026111308


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,parts)).encode()).digest()[:8], 'big')


def group_ppc(observed, group_summaries):
    out = []
    for row in ref.summaries(ref.stats(observed),group_summaries,'M3'):
        out.append({'generator':'M3','fit_model':'M4','replicate':REP,
                    **{k:v for k,v in row.items() if k != 'pilot_only'}})
    return out


def individual_ppc(observed, perpaths):
    obs = ref.individual_rows(observed,'M3',0)
    byperson = {i:[] for i in range(1,N+1)}
    for r in perpaths:
        byperson[r['subject_id']].append(r)
    out=[]
    for o in obs:
        sid=o['subject_id']; assert len(byperson[sid])==PATHS
        for metric in ('mean_pumps','total_bursts'):
            vals=[float(r[metric]) for r in byperson[sid]]
            out.append({'generator':'M3','fit_model':'M4','replicate':REP,'subject_id':sid,
                        'metric':metric,'observed':o[metric], 'ppc_mean':float(np.mean(vals)),
                        'ppc_q025':ref.quantile(vals,.025),'ppc_q975':ref.quantile(vals,.975),
                        'n_ppc_paths':PATHS})
    return out


def balloon_ppc(observed, perpaths):
    obs = ref.by_balloon(observed,'M3',0)
    byballoon={i:[] for i in range(1,T+1)}
    for r in perpaths:
        byballoon[r['balloon_index']].append(r)
    out=[]
    for o in obs:
        k=o['balloon_index']; assert len(byballoon[k])==PATHS
        for metric in ('mean_pumps','burst_rate'):
            vals=[float(r[metric]) for r in byballoon[k]]
            out.append({'generator':'M3','fit_model':'M4','replicate':REP,'balloon_index':k,
                        'metric':metric,'observed':o[metric],'ppc_mean':float(np.mean(vals)),
                        'ppc_q025':ref.quantile(vals,.025),'ppc_q975':ref.quantile(vals,.975),
                        'n_ppc_paths':PATHS})
    return out


def level_ppc(observed, perpaths):
    obs = ref.level_summary(observed)
    bylevel={k:[] for k in ref.CHECK_LEVELS}
    for row in perpaths:
        bylevel[row['level']].append(row)
    out=[]
    for level in ref.CHECK_LEVELS:
        o=obs[level]; pred=bylevel[level]
        assert len(pred)==PATHS
        values=[r['p_continue'] for r in pred if r['exposures']>0]
        out.append({'generator':'M3','fit_model':'M4','replicate':REP,'level':level,
                    'observed_exposures':o['exposures'],
                    'observed_continued':o['continued'],
                    'observed_p_continue':o['p_continue'],
                    'ppc_mean_p_continue':float(np.mean(values)) if values else None,
                    'ppc_q025':ref.quantile(values,.025) if values else None,
                    'ppc_q975':ref.quantile(values,.975) if values else None,
                    'n_ppc_paths_total':PATHS,
                    'n_ppc_paths_with_exposure':len(values),
                    'ppc_mean_exposures':float(np.mean([r['exposures'] for r in pred]))})
    return out


def period_stats(episode, start, end):
    subset = [e for e in episode if start <= e[0] <= end]
    assert len(subset)==N*(end-start+1)
    return {'mean_pumps':sum(e[2] for e in subset)/len(subset),
            'burst_rate':sum(e[3] for e in subset)/len(subset)}


def bin_ppc(observed, perpath_bins):
    out=[]
    for label, lo, hi in (('1-10',1,10),('11-20',11,20),('21-30',21,30)):
        obs=period_stats(observed,lo,hi)
        subset=[r for r in perpath_bins if r['bin']==label]
        assert len(subset)==PATHS
        for metric in ('mean_pumps','burst_rate'):
            v=[r[metric] for r in subset]
            out.append({'generator':'M3','fit_model':'M4','replicate':REP,'balloon_bin':label,
                        'metric':metric,'observed':obs[metric],
                        'ppc_mean':float(np.mean(v)),'ppc_q025':ref.quantile(v,.025),
                        'ppc_q975':ref.quantile(v,.975),'n_ppc_paths':PATHS})
    return out


def run_cross_ppc(observed, w, t):
    """Use the original M4 posterior on the first Par4-generated cohort.

    Arrays have dimensions iteration, chain, subject. The same selected
    draw-chain pair supplies all 60 individual parameter vectors.
    """
    import random
    from src.recovery.fixed_target_simulator import Truth, simulate_balloon
    assert w.shape==t.shape==(1000,4,N)
    assert np.all(w>0) and np.all(t>0)
    seed=stable_seed(SEED,'M3','M4',REP,'draw_indices')
    choices=np.random.default_rng(seed).choice(4000,PATHS,replace=False).tolist()
    grouped=[];persons=[];balloons=[];levels=[];bins=[]
    for pathid,index in enumerate(choices,1):
        di,ci=divmod(index,4)
        eps=[]
        for sid in range(1,N+1):
            truth=Truth(sid,float(w[di,ci,sid-1]),float(t[di,ci,sid-1]),'cross_fit_m3generated')
            rc=random.Random(stable_seed(SEED,'M3','M4',pathid,sid,'decision'))
            rt=random.Random(stable_seed(SEED,'M3','M4',pathid,sid,'threshold'))
            for k in range(1,T+1):
                e=simulate_balloon(truth,k,rc,rt)
                eps.append((k,sid,e.pumps,e.explosion,e.threshold))
        assert len(eps)==N*T
        grouped.append(ref.stats(eps))
        persons.extend(ref.individual_rows(eps,'M3',pathid))
        balloons.extend(ref.by_balloon(eps,'M3',pathid))
        for l,row in ref.level_summary(eps).items():
            levels.append({'level':l,**row})
        for name,lo,hi in (('1-10',1,10),('11-20',11,20),('21-30',21,30)):
            bins.append({'bin':name,**period_stats(eps,lo,hi)})
    return dict(group=group_ppc(observed,grouped),subject=individual_ppc(observed,persons),
                balloon=balloon_ppc(observed,balloons),level=level_ppc(observed,levels),
                period=bin_ppc(observed,bins),selected_indices=choices,selection_seed=seed)
