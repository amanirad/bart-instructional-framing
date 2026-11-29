"""Cross-model predictive summaries for the prespecified synthetic replicate.

Group, subject, balloon, pump-level and ten-balloon-bin summaries retain the
same exposure denominators and quantile definitions as the study.
"""
import hashlib
import numpy as np
from src.posterior_predictive import synthetic_summary as ref

N, T, REP, PATHS, CAP = 60, 30, 1, 256, 128
SEED = 2026111401


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,parts)).encode()).digest()[:8], 'big')


def posterior_indices(names):
    assert names['shape_draw_chain_parameter'] == [2000,4,309]
    flatnames=names['flatnames']
    assert len(flatnames)==309 and len(set(flatnames))==309
    return {par: [flatnames.index('%s[%d]' % (par,s)) for s in range(1,N+1)]
            for par in ('phi','eta','gam','tau')}


def group_ppc(observed, group_summaries):
    out = []
    for row in ref.summaries(ref.stats(observed),group_summaries,'M4'):
        out.append({'generator':'M4','fit_model':'M3','replicate':REP,
                    **{k:v for k,v in row.items() if k != 'pilot_only'}})
    return out


def individual_ppc(observed, perpaths):
    obs = ref.individual_rows(observed,'M4',0)
    byperson = {i:[] for i in range(1,N+1)}
    for r in perpaths:
        byperson[r['subject_id']].append(r)
    out=[]
    for o in obs:
        sid=o['subject_id']; assert len(byperson[sid])==PATHS
        for metric in ('mean_pumps','total_bursts'):
            vals=[float(r[metric]) for r in byperson[sid]]
            out.append({'generator':'M4','fit_model':'M3','replicate':REP,'subject_id':sid,
                        'metric':metric,'observed':o[metric], 'ppc_mean':float(np.mean(vals)),
                        'ppc_q025':ref.quantile(vals,.025),'ppc_q975':ref.quantile(vals,.975),
                        'n_ppc_paths':PATHS})
    return out


def balloon_ppc(observed, perpaths):
    obs = ref.by_balloon(observed,'M4',0)
    byballoon={i:[] for i in range(1,T+1)}
    for r in perpaths:
        byballoon[r['balloon_index']].append(r)
    out=[]
    for o in obs:
        k=o['balloon_index']; assert len(byballoon[k])==PATHS
        for metric in ('mean_pumps','burst_rate'):
            vals=[float(r[metric]) for r in byballoon[k]]
            out.append({'generator':'M4','fit_model':'M3','replicate':REP,'balloon_index':k,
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
        out.append({'generator':'M4','fit_model':'M3','replicate':REP,'level':level,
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
            out.append({'generator':'M4','fit_model':'M3','replicate':REP,'balloon_bin':label,
                        'metric':metric,'observed':obs[metric],
                        'ppc_mean':float(np.mean(v)),'ppc_q025':ref.quantile(v,.025),
                        'ppc_q975':ref.quantile(v,.975),'n_ppc_paths':PATHS})
    return out


def run_cross_ppc(observed, param):
    """Use the original unpermuted M3 posterior for the M4-generated cohort."""
    from src.recovery import par4_simulator as sim
    for name in ('phi','eta','gam','tau'):
        val=param[name]
        assert val.shape==(2000,4,N) and np.isfinite(val).all() and np.all(val>0)
        if name=='phi':
            assert np.all(val<1)
    selectseed=stable_seed(SEED,'M4','M3',REP,'joint_draw_indices')
    choices=np.random.default_rng(selectseed).choice(8000,PATHS,replace=False).tolist()
    grouped=[]; persons=[]; balloons=[]; levels=[]; bins=[]
    for pid,flatindex in enumerate(choices,1):
        di,ci=divmod(flatindex,4)
        episode=[]
        for sid in range(1,N+1):
            theta=tuple(float(param[v][di,ci,sid-1]) for v in ('phi','eta','gam','tau'))
            rng=np.random.default_rng(stable_seed(SEED,'M4','M3',REP,pid,sid,'synthetic_choices_and_thresholds'))
            paths,online_ll=sim.simulate_subject(rng,theta,T,cap=CAP)
            ref.validate_m3_path(paths,theta,online_ll)
            assert len(paths)==T and [int(x[0]) for x in paths]==list(range(1,T+1))
            for balloon,pumps,burst,threshold in paths:
                episode.append((int(balloon),sid,int(pumps),int(burst),int(threshold)))
        assert len(episode)==N*T
        grouped.append(ref.stats(episode))
        persons.extend(ref.individual_rows(episode,'M4',pid))
        balloons.extend(ref.by_balloon(episode,'M4',pid))
        for lev,row in ref.level_summary(episode).items():
            levels.append({'level':lev,**row})
        for label,lo,hi in (('1-10',1,10),('11-20',11,20),('21-30',21,30)):
            bins.append({'bin':label,**period_stats(episode,lo,hi)})
    return dict(group=group_ppc(observed,grouped),subject=individual_ppc(observed,persons),
                balloon=balloon_ppc(observed,balloons),level=level_ppc(observed,levels),
                period=bin_ppc(observed,bins),selected_indices=choices,selection_seed=selectseed)
