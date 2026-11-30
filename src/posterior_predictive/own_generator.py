"""Own-generator posterior predictive analysis (G2).

We evaluate 256 complete paths per replicate and model. M3 posterior samples
are in the original permuted order; M4 retains the draw and chain axes.
The stable seed construction preserves the original random streams.
"""
import numpy as np
import random
from src.posterior_predictive import synthetic_summary as p

N_SUBJECTS = 60
N_BALLOONS = 30
PPC_DRAWS = 256
SEED_ROOT = 2026111303


def predicted_episode_path(model, index, trajectory_no, rep, sim, m3arrays, m4arrays, m4module):
    episodes = []
    for sid in range(1,N_SUBJECTS+1):
        if model == 'M3':
            params = [m3arrays[k][index,sid-1] for k in ('phi','eta','gam','tau')]
            rng = np.random.default_rng(p.deterministic_seed(SEED_ROOT,rep,model,trajectory_no,sid))
            rec, online_ll = sim.simulate_subject(rng,params,N_BALLOONS,cap=p.CAP)
            p.validate_m3_path(rec,params,online_ll)
            eps = [(trial,sid,pumps,burst,threshold) for trial,pumps,burst,threshold in rec]
        else:
            draw,chain = divmod(index,4)
            w,t = m4arrays
            truth = m4module.Truth(sid,float(w[draw,chain,sid-1]),float(t[draw,chain,sid-1]),'prior_consistent')
            rng1 = random.Random(p.deterministic_seed(SEED_ROOT,rep,model,trajectory_no,sid,'choice'))
            rng2 = random.Random(p.deterministic_seed(SEED_ROOT,rep,model,trajectory_no,sid,'threshold'))
            eps=[]
            for trial in range(1,N_BALLOONS+1):
                e=m4module.simulate_balloon(truth,trial,rng1,rng2)
                eps.append((trial,sid,e.pumps,e.explosion,e.threshold))
        episodes.extend(eps)
    assert len(episodes)==N_SUBJECTS*N_BALLOONS
    return episodes


def grouped_metric_summaries(model,rep,obs,predictive):
    rows = []
    for r in p.summaries(obs,predictive,model):
        rows.append({'generator':model,'replicate':rep,**{k:v for k,v in r.items() if k not in ('pilot_only',)},
                     'n_ppc_paths':PPC_DRAWS})
    return rows


def per_subject_ppc(model,rep, observed_rows, simulated_rows):
    bysubject={sid:[] for sid in range(1,N_SUBJECTS+1)}
    for row in simulated_rows:
        bysubject[row['subject_id']].append(row)
    output=[]
    for row in observed_rows:
        sid=row['subject_id']; pred=bysubject[sid]
        assert len(pred)==PPC_DRAWS
        for metric in ('mean_pumps','total_bursts'):
            vals=[float(r[metric]) for r in pred]
            output.append({'generator':model,'replicate':rep,'subject_id':sid,'metric':metric,
                           'observed':row[metric],'ppc_mean':float(np.mean(vals)),
                           'ppc_q025':p.quantile(vals,.025),'ppc_q975':p.quantile(vals,.975),
                           'n_ppc_paths':PPC_DRAWS})
    return output


def by_balloon_ppc(model,rep,obs,pred):
    grouped={i:[] for i in range(1,N_BALLOONS+1)}
    for r in pred:grouped[r['balloon_index']].append(r)
    output=[]
    for r in obs:
        b=r['balloon_index']; assert len(grouped[b])==PPC_DRAWS
        for metric in ('mean_pumps','burst_rate'):
            vals=[float(x[metric]) for x in grouped[b]]
            output.append({'generator':model,'replicate':rep,'balloon_index':b,'metric':metric,
                           'observed':r[metric],'ppc_mean':float(np.mean(vals)),
                           'ppc_q025':p.quantile(vals,.025),'ppc_q975':p.quantile(vals,.975),
                           'n_ppc_paths':PPC_DRAWS})
    return output


def by_level_ppc(model,rep,obs,pred):
    grouped={l:[] for l in p.CHECK_LEVELS}
    for r in pred:grouped[r['level']].append(r)
    output=[]
    for r in obs:
        level=r['level']; allr=grouped[level]
        assert len(allr)==PPC_DRAWS
        usable=[float(x['p_continue']) for x in allr if x['exposures']>0]
        output.append({'generator':model,'replicate':rep,'level':level,
                       'observed_exposures':r['exposures'],'observed_continued':r['continued'],
                       'observed_p_continue':r['p_continue'],
                       'ppc_mean_p_continue':float(np.mean(usable)) if usable else None,
                       'ppc_q025':p.quantile(usable,.025) if usable else None,
                       'ppc_q975':p.quantile(usable,.975) if usable else None,
                       'n_ppc_paths_total':PPC_DRAWS,'n_ppc_paths_with_exposure':len(usable),
                       'ppc_mean_exposures':float(np.mean([x['exposures'] for x in allr]))})
    return output


def run_replicate(rep, model, observed, m3arrays, m4arrays):
    """Calculate G2 summaries using joint posterior draws in their saved order.

    Observed records follow the episode convention in synthetic_summary.
    M3 uses 8,000 permuted joint draws; M4 uses 1,000 iterations by four
    chains. The caller supplies the original posterior arrays, rather than
    recreating them from marginal parameter summaries.
    """
    from src.recovery import par4_simulator as sim, fixed_target_simulator as m4module
    if rep not in range(1, 11) or model not in ('M3', 'M4'):
        raise ValueError('Invalid model or replication index')
    if model == 'M3':
        assert all(m3arrays[k].shape == (8000, 60) for k in ('phi','eta','gam','tau'))
    else:
        assert all(a.shape == (1000, 4, 60) for a in m4arrays)
    obs_stats=p.stats(observed)
    obs_subjects=p.individual_rows(observed,model,0)
    obs_balloons=p.by_balloon(observed,model,0)
    obs_levels=[{'generator':model,'ppc_draw':0,'level':l,**x} for l,x in p.level_summary(observed).items()]
    seed=p.deterministic_seed(SEED_ROOT,rep,model,'posterior_selection')
    choice=np.random.default_rng(seed).choice(8000 if model=='M3' else 4000,PPC_DRAWS,replace=False).tolist()
    groupstats=[];pred_subjects=[];pred_balloons=[];pred_levels=[]
    for j,ix in enumerate(choice,1):
        eps=predicted_episode_path(model,ix,j,rep,sim,m3arrays,m4arrays,m4module)
        groupstats.append(p.stats(eps))
        pred_subjects.extend(p.individual_rows(eps,model,j))
        pred_balloons.extend(p.by_balloon(eps,model,j))
        for level,v in p.level_summary(eps).items():
            pred_levels.append({'generator':model,'ppc_draw':j,'level':level,**v})
    return dict(group=grouped_metric_summaries(model,rep,obs_stats,groupstats),
                subject=per_subject_ppc(model,rep,obs_subjects,pred_subjects),
                balloon=by_balloon_ppc(model,rep,obs_balloons,pred_balloons),
                level=by_level_ppc(model,rep,obs_levels,pred_levels),
                selected_indices=choice, selection_seed=seed)
