"""Aggregate the saved own-generator predictive checks over ten replicates."""
import numpy as np
import math

METRICS = ('mean_pumps','total_pumps','total_bursts','burst_rate',
           'total_cashouts','mean_cashout_pumps')


MODELS=('M3','M4')


N_REPS=10


N_PATHS=256


def assert_close(a,b,atol=1e-9):
    assert math.isfinite(float(a)) and math.isfinite(float(b))
    assert abs(float(a)-float(b)) <= atol, (a,b)


def parse_num(value,nullable=False):
    if value is None or str(value).strip() in ('','None','nan'):
        if nullable:return None
        raise ValueError('Unexpected missing numeric value')
    x=float(value)
    assert np.isfinite(x), ('nonfinite',value)
    return x


def index_unique(records,columns):
    out={}
    for r in records:
        key=tuple(r[k] for k in columns)
        assert key not in out, ('Duplicate CSV key',columns,key)
        out[key]=r
    return out


def build_statistics(data):
    source=data['tables']
    des=source['Table_G2_source_descriptives.csv'][1]
    group=source['Table_G2_group_ppc_by_replicate.csv'][1]
    subject=source['Table_G2_subject_ppc_by_replicate.csv'][1]
    balloon=source['Table_G2_balloon_index_ppc.csv'][1]
    level=source['Table_G2_pump_index_ppc.csv'][1]
    descriptors=index_unique(des,('generator','replicate'))
    groups=index_unique(group,('generator','replicate','metric'))
    subjects=index_unique(subject,('generator','replicate','subject_id','metric'))
    balloons=index_unique(balloon,('generator','replicate','balloon_index','metric'))
    levels=index_unique(level,('generator','replicate','level'))
    assert len(descriptors)==20 and len(groups)==120 and len(subjects)==2400
    assert len(balloons)==1200 and len(levels)==220
    assert set(descriptors)=={(m,str(i)) for m in MODELS for i in range(1,11)}
    for model in MODELS:
        for rep in range(1,11):
            key=(model,str(rep))
            d=descriptors[key]
            assert int(d['n_subjects'])==60 and int(d['n_balloons'])==30
            for metric in METRICS:
                r=groups[(*key,metric)]
                assert int(r['n_ppc_paths'])==N_PATHS
                for field in ('observed','ppc_mean','ppc_sd','ppc_q025','ppc_q975'):
                    parse_num(r[field])
                assert parse_num(r['ppc_sd'])>=0
                assert parse_num(r['ppc_q025'])<=parse_num(r['ppc_q975'])
                assert_close(r['observed'],d[metric])
            for sid in range(1,61):
                for metric in ('mean_pumps','total_bursts'):
                    r=subjects[(*key,str(sid),metric)]
                    assert int(r['n_ppc_paths'])==N_PATHS
                    assert parse_num(r['ppc_q025'])<=parse_num(r['ppc_q975'])
            for b in range(1,31):
                for metric in ('mean_pumps','burst_rate'):
                    r=balloons[(*key,str(b),metric)]
                    assert int(r['n_ppc_paths'])==N_PATHS
            selected=[r for k,r in levels.items() if k[:2]==key]
            assert len(selected)==11
            for r in selected:
                exposed=int(r['observed_exposures'])
                continued=int(r['observed_continued'])
                assert 0<=continued<=exposed<=1800
                assert int(r['n_ppc_paths_total'])==N_PATHS
                valid=int(r['n_ppc_paths_with_exposure'])
                assert 0<=valid<=N_PATHS
                if exposed:
                    assert_close(r['observed_p_continue'],continued/exposed,1e-8)
                else:
                    assert parse_num(r['observed_p_continue'],nullable=True) is None
                if valid:
                    assert parse_num(r['ppc_q025'])<=parse_num(r['ppc_q975'])
                    assert parse_num(r['ppc_mean_p_continue']) is not None
                else:
                    assert parse_num(r['ppc_mean_p_continue'],nullable=True) is None
    qa_lookup={(r['model'],int(r['replicate'])):r for r in data['qa_reps']}
    for model in MODELS:
        for rep in range(1,11):
            q=qa_lookup[(model,rep)]
            g=groups[(model,str(rep),'mean_pumps')]
            b=groups[(model,str(rep),'total_bursts')]
            assert_close(g['observed'],q['observed_mean_pumps'])
            assert_close(g['ppc_mean'],q['predictive_mean_pumps'])
            assert_close(b['observed'],q['observed_bursts'])
            assert_close(b['ppc_mean'],q['predictive_mean_bursts'])
            assert ((parse_num(g['observed'])<parse_num(g['ppc_q025']) or parse_num(g['observed'])>parse_num(g['ppc_q975']))
                    == (str(q['mean_pumps_outside_95']).lower() in ('true','1')))
    summary=[];details=[]
    for model in MODELS:
        for metric in METRICS:
            rs=[groups[(model,str(rep),metric)] for rep in range(1,11)]
            observed=np.array([parse_num(r['observed']) for r in rs])
            pred=np.array([parse_num(r['ppc_mean']) for r in rs])
            outside=np.array([(o<parse_num(r['ppc_q025']) or o>parse_num(r['ppc_q975'])) for o,r in zip(observed,rs)])
            summary.append({'model':model,'metric':metric,
                'observed_mean':float(observed.mean()), 'observed_sd_between_reps':float(observed.std(ddof=1)),
                'ppc_mean_of_replication_means':float(pred.mean()),
                'mean_observed_minus_ppc':float((observed-pred).mean()),
                'mean_absolute_observed_minus_ppc':float(np.abs(observed-pred).mean()),
                'n_replications_outside_pointwise_95':int(outside.sum()),'n_replicates':10,
                'n_ppc_paths_per_replicate':256})
            for rep,r in enumerate(rs,1):
                details.append({'model':model,'replicate':rep,'metric':metric,
                    'observed':r['observed'],'ppc_mean':r['ppc_mean'],'ppc_q025':r['ppc_q025'],
                    'ppc_q975':r['ppc_q975'],'outside_pointwise_95':bool(outside[rep-1])})
    summary_by={(x['model'],x['metric']):x for x in summary}
    for model in MODELS:
        expected=data['qa_result']['descriptive_results'][model]
        assert_close(summary_by[(model,'mean_pumps')]['mean_observed_minus_ppc'], expected['mean_observed_minus_predicted_pumps'], 1e-9)
        assert_close(summary_by[(model,'total_bursts')]['mean_observed_minus_ppc'], expected['mean_observed_minus_predicted_bursts'], 1e-9)
        assert summary_by[(model,'mean_pumps')]['n_replications_outside_pointwise_95']==expected['mean_pumps_outside_95']
        assert summary_by[(model,'total_bursts')]['n_replications_outside_pointwise_95']==expected['bursts_outside_95']
    return {'summary':summary,'details':details,'by_summary':summary_by,
            'groups':groups,'subjects':subjects,'balloons':balloons,'levels':levels,
            'source':data}
