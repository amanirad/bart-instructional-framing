"""Draw-wise initial-policy correspondence for the two synthetic cross-fits."""
import csv
import json
import math
from pathlib import Path

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames, 'Missing CSV header: ' + str(path)
        rows = list(reader)
    return rows


def ids(rows, field='subjID'):
    result = [int(row[field]) for row in rows]
    assert len(result) == 60 and sorted(result) == list(range(1, 61)), (
        'Expected exactly one row for each synthetic subject 1..60', field)
    return result


def posterior_summary(draw):
    import numpy as np
    x = np.asarray(draw, dtype=float).reshape(-1)
    assert x.size in (4000,8000) and np.all(np.isfinite(x))
    a,b,c = np.quantile(x, [0.025, 0.5, 0.975])
    return {'mean': float(np.mean(x)), 'median': float(b),
            'q025': float(a), 'q975': float(c)}


def get_series(draws, index, name):
    import numpy as np
    v = np.asarray(draws[:,:,index[name]], dtype=float).reshape(-1)
    assert np.isfinite(v).all(), ('Nonfinite posterior sample', name)
    return v


def validate_summary(summary, stats, family, sid):
    row = summary[(family,sid)]
    for key, col in [('mean','posterior_mean'), ('median','median'),
                     ('q025','q025'),('q975','q975')]:
        if not math.isclose(float(row[col]), stats[key], abs_tol=1e-8, rel_tol=1e-8):
            raise AssertionError('Posterior summary mismatch: {}, subject {}, {}'.format(family,sid,key))


def add_param(row, name, data):
    for term in ('mean','median','q025','q975'):
        row[name + '_posterior_' + term] = data[term]


def cross_parameter_tables(evidence):
    """Compute draw-wise transformed policy proxies and marginal intervals."""
    import numpy as np
    m = evidence['paths']
    with np.load(str(m['m4_fitted_m3_posterior']), allow_pickle=False) as obj:
        m3_draws = obj['draws']
    with np.load(str(m['m3_fitted_m4_posterior']), allow_pickle=False) as obj:
        m4_draws = obj['draws']
    assert m3_draws.shape == (2000,4,309)
    assert m4_draws.shape == (1000,4,2105)
    m3_index = {n:i for i,n in enumerate(read_json(m['m4_fitted_m3_flatnames'])['flatnames'])}
    m4_index = {n:i for i,n in enumerate(read_json(m['m3_fitted_m4_flatnames'])['flatnames'])}
    rows43, rows34 = [], []
    summary3 = {(r['parameter'],int(r['subjID'])):r for r in read_csv(m['m4_fitted_m3_summary'])}
    summary4 = {(r['parameter'],int(r['subjID'])):r for r in read_csv(m['m3_fitted_m4_summary'])}
    assert len(summary3) == 240 and len(summary4) == 120
    checks = 0

    for sid in range(1,61):
        truth4 = evidence['true_m4'][sid]
        row = {'generator': 'M4', 'fitted_model':'M3', 'replicate':1, 'subjID':sid,
               'true_omega0':float(truth4['omega0']), 'true_tau':float(truth4['tau']),
               'eta_true': 'NOT_DEFINED_IN_M4'}
        group = {}
        for name in ('phi','eta','gam','tau'):
            x = get_series(m3_draws,m3_index,'{}[{}]'.format(name,sid))
            s = posterior_summary(x)
            validate_summary(summary3,s,name,sid)
            checks += 4
            group[name] = x
            add_param(row,name,s)
        assert np.all((group['phi'] > 0) & (group['phi'] < 1))
        assert np.all(group['gam'] > 0) and np.all(group['tau'] > 0) and np.all(group['eta'] >= 0)
        # Crucial: draw-wise transform preserves phi-gamma posterior dependence.
        omega = -group['gam'] / np.log(group['phi'])
        assert np.all(np.isfinite(omega)) and np.all(omega > 0)
        add_param(row, 'omega0_initial_policy_proxy', posterior_summary(omega))
        rows43.append(row)

        truth3 = evidence['true_m3'][sid]
        truth_omega = -float(truth3['gam'])/math.log(float(truth3['phi']))
        assert math.isfinite(truth_omega) and truth_omega > 0
        row = {'generator':'M3', 'fitted_model':'M4', 'replicate':1,'subjID':sid,
               'true_phi':float(truth3['phi']), 'true_eta':float(truth3['eta']),
               'true_gam':float(truth3['gam']), 'true_tau':float(truth3['tau']),
               'true_omega0_initial_policy_proxy':truth_omega}
        for name in ('omega0','tau'):
            x = get_series(m4_draws,m4_index,'{}[{}]'.format(name,sid))
            assert np.all(x > 0)
            s = posterior_summary(x)
            validate_summary(summary4,s,name,sid)
            checks += 4
            add_param(row,name,s)
        rows34.append(row)
    assert checks == (240+120)*4
    return rows43, rows34, {'marginal_posterior_summary_scalar_checks':checks,
                            'm3_posterior_draws_per_subject':8000,
                            'm4_posterior_draws_per_subject':4000}


def paired_performance(label, truth, point, lo, hi):
    import numpy as np
    x = np.asarray(truth,dtype=float)
    y = np.asarray(point,dtype=float)
    lower = np.asarray(lo,dtype=float)
    upper = np.asarray(hi,dtype=float)
    assert x.shape == y.shape == lower.shape == upper.shape == (60,)
    assert np.all(np.isfinite(x)) and np.all(lower <= y) and np.all(y <= upper)
    corr = float(np.corrcoef(x,y)[0,1]) if min(np.std(x),np.std(y)) > 0 else None
    return {'comparison':label, 'n_subjects':60, 'pearson_r_descriptive':corr,
            'mean_signed_difference_fitted_minus_generator':float(np.mean(y-x)),
            'mean_absolute_difference':float(np.mean(np.abs(y-x))),
            'root_mean_square_difference':float(np.sqrt(np.mean((y-x)**2))),
            'true_in_cross_model_marginal_95_interval_count':int(np.sum((x>=lower)&(x<=upper))),
            'note':'Wrong-model posterior correspondence; NOT parameter recovery or predictive model selection'}


def compare_rows(rows43, rows34):
    out=[]
    for source, prefix, truth, label in (
        (rows43,'omega0_initial_policy_proxy','true_omega0','M4 generated: omega0 vs M3 initial-policy proxy'),
        (rows43,'tau','true_tau','M4 generated: tau vs M3 fitted tau'),
        (rows34,'omega0','true_omega0_initial_policy_proxy','M3 generated: initial-policy proxy vs M4 omega0'),
        (rows34,'tau','true_tau','M3 generated: tau vs M4 fitted tau')
    ):
        out.append(paired_performance(label,
            [r[truth] for r in source],
            [r[prefix+'_posterior_median'] for r in source],
            [r[prefix+'_posterior_q025'] for r in source],
            [r[prefix+'_posterior_q975'] for r in source]))
    return out


def individual_ppc_rows(evidence):
    result=[]
    for direction, key in (('M3-generated/M4-fitted','g3_forward_subject'),
                           ('M4-generated/M3-fitted','g3_reverse_subject')):
        source=read_csv(evidence['paths'][key])
        for name in ('mean_pumps','total_bursts'):
            group=[r for r in source if r['metric']==name]
            assert len(group)==60
            ids(group,field='subject_id')
            for row in group:
                assert int(row['n_ppc_paths']) == 256
                result.append({'direction':direction,'subjID':int(row['subject_id']),
                               'metric':name,'observed':float(row['observed']),
                               'cross_ppc_mean':float(row['ppc_mean']),
                               'cross_ppc_q025':float(row['ppc_q025']),
                               'cross_ppc_q975':float(row['ppc_q975']),
                               'ppc_paths':256})
    assert len(result)==240
    return result
