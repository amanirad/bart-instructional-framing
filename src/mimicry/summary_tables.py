"""Group comparisons and pointwise coverage for the two cross-fit directions."""
import math

METRICS = ('mean_pumps', 'total_pumps', 'total_bursts', 'burst_rate',
           'total_cashouts', 'mean_cashout_pumps')


def fnum(value):
    return float(value) if value not in ('', None) else None


def checked_coverage(table, observed='observed'):
    hit, outside, undefined = 0, 0, 0
    for row in table:
        obs, lo, hi = (fnum(row.get(n)) for n in
                       (observed, 'ppc_q025', 'ppc_q975'))
        if obs is None or lo is None or hi is None:
            undefined += 1
            continue
        assert all(math.isfinite(x) for x in (obs, lo, hi)) and lo <= hi
        hit += int(lo <= obs <= hi)
        outside += int(not(lo <= obs <= hi))
    return {'inside': hit, 'outside': outside, 'undefined': undefined,
            'total': len(table)}


def make_rows(evidence):
    both, cov = [], []
    for case in evidence['cases']:
        gen, fitted = case['spec']['generator'], case['spec']['fitted']
        for metric in METRICS:
            row = case['comparison'][metric]
            obs = float(row['observed'])
            selfmean = float(row['{}_self_fit_ppc_mean'.format(gen.lower())])
            crossmean = float(row['{}_cross_fit_ppc_mean'.format(fitted.lower())])
            slo = float(row['{}_self_fit_ppc_q025'.format(gen.lower())])
            shi = float(row['{}_self_fit_ppc_q975'.format(gen.lower())])
            clo = float(row['{}_cross_fit_ppc_q025'.format(fitted.lower())])
            chi = float(row['{}_cross_fit_ppc_q975'.format(fitted.lower())])
            both.append({'generator': gen, 'fitted_cross_model': fitted,
                         'replicate': 1, 'metric': metric, 'observed': obs,
                         'self_ppc_mean': selfmean, 'self_ppc_q025': slo, 'self_ppc_q975': shi,
                         'cross_ppc_mean': crossmean, 'cross_ppc_q025': clo,
                         'cross_ppc_q975': chi,
                         'self_observed_inside_95': int(slo <= obs <= shi),
                         'cross_observed_inside_95': int(clo <= obs <= chi),
                         'observed_minus_self_mean': obs - selfmean,
                         'observed_minus_cross_mean': obs - crossmean})
        for suff, field in (
            ('Group_PPC', 'observed'), ('Subject_PPC', 'observed'),
            ('Balloon_PPC', 'observed'), ('Period_Bins', 'observed'),
            ('Level_PPC', 'observed_p_continue')):
            result = checked_coverage(case['tables'][suff]['rows'], observed=field)
            cov.append({'generator': gen, 'fitted_cross_model': fitted,
                        'replicate': 1, 'table': suff, **result})
    return both, cov
