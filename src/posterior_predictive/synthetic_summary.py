"""Common summary functions for the synthetic predictive checks.

An episode is (balloon, subject, attempted pumps, explosion, threshold).
Within a simulated cohort the same posterior draw is used for all subjects.
Continuation probabilities use encountered pump opportunities, including
voluntary stops and excluding unobserved decisions after a burst.
"""
import csv
import hashlib
import math
from pathlib import Path
import numpy as np

N = 60
B = 30
CAP = 128
CHECK_LEVELS = [1, 2, 3, 5, 7, 10, 20, 40, 60, 80, 100]


def input_rows(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def validate_balloon_rows(path):
    rows = input_rows(path)
    assert len(rows) == N * B, 'Expected 60*30 synthetic balloons'
    assert rows and set(('subjID', 'pumps', 'explosion')) <= rows[0].keys()
    output = []
    for i, row in enumerate(rows):
        sid, p, b = [int(row[key]) for key in ('subjID', 'pumps', 'explosion')]
        assert sid == i // B + 1 and 0 <= p <= CAP and b in (0, 1)
        assert p != CAP or b == 1
        output.append((i % B + 1, sid, p, b, 0))
    return output


def m4_index_metadata(meta):
    names = meta['flatnames']
    assert meta['shape_draw_chain_parameter'] == [1000, 4, 2105]
    assert len(names) == 2105 and len(set(names)) == 2105
    omega = [names.index('omega0[%s]' % sid) for sid in range(1, N + 1)]
    tau = [names.index('tau[%s]' % sid) for sid in range(1, N + 1)]
    assert omega == list(range(124, 184))
    assert tau == list(range(184, 244))
    return omega, tau


def softplus(x):
    return max(0.0, x) + math.log1p(math.exp(-abs(x)))


def stable_choice_ll(omega, tau, pumps, explosion):
    result = sum(-softplus(-tau * (omega - i)) for i in range(1, pumps + 1))
    if explosion == 0:
        result -= softplus(tau * (omega - (pumps + 1)))
    return result


def validate_m3_path(source, parameters, online_ll):
    phi, eta, gam, tau = [float(x) for x in parameters]
    n_success = n_pumps = 0
    result = 0.0
    assert len(source) == B
    for trial, pumps, explosion, threshold in source:
        assert 1 <= trial <= B and 1 <= threshold <= CAP
        assert (pumps == threshold if explosion else pumps < threshold)
        burst_belief = ((1 - phi) + eta * (n_pumps - n_success)) / (1 + eta * n_pumps)
        omega = -gam / math.log1p(-burst_belief)
        result += stable_choice_ll(omega, tau, pumps, explosion)
        n_success += pumps - explosion
        n_pumps += pumps
    assert abs(result - online_ll) < 1e-7, 'M3 online/offline conditional likelihood mismatch'


def stats(episodes):
    # A tuple is (balloon_index, subject_id, attempted_pumps, burst, threshold).
    assert len(episodes) == N * B
    pumps = [e[2] for e in episodes]
    bursts = [e[3] for e in episodes]
    cash_pumps = [e[2] for e in episodes if e[3] == 0]
    assert len(cash_pumps) + sum(bursts) == N * B
    return {'mean_pumps': sum(pumps)/(N*B),
            'total_pumps': sum(pumps),
            'total_bursts': sum(bursts),
            'burst_rate': sum(bursts)/(N*B),
            'total_cashouts': len(cash_pumps),
            'mean_cashout_pumps': sum(cash_pumps)/len(cash_pumps) if cash_pumps else None}


def level_summary(episodes):
    accum = {lev: [0, 0] for lev in CHECK_LEVELS}
    for _,_,p,b,_ in episodes:
        for lev in CHECK_LEVELS:
            if lev <= p or (b == 0 and lev == p + 1):
                accum[lev][0] += 1
                accum[lev][1] += int(lev <= p)
    return {lev: {'exposures': pair[0], 'continued': pair[1],
                  'p_continue': pair[1]/pair[0] if pair[0] else None}
            for lev,pair in accum.items()}


def individual_rows(episodes, model, path_index):
    output = []
    for sid in range(1,N+1):
        rows = episodes[(sid-1)*B:sid*B]
        assert len(rows) == B and all(e[1] == sid for e in rows)
        nburst = sum(e[3] for e in rows)
        output.append({'generator': model, 'ppc_draw': path_index, 'subject_id': sid,
                       'mean_pumps': sum(e[2] for e in rows)/B,
                       'total_bursts': nburst,
                       'total_cashouts': B-nburst})
    return output


def by_balloon(episodes, model, path_index):
    output = []
    for trial in range(1, B+1):
        these = [e for e in episodes if e[0] == trial]
        assert len(these) == N
        output.append({'generator': model, 'ppc_draw': path_index,
                       'balloon_index': trial,
                       'mean_pumps': sum(e[2] for e in these)/N,
                       'burst_rate': sum(e[3] for e in these)/N})
    return output


def quantile(values, q):
    return float(np.quantile(np.asarray(values, dtype=float), q))


def summaries(observed, ppc, model):
    result = []
    keys = ('mean_pumps', 'total_pumps', 'total_bursts', 'burst_rate', 'total_cashouts', 'mean_cashout_pumps')
    for key in keys:
        vals = [d[key] for d in ppc]
        assert all(v is not None and math.isfinite(float(v)) for v in vals)
        o = observed[key]
        result.append({'generator':model, 'metric':key, 'observed':o,
                       'ppc_mean':float(np.mean(vals)), 'ppc_sd':float(np.std(vals, ddof=1)),
                       'ppc_q025':quantile(vals,.025), 'ppc_q975':quantile(vals,.975),
                       'n_ppc_paths':len(vals), 'pilot_only':1})
    return result


def deterministic_seed(*args):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,args)).encode()).digest()[:8], 'big')
