"""Read the original corrected trial format and derive paired behavioral summaries.

Monetary reconstruction is excluded pending verification of the payout rule
and reconciliation with the original participant earnings records.
"""
from __future__ import annotations
from collections import defaultdict
import csv
import io
import math
from src.behavioral.paired import paired_test

NEEDED = {'participant_id', 'condition', 'trial_index', 'pumps_raw', 'outcome_raw'}


EXPECTED_PUMPS = {'A': 79634, 'B': 63711}


EXPECTED_BURSTS = {'A': 844, 'B': 648}


METRICS = (
    ('bursts_per_30', 'Bursts per 30 balloons'),
    ('mean_pumps_per_balloon', 'Mean pumps per balloon'),
    ('first10_mean_pumps', 'Mean pumps, balloons 1–10'),
    ('middle10_mean_pumps', 'Mean pumps, balloons 11–20'),
    ('last10_mean_pumps', 'Mean pumps, balloons 21–30'),
)


def load_trial_csv(blob: bytes, *, source_label: str) -> tuple[dict, tuple]:
    """Parse trial records with uniqueness and full person/condition checks."""
    try:
        handle = io.StringIO(blob.decode('utf-8-sig'), newline='')
        reader = csv.DictReader(handle)
        columns = tuple(reader.fieldnames or ())
        if not NEEDED.issubset(columns):
            raise ValueError('Expected trial columns missing')
        records = {}
        for row in reader:
            condition = row['condition']
            sid, trial = int(row['participant_id']), int(row['trial_index'])
            pumps, outcome = int(row['pumps_raw']), int(row['outcome_raw'])
            if condition not in ('A', 'B') or not 1 <= sid <= 60 or not 1 <= trial <= 30:
                raise ValueError('Unexpected subject, condition or balloon index')
            if pumps < 0 or outcome not in (0, 1):
                raise ValueError('Invalid pump/outcome value')
            key = (condition, sid, trial)
            if key in records:
                raise ValueError('Duplicate subject-condition-balloon')
            records[key] = dict(row)
        if len(records) != 3600:
            raise ValueError(f'{source_label}: expected 3600 trials, got {len(records)}')
        expected = {(c, i, k) for c in 'AB' for i in range(1, 61) for k in range(1, 31)}
        if set(records) != expected:
            raise ValueError(f'{source_label}: missing participant-condition-balloon tuples')
        return records, columns
    except (TypeError, UnicodeError, csv.Error) as exc:
        raise ValueError(f'{source_label}: CSV parsing failed') from exc


def compute(records):
    """Use the original five paired outcomes without reconstructing earnings."""
    by_id = defaultdict(dict)
    for (condition,sid,trial),row in records.items():
        pumps, outcome = int(row['pumps_raw']), int(row['outcome_raw'])
        if pumps>128 or (pumps==0 and outcome==0) or (pumps==128 and outcome==1):
            raise ValueError('Invalid corrected trial')
        by_id[(condition,sid)][trial] = (pumps,outcome)
    subject_stats = []
    for sid in range(1,61):
        for condition in ('A','B'):
            x = [by_id[(condition,sid)][t] for t in range(1,31)]
            pumps = [p for p,y in x]
            subject_stats.append(dict(participant_id=sid,condition=condition,
                bursts_per_30=sum(y==0 for p,y in x),mean_pumps_per_balloon=sum(pumps)/30,
                first10_mean_pumps=sum(pumps[:10])/10,middle10_mean_pumps=sum(pumps[10:20])/10,
                last10_mean_pumps=sum(pumps[20:])/10))
    lookup = {(r['condition'],r['participant_id']):r for r in subject_stats}
    paired = {key:paired_test([lookup['A',sid][key] for sid in range(1,61)],
                              [lookup['B',sid][key] for sid in range(1,61)]) for key,_ in METRICS}
    for condition in ('A','B'):
        assert sum(int(r['pumps_raw']) for (c,_,_),r in records.items() if c==condition)==EXPECTED_PUMPS[condition]
        assert sum(int(r['outcome_raw'])==0 for (c,_,_),r in records.items() if c==condition)==EXPECTED_BURSTS[condition]
    assert math.isclose(paired['bursts_per_30']['mean_paired_A_minus_B'], 196/60,abs_tol=1e-11)
    assert math.isclose(paired['mean_pumps_per_balloon']['mean_paired_A_minus_B'],8.84611111111111,abs_tol=1e-11)
    return paired, subject_stats
