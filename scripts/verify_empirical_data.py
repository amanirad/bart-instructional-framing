"""Check the experimental trial grid and its correspondence to the model inputs."""
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'data' / 'empirical'


def read(path, fields):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != fields:
            raise ValueError('Unexpected experimental data columns')
        rows = list(reader)
    if any(set(row) != set(fields) or any(v is None for v in row.values()) for row in rows):
        raise ValueError('Malformed experimental record')
    return rows


def integer(value):
    if not value.isascii() or not value.isdigit():
        raise ValueError('Expected an unsigned integer field')
    return int(value)


def main():
    fields = ('participant_id', 'condition', 'trial_index', 'pumps_raw', 'outcome_raw')
    trial_rows = read(ROOT / 'trials.csv', fields)
    expected = {(c, i, t) for c in 'AB' for i in range(1, 61) for t in range(1, 31)}
    records = {}
    for row in trial_rows:
        i, t, p, outcome = [integer(row[k]) for k in ('participant_id', 'trial_index', 'pumps_raw', 'outcome_raw')]
        key = (row['condition'], i, t)
        if key not in expected or key in records:
            raise ValueError('Invalid or duplicate participant-condition-trial index')
        if outcome not in (0, 1) or not 0 <= p <= 128 or (p == 0 and outcome == 0) or (p == 128 and outcome == 1):
            raise ValueError('Invalid pump count or outcome')
        records[key] = (p, 1-outcome)
    if set(records) != expected:
        raise ValueError('Incomplete experimental trial grid')
    for c, offset, totals in [('A', 0, (79634, 844)), ('B', 60, (63711, 648))]:
        model = read(ROOT / ('condition_' + c + '.csv'), ('subjID', 'pumps', 'explosion'))
        # Model indices are preserved; count trials in their stored order for each person.
        counts = defaultdict(int)
        if len(model) != 1800:
            raise ValueError('Unexpected number of model records')
        for row in model:
            i, p, burst = [integer(row[k]) for k in ('subjID', 'pumps', 'explosion')]
            sid = i-offset
            counts[sid] += 1
            if records.get((c, sid, counts[sid])) != (p, burst):
                raise ValueError('Model input differs from experimental trial')
        if counts != {i: 30 for i in range(1,61)}:
            raise ValueError('Incomplete model input')
        observed = [v for k,v in records.items() if k[0] == c]
        if (sum(p for p,b in observed), sum(b for p,b in observed)) != totals:
            raise ValueError('Experimental totals differ')
        print(f'Condition {c}: 60 participants, 1800 trials, model input correspondence PASS')
    sessions = read(ROOT / 'session_order.csv', ('participant_id', 'sequence_code', 'sequence',
                    'bursts_A', 'cashouts_A', 'bursts_B', 'cashouts_B'))
    earnings = read(ROOT / 'earnings.csv', ('participant_id', 'earnings_A', 'earnings_B'))
    ids = list(range(1, 61))
    if [integer(r['participant_id']) for r in sessions] != ids or [integer(r['participant_id']) for r in earnings] != ids:
        raise ValueError('Participant-level tables do not match the study index')
    sequence_counts = defaultdict(int)
    for row in sessions:
        sid = integer(row['participant_id'])
        code = integer(row['sequence_code'])
        if code not in (1, 2) or row['sequence'] != ('AB' if code == 1 else 'BA'):
            raise ValueError('Invalid sequence')
        sequence_counts[code] += 1
        for c in 'AB':
            burst = sum(records[c, sid, t][1] for t in range(1, 31))
            if integer(row['bursts_' + c]) != burst or integer(row['cashouts_' + c]) != 30 - burst:
                raise ValueError('Participant outcome counts differ from the trial table')
    if sequence_counts != {1: 30, 2: 30}:
        raise ValueError('Unexpected sequence counts')
    for c, total in [('A', 2375900), ('B', 2147550)]:
        values = [integer(r['earnings_' + c]) for r in earnings]
        if sum(values) != total or any(v % 50 for v in values):
            raise ValueError('Unexpected recorded earnings')
    print('Empirical data: 3600 trials, 60 paired session and earnings records; PASS')


if __name__ == '__main__':
    main()
