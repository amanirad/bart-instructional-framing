"""Verify complete synthetic trajectories and their archived fitting prefixes."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'data' / 'synthetic'


def read(path):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def validate(model, full_length):
    root = ROOT / model
    truths = read(root / 'generating_parameters.csv')
    assert sorted(int(r['subjID']) for r in truths) == list(range(1, 61))
    total = 0
    for rep in range(1, 11):
        folder = root / f'rep_{rep:02d}'
        full = read(folder / 'simulated_full_with_thresholds.csv')
        assert len(full) == 60 * full_length
        trial_key = 'trial_index' if model == 'par4' else 'balloon_index'
        keys = {(int(r['subjID']), int(r[trial_key])) for r in full}
        assert keys == {(i, t) for i in range(1, 61) for t in range(1, full_length + 1)}
        for row in full:
            pump, burst, threshold = (int(row[k]) for k in ('pumps', 'explosion', 'burst_threshold'))
            assert 1 <= threshold <= 128 and burst in (0, 1)
            assert (pump == threshold if burst else 0 <= pump < threshold)
        stem = 'bart_par4_n' if model == 'par4' else 'bart_m4_n'
        for path in folder.glob(stem + '*.csv'):
            n = int(path.stem[-3:])
            expected = [(r['subjID'], r['pumps'], r['explosion']) for r in full if int(r[trial_key]) <= n]
            observed = [(r['subjID'], r['pumps'], r['explosion']) for r in read(path)]
            assert len(expected) == 60*n and observed == expected, path
        total += len(full)
    print(f'{model}: 10 trajectories, 60 generating vectors, {total:,} balloon records; PASS')
    return total


if __name__ == '__main__':
    validate('par4', 200)
    validate('fixed_target', 30)
