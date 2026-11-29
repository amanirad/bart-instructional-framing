"""Validate condition-specific chronological trial data and posterior axes."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_trials(path, n_balloons=30, *, subject_ids=None):
    """Load processed data; explosion=1 is a burst, 0 is a cashout.

    Row order within each subject is the chronological order. The caller
    must establish that ordering and linkage from the experimental records.
    No correction, recoding or participant matching is done here.
    """
    frame = pd.read_csv(path)
    if set(frame.columns) != {'subjID', 'pumps', 'explosion'}:
        raise ValueError('Expected subjID, pumps, explosion only')
    for name in frame.columns:
        values = pd.to_numeric(frame[name], errors='raise').to_numpy()
        if not np.isfinite(values).all() or np.any(values != np.floor(values)):
            raise ValueError(f'Noninteger or nonfinite {name}')
        frame[name] = values.astype(np.int64)
    p = frame.pumps.to_numpy(); e = frame.explosion.to_numpy()
    if np.any((p < 0) | (p > 128)) or not np.isin(e,[0,1]).all():
        raise ValueError('Invalid pump count or explosion code')
    if np.any((e == 1) & (p == 0)) or np.any((e == 0) & (p == 128)):
        raise ValueError('Invalid processed choice path')
    ids = np.sort(frame.subjID.unique())
    expected = np.arange(1,61) if subject_ids is None else np.asarray(subject_ids)
    if expected.shape != (60,) or len(np.unique(expected)) != 60 or not np.array_equal(ids, expected):
        raise ValueError('Subject IDs differ from the declared ordered cohort')
    groups = [frame.loc[frame.subjID == sid, ['pumps','explosion']].to_numpy() for sid in ids]
    if any(g.shape != (n_balloons,2) for g in groups):
        raise ValueError(f'Require {n_balloons} ordered balloons per subject')
    arr = np.stack(groups)
    return ids, arr[:,:,0], arr[:,:,1]


def load_draws(path, ids, parameters):
    """Read a validated adapter export, not a raw sampler archive.

    Axes are chain, draw, subject, parameter. Parameter and subject labels
    must match the requested order exactly. No implicit reshaping occurs.
    """
    with np.load(path, allow_pickle=False) as source:
        if set(source.files) != {'draws','subject_ids','parameter_names'}:
            raise ValueError('Expected draws, subject_ids, parameter_names')
        draws = np.asarray(source['draws'], dtype=float)
        if not np.array_equal(source['subject_ids'], ids):
            raise ValueError('Posterior subject order mismatch')
        if tuple(source['parameter_names'].tolist()) != tuple(parameters):
            raise ValueError('Posterior parameter order mismatch')
    if (draws.ndim != 4 or draws.shape[0] != 4 or draws.shape[1] < 2
            or draws.shape[1] % 2 or draws.shape[2:] != (len(ids),len(parameters))
            or not np.isfinite(draws).all()):
        raise ValueError('Invalid posterior shape or values')
    return draws
