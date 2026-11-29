"""Prepare identical chronological decision records for the two Stan models."""
from pathlib import Path
import numpy as np
from src.prediction.inputs import load_trials, file_sha256


def stan_data(path, n_balloons, *, subject_ids=None):
    """Use the study's processed coding: explosion=1 denotes a burst.

    The supplied file must already represent the intended condition and
    chronological training or full-session block. Do not reconstruct or
    correct records in a fitting script.
    """
    ids, pumps, burst = load_trials(path, n_balloons, subject_ids=subject_ids)
    return dict(N=len(ids), T=n_balloons, P=129,
                Tsubj=[n_balloons]*len(ids), pumps=pumps.tolist(),
                explosion=burst.tolist())


def checked_output(path, root):
    """Require a new output location, outside the tracked result directories."""
    path, root = Path(path).resolve(), Path(root).resolve()
    if path.exists() or (root in path.parents and root/'outputs' not in path.parents):
        raise ValueError('Use a new output path outside the tracked study files')
    return path


def expected_input(path, expected_sha256):
    actual = file_sha256(path)
    if actual != expected_sha256:
        raise ValueError('Input hash differs from the approved source')
    return actual
