"""Read saved posterior arrays without changing the original sample order."""
import json
import numpy as np
from src.posterior_predictive.synthetic_summary import m4_index_metadata
from src.mimicry.fixed_target_to_par4 import posterior_indices

PAR4 = ('phi', 'eta', 'gam', 'tau')


def permuted_par4(path, n_draws):
    with np.load(path, allow_pickle=False) as archive:
        result = {key: np.array(archive[key], dtype=float, copy=True) for key in PAR4}
    for key, values in result.items():
        if (values.shape != (n_draws, 60) or not np.isfinite(values).all()
                or np.any(values <= 0) or (key == 'phi' and np.any(values >= 1))):
            raise ValueError(f'Unexpected permuted Par4 posterior: {key}')
    return result


def unpermuted(path, metadata_path, model):
    """Use the original Stan scalar labels, rather than guessing indices.

    Each returned array has iteration, chain, subject axes. Keep those axes
    when selecting a joint draw across participants in a predictive path.
    """
    meta = json.loads(metadata_path.read_text())
    if model == 'M4':
        w, t = m4_index_metadata(meta)
        positions = {'omega0': w, 'tau': t}
        shape = (1000, 4, 2105)
    elif model == 'M3':
        positions = posterior_indices(meta)
        shape = (2000, 4, 309)
    else:
        raise ValueError('Expected M3 or M4')
    with np.load(path, allow_pickle=False) as archive:
        raw = archive['draws']
        if raw.shape != shape or not np.isfinite(raw).all():
            raise ValueError('Unexpected unpermuted posterior tensor')
        result = {name: np.take(raw, ix, axis=2) for name, ix in positions.items()}
    for key, values in result.items():
        if np.any(values <= 0) or (key == 'phi' and np.any(values >= 1)):
            raise ValueError(f'Invalid parameter support: {key}')
    return result
