"""Export labelled individual parameters for the conditional score scripts."""
import argparse
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fitting.inputs import checked_output, expected_input


def export(draws, names, parameters):
    """Input axes: iteration, chain, Stan scalar. Output: chain, draw, person, parameter.

    Scalar labels must originate from the archived, verified PyStan mapping.
    The subject labels correspond to the model-input indices 1–60. The
    original trial file is required separately to establish chronological order.
    """
    names = [str(n) for n in names]
    if draws.ndim != 3 or draws.shape[1] != 4 or draws.shape[2] != len(names):
        raise ValueError('Posterior scalar axis does not match its labels')
    if len(set(names)) != len(names) or not np.isfinite(draws).all():
        raise ValueError('Invalid posterior labels or draws')
    idx = {name:i for i,name in enumerate(names)}
    cols = [[idx[f'{par}[{person}]'] for par in parameters] for person in range(1,61)]
    result = np.take(draws, cols, axis=2).transpose(1,0,2,3)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--sha256', required=True)
    p.add_argument('--model', choices=['M3','M4'], required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    expected_input(args.archive, args.sha256)
    out = checked_output(args.output, ROOT)
    parameters = ('phi','eta','gam','tau') if args.model == 'M3' else ('omega0','tau')
    with np.load(args.archive, allow_pickle=False) as source:
        values = export(source['draws'], source['stan_full_names'], parameters)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('xb') as stream:
        np.savez_compressed(stream, draws=values, subject_ids=np.arange(1,61),
                            parameter_names=np.asarray(parameters))


if __name__ == '__main__':
    main()
