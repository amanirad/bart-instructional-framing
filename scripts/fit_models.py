"""Inspect a recorded real-data fitting configuration; sample only on request."""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fitting.inputs import stan_data, checked_output, expected_input


def settings(analysis):
    with (ROOT/'provenance/fit_settings.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    row = next((r for r in rows if r['analysis'] == analysis), None)
    if row is None or analysis.endswith('initial') or 'recovery' in analysis:
        raise ValueError('Choose a final full-session or training-block configuration')
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', required=True)
    parser.add_argument('--trials', type=Path, required=True)
    parser.add_argument('--input-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute', action='store_true', help='Explicitly request the recorded MCMC procedure')
    args = parser.parse_args()
    row = settings(args.analysis)
    n_balloons = 20 if 'First20' in args.analysis else 30
    condition_b = args.analysis.endswith(" B")
    # Preserve the original B indices. This check does not establish cross-session linkage.
    data = stan_data(args.trials, n_balloons, subject_ids=range(61,121) if condition_b else range(1,61))
    expected_input(args.trials, args.input_sha256)
    out = checked_output(args.output, ROOT)
    print(json.dumps(dict(settings=row, input_sha256=args.input_sha256, N=data['N'], T=data['T']), indent=2))
    if not args.execute:
        print('Input and configuration checks completed. Sampling was not requested.')
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.analysis.startswith('Par4 '):
        from src.fitting.par4 import fit_one
        fit_settings = dict(niter=int(row['iterations_including_warmup']),
                            nwarmup=int(row['warmup']), nchain=4, ncore=4, nthin=1,
                            inits=row['initialization'], ind_pars='mean', model_regressor=False,
                            vb=False, inc_postpred=False, adapt_delta=float(row['adapt_delta']),
                            stepsize=1, max_treedepth=int(row['max_treedepth']))
        cond = 'A' if args.analysis.endswith(' A') else 'B'
        fit_one(cond, args.trials, out, fit_settings, int(row['recorded_seed']))
    else:
        from src.fitting.fixed_target import fit_session
        fit_session(data, ROOT/'src/models/fixed_target.stan', out,
                    int(row['recorded_seed']), float(row['adapt_delta']))


if __name__ == '__main__':
    main()
