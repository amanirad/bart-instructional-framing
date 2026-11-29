"""Score approved condition-specific inputs using pre-existing First20 fits."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.prediction.inputs import load_trials, load_draws, file_sha256
from src.prediction.score import score_person
from src.prediction.fixed_target_block import paired_bootstrap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials',type=Path,required=True)
    parser.add_argument('--par4',type=Path,required=True)
    parser.add_argument('--fixed-target',type=Path,required=True)
    parser.add_argument('--fit-provenance',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or (ROOT in output.parents and ROOT/'outputs' not in output.parents):
        parser.error('Use a new output file outside tracked paths')
    provenance = json.loads(args.fit_provenance.read_text())
    hashes = {'trials_sha256':file_sha256(args.trials),'par4_sha256':file_sha256(args.par4),
              'fixed_target_sha256':file_sha256(args.fixed_target)}
    if provenance.get('training_balloons') != 20 or any(provenance.get(k) != v for k,v in hashes.items()):
        parser.error('Fit provenance must attest the First20 design and match all input digests')
    for key in ('par4_diagnostic_status','fixed_target_diagnostic_status','condition'):
        if not isinstance(provenance.get(key),str) or not provenance[key]:
            parser.error(f'Missing provenance field: {key}')
    ids,p,e = load_trials(args.trials)
    m3 = load_draws(args.par4,ids,('phi','eta','gam','tau'))
    m4 = load_draws(args.fixed_target,ids,('omega0','tau'))
    rows = [dict(subject_id=int(sid),**score_person(p[i],e[i],m3[:,:,i,:],m4[:,:,i,:])) for i,sid in enumerate(ids)]
    delta = [r['M3_minus_M4'] for r in rows]
    payload = {'provenance':provenance,'estimand':'person-block conditional log score; observed test histories',
               'total_scores':{m:sum(r[m] for r in rows) for m in ('M0','M1','M2','M3','M4')},
               'test_opportunities':sum(r['test_opportunities'] for r in rows),
               'M3_M4_paired_bootstrap':paired_bootstrap(delta),'individual_scores':rows}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as stream:
        json.dump(payload,stream,indent=2,allow_nan=False)
    print('Conditional scores written; sampling diagnostic status retained from input provenance.')


if __name__ == '__main__':
    main()
