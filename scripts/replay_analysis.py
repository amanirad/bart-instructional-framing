"""Run the study's saved-input analyses without sampling new model fits."""
from __future__ import annotations
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from src.fitting.inputs import expected_input, checked_output
from src.comparison.pooled_baselines import verified_trial_hash, load_observations
from src.posterior_predictive.archives import permuted_par4, unpermuted
from src.posterior_predictive.synthetic_summary import validate_balloon_rows

# A receipt is deliberately required for every external input. It identifies
# the exact saved file, not just its filename or the number of posterior draws.
REQUIRED = {
    'behavior': ('trials',),
    'session_order': ('session_order', 'earnings'),
    'individual_baselines': ('A_data','B_data'),
    'pooled_baselines': ('trials','M3_A','M3_B'),
    'full_session': ('A_data','B_data','M3_A_draws','M3_B_draws','M4_A_draws','M4_B_draws',
                     'baseline_private','baseline_public'),
    'matched_temporal': ('baseline_private','M3_A_scores','M3_B_scores'),
    'real_ppc': ('trials','M3_A','M3_B'),
    'par4_recovery': ('posterior','fit_report'),
    'observed_state': ('posterior','fit_report'),
    'own_generator_M3': ('posterior',),
    'own_generator_M4': ('posterior','metadata'),
    'cross_M3_to_M4': ('posterior','metadata'),
    'cross_M4_to_M3': ('posterior','metadata'),
}


def checked_receipt(path, analysis):
    receipt = json.loads(path.read_text())
    inputs = set(receipt.get('inputs', {}))
    accepted = inputs == set(REQUIRED[analysis]) or (analysis == 'session_order' and inputs == {'workbook'})
    if receipt.get('analysis') != analysis or not accepted:
        raise ValueError('Receipt analysis or required inputs differ')
    paths = {}
    for name, item in receipt['inputs'].items():
        if set(item) != {'path','sha256'}:
            raise ValueError(f'Invalid receipt entry: {name}')
        f = Path(item['path']).expanduser()
        if not f.is_absolute():
            f = path.parent / f
        if not f.is_file() or f.is_symlink():
            raise ValueError(f'Input is not a regular file: {name}')
        expected_input(f, item['sha256'])
        paths[name] = f.resolve()
    return receipt, paths


def rows(path):
    with path.open(newline='',encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def synthetic_inputs(model, replicate):
    if replicate not in range(1,11):
        raise ValueError('Replication must be 1–10')
    base = ROOT/'data/synthetic'/('par4' if model=='M3' else 'fixed_target')
    prefix = base/f'rep_{replicate:02d}'/('bart_par4_n030.csv' if model=='M3' else 'bart_m4_n030.csv')
    return base, prefix


def compute(analysis, receipt, paths):
    """Dispatch to the original numerical routines; return named output tables."""
    if analysis == 'behavior':
        from src.behavioral.session_data import load_trial_csv, compute as paired, METRICS
        verified_trial_hash(paths['trials'])
        obs,_ = load_trial_csv(paths['trials'].read_bytes(),source_label='corrected trials')
        summary, _ = paired(obs)
        return {'paired_behavioral_contrasts':pd.DataFrame([dict(metric_key=k,measure=label,**summary[k]) for k,label in METRICS])}
    if analysis == 'session_order':
        from src.behavioral.session_order import analyse, analyse_data, load_release_data
        sensitivity = receipt.get('include_sensitivity', False)
        if 'workbook' in paths:
            return {'session_order': analyse(paths['workbook'], sensitivity)}
        return {'session_order': analyse_data(load_release_data(paths['session_order'], paths['earnings']), sensitivity)}
    if analysis in ('individual_baselines','full_session'):
        from src.comparison.full_session import A_HASH, B_HASH, assemble
        expected_input(paths['A_data'],A_HASH)
        expected_input(paths['B_data'],B_HASH)
        if analysis == 'individual_baselines':
            from src.comparison.individual_baselines import compare
            _, summary = compare(pd.read_csv(paths['A_data']),pd.read_csv(paths['B_data']))
            return {'legacy_baseline_scores':summary}
        _, _, summary, separate = assemble(paths)
        return {'full_session_hierarchical':summary,'full_session_models':separate}
    if analysis in ('pooled_baselines','real_ppc'):
        obs = load_observations(paths['trials'])
        posterior = {c:permuted_par4(paths['M3_'+c],4000) for c in 'AB'}
        if analysis=='pooled_baselines':
            from src.comparison.pooled_baselines import analyse
            means = {c:{k:x.mean(axis=0) for k,x in posterior[c].items()} for c in 'AB'}
            report, _, heldout, optimizer = analyse(obs,means)
            report['real_data_sha256'] = verified_trial_hash(paths['trials'])
            return {'pooled_baseline_report':report,'heldout_baseline_scores':pd.DataFrame(heldout),
                    'optimizer_diagnostics':pd.DataFrame(optimizer)}
        from src.posterior_predictive.real_data import run_ppc
        tables, _ = run_ppc(obs,posterior)
        return {name:pd.DataFrame(table) for name,table in tables.items()}
    if analysis=='matched_temporal':
        from src.comparison.matched_temporal import compare
        return {'matched_temporal':compare(rows(paths['baseline_private']),rows(paths['M3_A_scores']),rows(paths['M3_B_scores']))}
    if analysis in ('par4_recovery','observed_state'):
        from src.recovery.archive_summary import diagnostics_ok
        report = json.loads(paths['fit_report'].read_text())
        if not diagnostics_ok(report):
            raise ValueError('Expected an accepted original 30-balloon fit report')
        rep = receipt.get('replicate')
        if rep==3 and report.get('settings',{}).get('inits')!='random':
            raise ValueError('Replicate 3 requires the accepted random-initialization fit')
        base, prefix = synthetic_inputs('M3',rep)
        truth = pd.read_csv(base/'generating_parameters.csv')
        posterior = permuted_par4(paths['posterior'],8000)
        if analysis=='par4_recovery':
            from src.recovery.par4_summary import summarize
            individual, summary = summarize(posterior,truth)
            return {'individual_recovery':individual,'recovery_summary':summary}
        from src.recovery.observed_state import analyse_replicate
        full = pd.read_csv(prefix.parent/'simulated_full_with_thresholds.csv')
        pred, comp, info = analyse_replicate(rep,truth,full,posterior)
        return {'conditional_prediction':pred,'posterior_composites':comp,'local_information':info}
    if analysis.startswith('own_generator'):
        from src.posterior_predictive.own_generator import run_replicate
        model = analysis[-2:]; rep=receipt.get('replicate')
        _, prefix = synthetic_inputs(model,rep)
        observed = validate_balloon_rows(prefix)
        if model=='M3':
            result = run_replicate(rep,model,observed,permuted_par4(paths['posterior'],8000),None)
        else:
            params=unpermuted(paths['posterior'],paths['metadata'],'M4')
            result = run_replicate(rep,model,observed,None,(params['omega0'],params['tau']))
    elif analysis=='cross_M3_to_M4':
        from src.mimicry.par4_to_fixed_target import run_cross_ppc
        _, prefix = synthetic_inputs('M3',1)
        params=unpermuted(paths['posterior'],paths['metadata'],'M4')
        result=run_cross_ppc(validate_balloon_rows(prefix),params['omega0'],params['tau'])
    elif analysis=='cross_M4_to_M3':
        from src.mimicry.fixed_target_to_par4 import run_cross_ppc
        _, prefix=synthetic_inputs('M4',1)
        params=unpermuted(paths['posterior'],paths['metadata'],'M3')
        result=run_cross_ppc(validate_balloon_rows(prefix),params)
    else:
        raise ValueError('Unknown analysis')
    return {k:pd.DataFrame(v) if isinstance(v,list) and v and isinstance(v[0],dict) else v for k,v in result.items()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('analysis',choices=sorted(REQUIRED))
    parser.add_argument('--receipt',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--execute',action='store_true',help='Run the selected calculation using existing inputs')
    args=parser.parse_args()
    receipt,paths=checked_receipt(args.receipt,args.analysis)
    output=checked_output(args.output,ROOT)
    print('Input checksums verified. No model fitting requested.')
    if not args.execute:
        return
    tables=compute(args.analysis,receipt,paths)
    output.mkdir(parents=True,exist_ok=False,mode=0o700)
    for name,table in tables.items():
        if isinstance(table,pd.DataFrame):
            table.to_csv(output/(name+'.csv'),index=False)
        else:
            with (output/(name+'.json')).open('x') as stream:
                json.dump(table,stream,indent=2,allow_nan=False)
    # Keep the receipt with the private outputs. Do not include it in releases.
    with (output/'input_receipt.json').open('x') as stream:
        json.dump(receipt,stream,indent=2)


if __name__=='__main__':
    main()
