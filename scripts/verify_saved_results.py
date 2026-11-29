"""Reconcile selected numerical summaries with saved inputs; no fitting or simulation."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from src.recovery.archive_summary import aggregate, nested_summary
from src.recovery.observed_state import local_information, check_gradients, PARAMETERS, SUBJECTS
from src.mimicry import summary_tables, parameter_correspondence as pc
from src.posterior_predictive import own_generator_summary as g2


def csvrows(p):
    with p.open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def match(actual, expected, keys):
    """Compare keyed rows, respecting missing values and text labels."""
    actual = pd.DataFrame(actual).sort_values(keys).reset_index(drop=True)
    expected = pd.DataFrame(expected).sort_values(keys).reset_index(drop=True)
    assert set(actual.columns) == set(expected.columns) and len(actual)==len(expected)
    assert not actual.duplicated(keys).any() and not expected.duplicated(keys).any()
    for col in expected.columns:
        if pd.api.types.is_numeric_dtype(expected[col]):
            np.testing.assert_allclose(pd.to_numeric(actual[col]),expected[col],rtol=1e-9,atol=1e-10,equal_nan=True,err_msg=col)
        else:
            pd.testing.assert_series_equal(actual[col].astype(str),expected[col].astype(str),check_names=False)


def recovery_checks(root=ROOT):
    src=root/'results/par4_recovery/recovery/tables/validated_synthetic_source'
    rebuilt=aggregate(pd.read_csv(src/'core_recovery_by_replication.csv'))
    match(rebuilt,pd.read_csv(src/'core_recovery_aggregates.csv'),['parameter','metric'])
    nested=nested_summary(pd.read_csv(src/'nested_exploratory_diagnostic_audit.csv'))
    return len(rebuilt),len(nested)


def information_checks(root=ROOT):
    src=root/'results/par4_recovery/recovery/tables/validated_synthetic_source'
    base=root/'data/synthetic/par4'
    truth=pd.read_csv(base/'generating_parameters.csv').set_index('subjID')
    check_gradients(truth.loc[7,list(PARAMETERS)].to_numpy())
    results=[]
    for rep in range(1,11):
        data=pd.read_csv(base/f'rep_{rep:02d}'/'simulated_full_with_thresholds.csv')
        for sid in SUBJECTS:
            person=data.loc[data.subjID==sid].sort_values('trial_index')
            for n in (30,200):
                results.append(dict(replication=rep,subjID=sid,**local_information(person,truth.loc[sid,list(PARAMETERS)].to_numpy(),n)))
    match(results,pd.read_csv(src/'diagnostics_observed_state_information_all_replications.csv'),['replication','subjID','n_balloons'])
    return len(results)


def mimicry_checks(root=ROOT):
    src=root/'results/mimicry/cross_fit'; inputs=src/'source_tables'
    cases=[]
    for generator, fitted in [('M3','M4'),('M4','M3')]:
        tables={k:{'rows':csvrows(inputs/f'Table_G3_{generator}gen_{fitted}fit_Rep01_{k}.csv')} for k in ('Group_PPC','Subject_PPC','Balloon_PPC','Period_Bins','Level_PPC')}
        comparison={r['metric']:r for r in csvrows(inputs/f'Table_G3_{generator}gen_Rep01_Self_vs_Cross_PPC.csv')}
        cases.append(dict(spec=dict(generator=generator,fitted=fitted),tables=tables,comparison=comparison))
    group,coverage=summary_tables.make_rows({'cases':cases})
    match(group,pd.read_csv(src/'Table_G3_1_TwoWay_Group_Comparison.csv'),['generator','metric'])
    match(coverage,pd.read_csv(src/'Table_G3_2_Pointwise_Coverage_Summary.csv'),['generator','table'])
    p=root/'results/mimicry/parameter_correspondence'
    correspondence=pc.compare_rows(csvrows(p/'Table_G3_3_M4gen_M3fit_Individual_Parameter_Correspondence.csv'),csvrows(p/'Table_G3_4_M3gen_M4fit_Individual_Parameter_Correspondence.csv'))
    match(correspondence,pd.read_csv(p/'Table_G3_5_Cross_Model_Parameter_Correspondence_Summary.csv'),['comparison'])
    pp=pc.individual_ppc_rows({'paths':{'g3_forward_subject':inputs/'Table_G3_M3gen_M4fit_Rep01_Subject_PPC.csv','g3_reverse_subject':inputs/'Table_G3_M4gen_M3fit_Rep01_Subject_PPC.csv'}})
    match(pp,pd.read_csv(p/'Table_G3_6_Individual_Behavioural_CrossPPC.csv'),['direction','subjID','metric'])
    return len(group),len(coverage),len(correspondence),len(pp)


def own_generator_checks(root=ROOT):
    src=root/'results/own_generator/predictive_checks'
    files=['Table_G2_'+s+'.csv' for s in ('source_descriptives','group_ppc_by_replicate','subject_ppc_by_replicate','balloon_index_ppc','pump_index_ppc')]
    evidence=dict(tables={name:(None,csvrows(src/name)) for name in files},
                  qa_reps=csvrows(root/'provenance/own_generator_validation.csv'),
                  qa_result=json.loads((root/'provenance/own_generator_validation.json').read_text()))
    out=g2.build_statistics(evidence)
    match(out['summary'],pd.read_csv(src/'Table_G2_1_summary_for_journal.csv'),['model','metric'])
    details=pd.DataFrame(out['details'])
    for key in ('observed','ppc_mean','ppc_q025','ppc_q975'):
        details[key]=pd.to_numeric(details[key])
    match(details,pd.read_csv(src/'Table_G2_2_replicate_results_for_journal.csv'),['model','replicate','metric'])
    return len(out['summary']),len(details)


def main():
    print('Par4 recovery aggregate and nested audit rows:',recovery_checks())
    print('Local information rows:',information_checks())
    print('Mimicry group, coverage, correspondence and individual PPC rows:',mimicry_checks())
    print('Own-generator summary and replication rows:',own_generator_checks())
    print('Saved-result checks passed; no sampler or predictive simulation was run.')


if __name__=='__main__':
    main()
