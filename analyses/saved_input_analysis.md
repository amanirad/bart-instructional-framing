# Calculations from saved analysis inputs

`scripts/replay_analysis.py` prepares numerical analyses using trial records and saved posterior samples. The checks described below reproduce selected numerical summaries and the main paired and crossover contrasts. The empirical posterior files are in `posteriors/empirical/`. Synthetic recovery and cross-fit calculations use their corresponding archived draws. Own-generator predictive paths, draw selections and source mapping are supplied in `posteriors/own_generator/`. The two cross-fits and their stored predictive paths are in `posteriors/mimicry/bidirectional/`; see its README and file index for the original arrays, ordering and metadata.

## Numerical checks using the included data

Run `python scripts/verify_saved_results.py` from the repository root. This calculates the 36 Par4 aggregate recovery rows from the 40 per-replication rows, checks the nine nested-length diagnostic records, calculates the 100 local-information records from the archived synthetic trajectories and generating vectors, and reconstructs the own-generator and cross-model numerical summaries. The latter comprise 12 cross-model group rows, 10 coverage rows, four parameter-correspondence rows, 240 individual synthetic cross-PPC rows, and 12 own-generator aggregate and 120 replication rows. These checks use the supplied numerical inputs and write their results separately from the publication tables.

## Inputs to the analysis driver

Each receipt is a JSON object containing `analysis` and `inputs`. Each entry in `inputs` contains `path` (absolute or relative to the receipt) and the SHA-256 of the approved file. An example receipt is:

```json
{
  "analysis": "behavior",
  "inputs": {
    "trials": {"path": "data/empirical/trials.csv", "sha256": "1526054f4d86a92db5b6f05289189a3040c8feb40a71028076b51f003e2adeba"}
  }
}
```

Use the digest from the study's file inventory to establish the source of each input. For recovery and own-generator analyses the receipt also includes `replicate` (1–10). For session-order sensitivity calculations set `include_sensitivity` to `true` to request the original stratified bootstrap, permutation and clustered regression calculations. The preflight command is:

```bash
python scripts/replay_analysis.py behavior --receipt /path/to/receipt.json --output outputs/behavior
```

The command above checks the receipt. Adding `--execute` starts the numerical calculation. For PPC workflows, this runs the predictive simulations using saved posterior draws. Handle individual scores, posterior files and receipts in accordance with the study's data-sharing arrangements.

| Analysis | Required input keys | Numerical procedure |
| --- | --- | --- |
| `behavior` | `trials` | Paired nonmonetary contrasts for the 3,600-trial file |
| `session_order` | `session_order`, `earnings` | Condition, period and sequence estimates from the released participant tables |
| `individual_baselines` | `A_data`, `B_data` | M0, M1 and individual M2 MAP scores, full session and First20/Last10 |
| `pooled_baselines` | `trials`, `M3_A`, `M3_B` | Pooled M2 MLE and baseline conditional scores |
| `full_session` | `A_data`, `B_data`, `M3_A_draws`, `M3_B_draws`, `M4_A_draws`, `M4_B_draws`, `baseline_private`, `baseline_public` | Matched participant-block leave-in scores |
| `matched_temporal` | `baseline_private`, `M3_A_scores`, `M3_B_scores` | Matched participant-level gains and conditional intervals |
| `real_ppc` | `trials`, `M3_A`, `M3_B` | Original Par4 posterior predictive calculations |
| `par4_recovery` | `posterior`, `fit_report` | Marginal estimates and recovery summaries |
| `observed_state` | `posterior`, `fit_report` | Conditional prediction, composite summaries and local information |
| `own_generator_M3` | `posterior` | Original own-generator procedure |
| `own_generator_M4` | `posterior`, `metadata` | Original own-generator procedure |
| `cross_M3_to_M4` | `posterior`, `metadata` | M4 fitted to the first M3 synthetic realization |
| `cross_M4_to_M3` | `posterior`, `metadata` | M3 fitted to the first M4 synthetic realization |

## Scoring conventions and posterior order

The experimental trial records use `outcome_raw=0` for bursts and `outcome_raw=1` for cashouts; the model input uses `explosion=1` for bursts. The condition-specific fitting inputs retain the original model indices, 1–60 for A and 61–120 for B. The temporal prediction adapter accepts a normalized linked cohort and therefore requires a separate, verified mapping. The session sequence is provided in `data/empirical/session_order.csv`. The receipt may alternatively specify `workbook` for the checksum-pinned original source in a controlled archive.

The individual M2 model uses a normal-prior MAP estimate and `(pump_index - 25)/25`. The condition-pooled M2 model uses maximum likelihood and `(pump_index - 64.5)/64`. The two baselines have distinct parameterizations. Full-session plug-in scores and integrated hierarchical leave-in scores describe separate estimands. The matched temporal analysis retains its own baseline definitions and conditional uncertainty intervals. The A Par4 training fit failed the strict HMC screen, so its predictive score is exploratory.

Full-session M3 and M4 likelihood arrays have 1,000 iterations by four chains, with respectively 309 and 2,105 named scalar columns. The real Par4 PPC uses 4,000 permuted draws per condition. Synthetic Par4 recovery and own-generator calculations use 8,000 permuted draws; the cross-fit uses 2,000 iterations by four chains. M4 predictive calculations use 1,000 iterations by four chains. Selection of joint draws must retain the original ordering. The adapters verify shapes, parameter names and support. The empirical file index and fitting settings provide the source digests and diagnostic status; synthetic-fit workflows use their corresponding archive records.

## Nested-length recovery

The nested-length analysis is exploratory. `provenance/nested_fit_settings.csv` records the sampling settings and hashes of the original nine fitting scripts. The diagnostic tables report the fit outcomes for each length. The 60-balloon runner evaluated its independent likelihood on the full 200-balloon trajectory; this point remains exploratory and its available diagnostic summary has limited precision. The saved-result checks include the nine nested diagnostic records. The original nested-study inputs, saved posterior draws and available fit records are supplied in `posteriors/recovery/nested/`. The original N60 fit has a validation receipt and diagnostic table. Exact fitting replay requires the nested runner and sampler environment.

## Remaining inputs and code

The M4 recovery-summary and cross-parameter routines use the numerical definitions in the Supplement. Full replay requires the original draw-file mapping, the remaining real-data table generators and the nested runner. `provenance/analysis_sources.csv` records the source digests and `provenance/analysis_coverage.csv` lists the available workflows and input requirements. The paired earnings contrast uses the recorded condition totals.
