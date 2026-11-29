# Calculations from saved analysis inputs

We keep the fitted posterior samples separate from the calculations that use them. The scripts in this directory describe the required inputs. `scripts/replay_analysis.py` checks an input receipt and prepares an analysis of the existing files; it does not start a Stan sampler. We have verified the numerical summaries described below. We have not independently replayed the workflows requiring the original posterior files which are not distributed in this package. The main paired and crossover contrasts are verified using the included experimental records.

## Numerical checks using the included data

Run `python scripts/verify_saved_results.py` from the repository root. This calculates the 36 Par4 aggregate recovery rows from the 40 per-replication rows, checks the nine nested-length diagnostic records, calculates the 100 local-information records from the archived synthetic trajectories and generating vectors, and reconstructs the own-generator and cross-model numerical summaries. The latter comprise 12 cross-model group rows, 10 coverage rows, four parameter-correspondence rows, 240 individual synthetic cross-PPC rows, and 12 own-generator aggregate and 120 replication rows. These checks use saved numerical inputs, not new simulations. They do not validate the missing posterior archives. The original numerical tables are left unchanged.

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

The digest must come from the archived file inventory; a checksum calculated from an unidentified file is not proof that it was used in the study. For recovery and own-generator analyses the receipt also includes `replicate` (1–10). For session-order sensitivity calculations set `include_sensitivity` to `true` to request the original stratified bootstrap, permutation and clustered regression calculations. The preflight command is:

```bash
python scripts/replay_analysis.py behavior --receipt /path/to/receipt.json --output outputs/behavior
```

The command above checks the receipt only. Adding `--execute` requests the numerical calculation using the supplied files. For PPC workflows this would repeat the original predictive simulations from saved posterior draws, not fit a new model. No such calculation was requested in the preparation of this release. Treat individual scores and outputs based on real participants as restricted. Do not commit receipts containing private paths, real data or posterior samples without the applicable approvals.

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

The individual M2 model uses a normal-prior MAP estimate and `(pump_index - 25)/25`. The condition-pooled M2 model uses maximum likelihood and `(pump_index - 64.5)/64`. These are different baselines and the full-session plug-in scores must not be combined with integrated hierarchical leave-in scores as though they constituted a complexity-adjusted ranking. The matched temporal analysis retains its own baseline definitions and conditional uncertainty intervals. The A Par4 training fit failed the strict HMC screen; the score remains qualified.

Full-session M3 and M4 likelihood arrays have 1,000 iterations by four chains, with respectively 309 and 2,105 named scalar columns. The real Par4 PPC uses 4,000 permuted draws per condition. Synthetic Par4 recovery and own-generator calculations use 8,000 permuted draws; the cross-fit uses 2,000 iterations by four chains. M4 predictive calculations use 1,000 iterations by four chains. Selection of joint draws must retain the original ordering. The adapters verify shapes, parameter names and support. The original archives and fit reports are still required to establish provenance for each input.

## Nested-length recovery

The nested-length analysis is exploratory. `provenance/nested_fit_settings.csv` records the sampling settings and hashes of the original nine fitting scripts. These settings are not a claim that all fits succeeded. In particular, the 60-balloon runner used the full 200-balloon trajectory in its independent likelihood check rather than the fitting prefix. The complete original report is missing; the terminal summary was retained at its available precision. The 60-balloon point is not treated as an accepted fit. No replacement fit or diagnostic is supplied. The nested diagnostic audit is included in the saved-result checks. A portable nested runner and the exact original nested-study fitting inputs still need source verification; the ten-replication cohort must not be substituted for those inputs.

## Remaining inputs and code

The transferred M4 recovery-summary and cross-parameter routines preserve the original numerical definitions. Their full saved-draw drivers and input mapping are not yet independently verified. The remaining real-data table-generation routines, the exact nested runner, and full end-to-end execution are still open. Source digests and adaptation notes are in `provenance/analysis_sources.csv`. `provenance/analysis_coverage.csv` identifies the available functions and their outstanding dependencies. The recorded monetary contrasts have been checked against the original earnings records. Reconstruction of the payment totals from trial outcomes remains unverified.
