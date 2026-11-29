# Data

## Experimental data

We provide the trial records and the exact condition-specific fitting inputs in `empirical/`. The trial table contains 60 participants, two conditions and 30 chronological trials per condition. The two model CSVs use the original model indices and explosion coding. See [the data dictionary](empirical/DATA_DICTIONARY.md) for field definitions. Run `python scripts/verify_empirical_data.py` to check the complete index grid and the trial-by-trial correspondence between the three CSVs. The participant-level session counts, sequence codes and recorded earnings are in `session_order.csv` and `earnings.csv`. These two tables retain all eight scientific fields of the original workbook; the workbook itself is not distributed.

## Synthetic data

`synthetic/par4/` and `synthetic/fixed_target/` contain the actual archived simulation inputs, rather than newly generated substitutes. Each `rep_XX` folder contains the full trajectory and available fitting prefixes. `generating_parameters.csv` lists fixed synthetic truth vectors. The Par4 full trajectories contain 200 balloons per synthetic person; the fixed-target full trajectories contain 30. Prefix CSVs have the hBayesDM-style fields `subjID`, `pumps`, `explosion`. In these synthetic model-input files, `explosion=1` denotes a burst and `0` denotes voluntary cash-out. `pumps` includes the burst-producing attempt. The full trajectory additionally records `trial_index` or `balloon_index` and `burst_threshold`; fixed-target full trajectories also record the conditional choice log likelihood. `gam` is the archived field name for gamma. Do not infer original task payout or threshold rules from these simulated data.
