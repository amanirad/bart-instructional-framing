# Data

## Experimental data

We provide the 3,600 trial records and the two condition-specific fitting inputs in `empirical/`. Each participant completed 30 balloons in each of two conditions. The study index links the observations across conditions. The model CSVs retain the fitting indices and explosion coding.

The files `session_order.csv` and `earnings.csv` contain the sequence codes, outcome counts and recorded earnings for the 60 participants. See the [data dictionary](empirical/DATA_DICTIONARY.md) for the variable definitions. Run `python scripts/verify_empirical_data.py` from the repository root to check the trial grid and correspondence between the datasets.

## Synthetic data

`synthetic/par4/` and `synthetic/fixed_target/` contain the trajectories used in the recovery experiments. Each `rep_XX` folder contains a full trajectory and the available fitting prefixes. `generating_parameters.csv` contains the generating parameter vectors.

The Par4 full trajectories contain 200 balloons per person; the fixed-target trajectories contain 30. The model-input CSVs contain `subjID`, `pumps` and `explosion`. The value `explosion=1` denotes a burst and `0` denotes voluntary cash-out. Pump counts include the burst-producing attempt. The full trajectories also record the trial or balloon index and the simulated burst threshold. Fixed-target trajectories include the conditional choice log likelihood. The field `gam` denotes gamma. All synthetic thresholds follow the simulation design specified in the analysis guides.
