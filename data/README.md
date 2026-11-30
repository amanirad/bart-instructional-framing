# Data

## Experimental data

The [empirical directory](empirical/) contains 3,600 trial records and two condition-specific model inputs. Each of the 60 participants completed 30 balloons in each instruction condition. The study index links observations across conditions. The model inputs retain the indices and outcome coding used during fitting.

The files `session_order.csv` and `earnings.csv` contain the recorded sequence, outcome counts and monetary totals. See the [data dictionary](empirical/DATA_DICTIONARY.md) for variable definitions. From the repository root, run `python scripts/verify_empirical_data.py` to check the trial grid and correspondence between the files.

## Synthetic data

The [Par4](synthetic/par4/) and [fixed-target](synthetic/fixed_target/) directories contain the generating parameters and trajectories used in the recovery analyses. Each `rep_XX` directory contains the full trajectory and the available fitting prefixes. The file `generating_parameters.csv` contains the generating vectors.

Par4 trajectories contain 200 balloons per participant and fixed-target trajectories contain 30. The fitting inputs have three fields: `subjID`, `pumps` and `explosion`. An explosion value of 1 denotes a burst, and 0 denotes voluntary cash-out. Pump counts include the burst-producing attempt. The full trajectories also record the balloon index and simulated burst threshold. Fixed-target trajectories include the conditional choice log likelihood. The parameter `gam` denotes gamma.
