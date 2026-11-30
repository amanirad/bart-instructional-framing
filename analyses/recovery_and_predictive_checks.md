# Recovery and predictive checks

## Parameter recovery

Each model has a fixed cohort of 60 synthetic participants and ten independent realizations. The simulation and recovery functions are in `src/recovery/`. Par4 trajectories contain 200 balloons per participant; the main recovery fits use the first 30. The fixed-target trajectories contain 30 balloons.

The [Par4 archive](../posteriors/recovery/par4/README.md) contains the individual posterior draws and fit reports. Replication 3 uses random initialization; the other nine use variational initialization. The [fixed-target archive](../posteriors/recovery/fixed_target/README.md) contains the chain arrays, parameter labels, Stan inputs and recovery tables.

The [nested-length study](../posteriors/recovery/nested/README.md) uses a separate 200-balloon trajectory for each generating vector. Its nine fitting lengths and the additional 15-balloon sensitivity fit are exploratory. The diagnostic records include the incomplete likelihood check for the 60-balloon fit.

## Posterior predictive checks

`src/posterior_predictive/real_data.py` uses observed pumps and bursts together with the permuted full-session Par4 draws. We simulate 500 paths per condition. Conditional action calibration uses observed decision opportunities. All synthetic predictive simulations use independently drawn integer burst thresholds uniformly distributed from 1 to 128.

`src/posterior_predictive/own_generator.py` uses 256 paths for each model and replication. Par4 has 8,000 permuted draws per fit; M4 has 1,000 retained draws in each of four chains. The [own-generator archive](../posteriors/own_generator/README.md) contains the original paths, selected indices and source checksums. The five original numerical tables were checked against the stored paths across 3,960 rows.

## Cross-model mimicry

The two `run_cross_ppc` functions in `src/mimicry/` use the first synthetic realization from each generating model and a seeded selection of 256 joint draws. The [cross-fit archive](../posteriors/mimicry/bidirectional/README.md) contains the fitted samples, sampler statistics, draw indices and predictive paths. The cohorts differ across the two directions, and the group-level coverage measures describe correlated summaries of these particular datasets.

The posterior-based procedures require joint draws in their original order. See [saved-input analysis](saved_input_analysis.md) for the input formats and commands.
