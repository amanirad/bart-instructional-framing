# Recovery and predictive checks

## Parameter recovery

We use fixed generating parameters for 60 synthetic participants per model and ten independent paths. The simulation and recovery routines are in `src/recovery/`. Par4 generation produces 200-balloon trajectories and nested fitting prefixes using the recorded seed sequence. The main recovery study uses 30 balloons per participant. The exploratory nested-length study uses a distinct 200-balloon trajectory per generating vector. Its original inputs, saved posterior arrays, diagnostic records and N15 sensitivity fit are in `posteriors/recovery/nested/`. The N60 validation receipt documents the incomplete likelihood check; the nested comparison retains its exploratory status. The original Par4 individual posterior arrays and fit reports are available in `posteriors/recovery/par4/`. The original M4 chain arrays, scalar labels, Stan inputs, recovery tables and scientific fit reports are in `posteriors/recovery/fixed_target/`. Par4 replication 3 uses random initialization; the fitting settings and diagnostic results are recorded in the numerical tables.

## Posterior predictive checks

`src/posterior_predictive/real_data.py` uses observed pumps and bursts together with the permuted full-session Par4 posteriors. We simulate 500 joint draws per condition. Conditional action calibration uses observed decision opportunities. The predictive simulations assume a discrete uniform burst threshold on integers 1–128.

`src/posterior_predictive/own_generator.py` generates 256 paths for each model and replication. The input arrays contain 8,000 permuted M3 draws or 1,000 retained draws in each of four M4 chains. The original paths, selected indices and source receipts are supplied in `posteriors/own_generator/`. All five original PPC tables were checked against the stored trajectories across 3,960 rows. Exact executable replay remains to be checked.

## Cross-model mimicry

The two `run_cross_ppc` functions in `src/mimicry/` use the first synthetic realization from each generating model and the seeded selection of 256 joint draws. The analysis examines mimicry in two directions for this bounded design. The same directory contains the cross-fit likelihood, extraction and diagnostic routines. The original two cross-fit posterior and sampler archives, draw-selection indices, PPC trajectories and scientific records are supplied in `posteriors/mimicry/bidirectional/`. The two directions use distinct synthetic Rep01 cohorts; coverage of the correlated group metrics is descriptive and does not establish model-selection rates.

Exact posterior-based replay requires the original joint draws in their original order. The repository provides the real-data Par4 draws and predictive replicates in `posteriors/`, together with synthetic simulation inputs and numerical summaries. The saved-result checks cover selected recovery, predictive and correspondence summaries and local-information calculations. The nested-length runner, complete posterior-based drivers and remaining table generators require further source and execution checks. See [saved-input analysis](saved_input_analysis.md).
