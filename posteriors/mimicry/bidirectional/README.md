# Bidirectional synthetic cross-fitting

This archive accompanies Appendix G. M3 denotes Par4 (hBayesDM 1.1.1) and M4 denotes the hierarchical fixed-target model. Each cross-fit uses Rep01 from its own generating cohort of 60 synthetic participants with 30 balloons each. The two directions describe in-sample mimicry in two distinct synthetic datasets.

## Files

Each direction contains the exact fitting input, posterior and sampler NPZ files, scalar parameter names, fit summaries, compressed PPC trajectories and selected posterior indices.

The Par4-generated, M4-fitted archive contains 4,000 joint draws in a (1000, 4, 2105) array. The M4-generated, Par4-fitted archive contains 8,000 joint draws in a (2000, 4, 309) array of selected official variables. The axes are iteration, chain and scalar parameter. Load NPZ files with `numpy.load(path, allow_pickle=False)`. Each PPC contains 256 paths (460,800 episodes). Use the corresponding plan and parameter labels to interpret the draw indices.

`tables/` contains the two-way comparison, pointwise coverage and source tables. Own-generator trajectories are available in the [G2 archive](../../own_generator/README.md). `qa/` contains three independent validation reports. `FILE_INDEX.csv` maps the source files to the release files and records both checksums. Historical path aliases identify the original computational locations. The original manifests and native chain CSVs are retained in the study archive. `SHA256SUMS` covers the files in this directory.

## Results

Both cross-fits passed their recorded sampler diagnostic screens. The group-level predictive intervals cover 3 of 6 statistics for Par4-generated data and 6 of 6 for M4-generated data, matching the own-generator coverage counts for those realizations. These correlated descriptive statistics assess behavioral correspondence in the two synthetic datasets. The fitted parameters describe the cross-fitted policies. Simulations use uniformly distributed integer burst thresholds from 1 to 128.
