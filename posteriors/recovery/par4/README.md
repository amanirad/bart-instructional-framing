# Par4 parameter recovery

The recovery study uses ten independent 30-balloon realizations from the same cohort of 60 synthetic participants. Each hierarchical Par4 fit retains 2,000 iterations from each of four chains. Replication 3 uses random initialization; the other nine use variational initialization. The fit reports record sampling settings, diagnostic summaries, likelihood checks and recovery statistics.

Each `rep_XX/individual_posterior_draws.npz` contains four float64 arrays (`phi`, `eta`, `gam`, `tau`) of shape (8000, 60), ordered by permuted joint draw and synthetic participant. All arrays share the original draw ordering. The corresponding `recovery_report.json` identifies the fitting input by SHA-256. The input files are `data/synthetic/par4/rep_XX/bart_par4_n030.csv` in the repository root. Use `FILE_INDEX.csv` to link the draws, reports and inputs.

Load the arrays with `numpy.load(path, allow_pickle=False)`. The recovery summary and observed-state calculations use these draws and reports; own-generator predictive simulations use the same joint draws. See `analyses/saved_input_analysis.md` for the analysis driver and input receipt format. `SHA256SUMS` covers the files in this directory.
