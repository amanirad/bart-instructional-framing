# Par4 parameter recovery

Ten independent 30-balloon datasets were generated from the same cohort of 60 synthetic participants. Each fit retains 2,000 iterations from each of four chains. Replication 3 uses random initialization; the other nine use variational initialization. The fit reports give the sampling settings, diagnostics, likelihood checks and recovery statistics.

Each `rep_XX/individual_posterior_draws.npz` contains four float64 arrays (`phi`, `eta`, `gam`, `tau`), each of shape (8000, 60). The arrays share the original permuted joint-draw order. The corresponding `recovery_report.json` identifies the input by SHA-256. The fitting datasets are in [data/synthetic/par4](../../../data/synthetic/par4/). `FILE_INDEX.csv` links the draws, reports and inputs.

Load the arrays with `numpy.load(path, allow_pickle=False)`. The recovery and observed-state analyses use these samples, as do the own-generator predictive simulations. See the [analysis driver guide](../../../analyses/saved_input_analysis.md) for the input format. `SHA256SUMS` covers the files in this directory.
