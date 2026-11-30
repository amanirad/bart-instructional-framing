# Fixed-target (M4) parameter recovery

Ten independent 30-balloon datasets were generated from the same 60 generating parameter pairs. Each hierarchical fit retains 1,000 iterations from each of four chains.

The original float64 tensor `draws` has shape (1000, 4, 2105), ordered by iteration, chain and scalar Stan parameter. `posterior_flatnames.json` labels the final axis. Load the arrays with `numpy.load(path, allow_pickle=False)`.

Each replication contains the Stan input, individual and hyperparameter recovery tables, parameter labels and fit report. The reports give the sampling settings, diagnostic summaries, generating parameters and input hashes. The file index records the input and output checksums. The fit reports include sampler diagnostics.

The synthetic inputs are in [data/synthetic/fixed_target](../../../data/synthetic/fixed_target/). The canonical trial checksum is the SHA-256 of the compact JSON list of [participant, pumps, explosion] rows ordered by participant and balloon. The model is in [src/models/fixed_target.stan](../../../src/models/fixed_target.stan). Simulations use independent discrete uniform thresholds on integers 1–128. See the [recovery guide](../../../analyses/recovery_and_predictive_checks.md). `SHA256SUMS` lists all files in this directory except itself.
