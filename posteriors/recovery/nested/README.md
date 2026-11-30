# Exploratory nested-length Par4 recovery

The study uses one 200-balloon synthetic trajectory for each of 60 fixed generating vectors. The nine shorter or equal-length datasets are exact prefixes of these trajectories. The original simulation seed is 202610191330. The simulation assumes independent discrete uniform burst thresholds on integers 1–128. The generating vectors are shared with the ten-replication Par4 study. The nested study uses a separate set of trajectories.

## Data and saved fits

`inputs/` contains the original generating parameters, complete trajectories, nine fitting inputs and simulation manifest. The directories `n010` through `n200` contain the original nine fits. `n015_sensitivity/` contains the additional 15-balloon sensitivity fit. Its results remain separate from the original length comparison.

Each posterior NPZ contains the original permuted joint arrays `phi`, `eta`, `gam` and `tau` (draw, synthetic participant). The original fits retain 8,000 draws each; the N15 sensitivity fit retains 12,000. Load with `numpy.load(path, allow_pickle=False)`. The original draw order and float64 precision are preserved. The companion CSVs retain the recorded diagnostic and recovery summaries. `FILE_INDEX.csv` links each fit to its input and the recorded diagnostic status, with source runner hashes for provenance.

## Interpretation and diagnostic limitations

The original N10, N20, N30 and N40 fits passed the recorded diagnostic screens. N15, N100, N150 and N200 and the N15 sensitivity fit require diagnostic review. The independent likelihood check for the N60 fit used the full 200-balloon trajectory. As a result, its final report is incomplete. Its maximum recorded R-hat is 1.0117425445850132. `n060/source_validation.json` preserves the independent verification of the saved posterior correlations and the known likelihood-check failure, with repository-relative paths. The available N60 outputs consist of the posterior, its validation receipt and diagnostic information. A subsequent N60 refit attempt is documented in the original runner and execution log. The full nested-length comparison remains exploratory.

The nine available complete fits were checked against the saved individual posterior means and equal-tail intervals, recovery correlations, and diagnostic extrema. The N60 posterior and its correlations were checked against its historical validation receipt. Its historical posterior SHA-256 is available. For the other nine posterior files, the index records the checksums calculated during the source audit and the agreement with the original numerical tables. The original source runners and execution logs remain in the private provenance archive. See `analyses/recovery_and_predictive_checks.md` for analysis context. `SHA256SUMS` lists every file in this directory except itself.
