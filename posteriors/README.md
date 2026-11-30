# Posterior samples

## Empirical fits

We fitted the Par4 and fixed-target models separately in conditions A and B, using the full 30-balloon sessions and the first 20 balloons. Each fit contains four chains. The full-session fits and the fixed-target training fits retain 1,000 post-warmup iterations per chain; the Par4 training fits retain 2,000.

## Files and dimensions

- `posterior_chain_draws.npz`: the original unpermuted float64 tensor `draws` (post-warmup iteration, chain, Stan scalar parameter). The `stan_full_names` array labels its final axis and `axis_description` records the axis order.
- `sampler_draws_by_chain.npz`: the six sampler fields for each of the four chains, in post-warmup iteration order.
- `posterior_draws.npz` (Par4): the original permuted joint draws. The individual arrays `phi`, `eta`, `gam` and `tau` have shape (draw, participant). Group parameters and `sigma` share the draw axis. The draw order is preserved for predictive simulations.
- `posterior_predictive/replicates.npz`: the real-data Par4 predictive simulations, with `pumps`, `burst` and `thresholds` of shape (2 conditions, 500 replications, 60 participants, 30 balloons). Conditions are ordered A, B; `draw_indices` refers to the zero-based permuted Full30 draw indices.

The experimental fitting inputs and study-index correspondence are described in `data/empirical/DATA_DICTIONARY.md`. The condition A Par4 First20 fit is exploratory because it exceeded the tree-depth criterion. The remaining selected fits passed their recorded diagnostic screens. `FILE_INDEX.csv` records the empirical array type, sample count and source checksum. `SHA256SUMS` provides file-integrity checks for this directory.

The archived arrays support conditional scoring and posterior predictive analyses using the original draw order. Use `allow_pickle=False` when loading NPZ files. See the repository analysis guides for the input formats and scoring conventions.

## Parameter recovery

The [Par4 recovery archive](recovery/par4/README.md) contains the ten 30-balloon fits, their original permuted individual draws and numerical fit reports. Its file index links each fit to the corresponding synthetic input. The [fixed-target recovery archive](recovery/fixed_target/README.md) supplies the ten original chain arrays, scalar labels, Stan inputs, scientific fit reports and recovery tables. The [exploratory nested-length archive](recovery/nested/README.md) includes all ten available posterior arrays, the distinct nested trajectories and diagnostic records. The [bidirectional mimicry archive](mimicry/bidirectional/README.md) supplies the two Rep01 cross-fits, sampler records, exact inputs and stored cross-model PPC trajectories. The [own-generator archive](own_generator/README.md) supplies all twenty sets of stored predictive trajectories, their selected draw indices and source-posterior receipts.
