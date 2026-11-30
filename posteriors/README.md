# Posterior samples and predictive simulations

## Experimental fits

The Par4 and fixed-target models were fitted separately in conditions A and B, using the full 30-balloon sessions and the first 20 balloons. Each fit contains four chains. The full-session fits and fixed-target training fits retain 1,000 iterations per chain after warmup; the Par4 training fits retain 2,000.

| File | Contents |
| --- | --- |
| `posterior_chain_draws.npz` | Float64 tensor `draws` with axes (iteration, chain, Stan scalar parameter). The `stan_full_names` array labels the final axis. |
| `sampler_draws_by_chain.npz` | Six sampler fields for each chain, in retained iteration order. |
| `posterior_draws.npz` (Par4) | Permuted joint draws, including individual arrays `phi`, `eta`, `gam`, `tau` with axes (draw, participant). |
| `posterior_predictive/replicates.npz` | Par4 predictive arrays `pumps`, `burst`, `thresholds` with shape (2, 500, 60, 30). Conditions are ordered A, B; `draw_indices` gives the zero-based Full30 posterior indices. |

The Par4 First20 fit for condition A exceeded the tree-depth criterion and is exploratory. The remaining selected empirical fits passed their recorded diagnostic screens. The [experimental data dictionary](../data/empirical/DATA_DICTIONARY.md) defines the study indices.

## Synthetic fits and predictive paths

- [Par4 recovery](recovery/par4/README.md): ten 30-balloon fits and individual posterior draws.
- [Fixed-target recovery](recovery/fixed_target/README.md): ten chain arrays, scalar labels, Stan inputs and recovery tables.
- [Nested-length recovery](recovery/nested/README.md): ten available posterior arrays and the distinct nested trajectories.
- [Own-generator PPC](own_generator/README.md): 20 predictive trajectory sets, selected indices and source checksums.
- [Bidirectional mimicry](mimicry/bidirectional/README.md): two cross-fits, sampler fields and predictive trajectories.

Load NPZ files with `numpy.load(path, allow_pickle=False)`. Retain the original ordering when selecting joint draws. The empirical `FILE_INDEX.csv` and the indices in each synthetic archive identify the inputs and source checksums. `SHA256SUMS` lists the checksums of the files in this directory. See the [analysis guide](../analyses/README.md) for the procedures.
