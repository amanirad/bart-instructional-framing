# Model fitting

We fit M0–M2 using the conditional decision likelihood and M3–M4 using hierarchical Bayesian models. `src/models/baselines.py` implements M0–M2. M3 uses the official hBayesDM 1.1.1 `bart_par4` wrapper. M4 uses the fixed-target Stan model. Both Stan definitions are in `src/models/`. See the [hBayesDM source information](../src/models/hbayesdm/README.md).

`provenance/fit_settings.csv` gives the sampling settings, initialization, recorded seeds and diagnostic notes. NumPy and PyStan use separate random-number generators. Deterministic PyStan sampling requires an explicit sampler seed. The condition A training fit exceeded the tree-depth criterion. Its predictive scores are exploratory.

The fitting and posterior-extraction routines are in `src/fitting/par4.py` and `src/fitting/fixed_target.py`. Run `python scripts/fit_models.py --help` for the command-line options. The default command checks the input and its SHA-256; `--execute` starts sampling. Use a fresh output directory.

The full-session trial files are in `data/empirical/`, with model indices 1–60 for A and 61–120 for B. Supply the exact training subset for a First20 fit and a verified participant mapping for paired prediction. `scripts/export_posterior.py` converts labelled unpermuted draws to the format used by temporal scoring. Preserve the ordering of permuted draws for predictive simulations.

The verification environment covers numerical kernels and input checks. The empirical posterior samples and sampler statistics are available in [`posteriors/`](../posteriors/README.md). Full fitting uses the sampler environment.
