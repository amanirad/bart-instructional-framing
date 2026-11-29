# First20/Last10 conditional prediction

The original block-scoring functions are retained in `src/prediction/`; source digests are recorded in `provenance/portable_scoring_sources.csv`. The command-line adapter requires an approved, condition-specific processed CSV (`subjID,pumps,explosion`, 60 subjects indexed 1–60 and 30 chronologically ordered balloons per subject). Here `explosion=1` means burst; the raw coding in the independent Par4 implementation is different. The processed input contract restricts pump counts to the range used in the analyses. No source recoding or participant matching is inferred by the adapter.

Both First20 fit exports must be NPZ files with arrays `draws` (chain, draw, subject, parameter), `subject_ids` and `parameter_names`. The four chains must contain an even number of retained draws. Parameter order is `phi,eta,gam,tau` for Par4 and `omega0,tau` for M4. The provenance JSON must contain `training_balloons: 20`, `condition`, `trials_sha256`, `par4_sha256`, `fixed_target_sha256`, `par4_diagnostic_status`, and `fixed_target_diagnostic_status`. These attestations must come from the original fitting and export records; matching digests alone cannot establish that a fit used the correct training data.

```bash
python scripts/score_first20_last10.py --trials /path/to/approved.csv --par4 /path/to/par4_first20.npz --fixed-target /path/to/m4_first20.npz --fit-provenance /path/to/fit_provenance.json --output outputs/heldout_scores.json
```

Scores are conditional on observed feedback. Within each person, the joint block likelihood is computed with shared posterior draws before posterior integration. The diagnostic status of the training fit is retained; the condition-A Par4 fit failed the strict HMC screen and its result must be qualified. Likelihood-weight ESS is distinct from MCMC ESS. The command is tested on synthetic fixtures only; approved real inputs and verified historical posterior-export adapters remain necessary to reproduce the reported real-data scores. Output contains individual scores and must be treated as restricted when derived from experimental data.
