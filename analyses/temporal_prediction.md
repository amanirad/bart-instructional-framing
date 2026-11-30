# First20/Last10 conditional prediction

The block-scoring functions are in `src/prediction/`. The adapter accepts a condition-specific CSV with fields `subjID,pumps,explosion`, indexed 1–60 with 30 chronologically ordered balloons per participant. Here `explosion=1` means burst. Prepare the linked cohort using the study index and the coding in the experimental data dictionary.

Use `scripts/export_posterior.py` with the First20 chain archives in `posteriors/empirical/` and their checksums in `posteriors/FILE_INDEX.csv`. Supply both resulting fit exports as NPZ files with arrays `draws` (chain, draw, subject, parameter), `subject_ids` and `parameter_names`. Each of the four chains contains an even number of retained draws. Parameter order is `phi,eta,gam,tau` for Par4 and `omega0,tau` for M4.

The fit-provenance JSON contains `training_balloons: 20`, `condition`, `trials_sha256`, `par4_sha256`, `fixed_target_sha256`, `par4_diagnostic_status` and `fixed_target_diagnostic_status`. Use the original fitting and export records to establish the training subset and posterior provenance.

```bash
python scripts/score_first20_last10.py --trials /path/to/linked.csv --par4 /path/to/par4_first20.npz --fixed-target /path/to/m4_first20.npz --fit-provenance /path/to/fit_provenance.json --output outputs/heldout_scores.json
```

Scores are conditional on observed feedback. Within each participant, we compute the joint block likelihood with shared posterior draws before integration. Likelihood-weight ESS describes the integration weights, whereas MCMC ESS describes sampler efficiency. The condition A Par4 training fit exceeded the HMC tree-depth criterion. Its scores are exploratory. The adapter is tested with synthetic fixtures. Real-data replay uses exports derived from the supplied training posterior archives. Handle individual score outputs in accordance with the study's data-sharing arrangements.
