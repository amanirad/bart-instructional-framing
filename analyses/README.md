# Analysis guide

| Analysis | Manuscript location | Numerical outputs | Inputs |
| --- | --- | --- | --- |
| Paired behavior and session order | Table 1; Appendix A | `results/behavior/`, `results/session_order/` | Trial, sequence and earnings CSVs |
| Model specification and fitting | Appendix B; Table 4 | `results/publication_tables/` | Condition-specific inputs and fitting environment |
| Full-session comparison and temporal prediction | Tables 2–3; Appendix C | `results/comparison/`, `results/prediction/` | Trial records and fitted posterior draws |
| Real posterior predictive checks | Appendix D | `results/posterior_predictive/` | Full-session Par4 draws and observed choices |
| Parameter recovery and sensitivity | Appendix E | `results/par4_recovery/`, `results/fixed_target_recovery/` | Synthetic trajectories, generating parameters and fitted draws |
| Own-generator validation | Appendix F | `results/own_generator/` | Synthetic fits and predictive simulations |
| Cross-model mimicry | Appendix G | `results/mimicry/` | Synthetic cross-fits and predictive simulations |

The verification scripts check data integrity, conditional likelihoods and selected numerical results. The figure builders use the numerical tables. See [figure reproduction](figure_reproduction.md), [temporal prediction](temporal_prediction.md), [model fitting](model_fitting.md), [saved-input analysis](saved_input_analysis.md), and [recovery and predictive checks](recovery_and_predictive_checks.md) for commands and input formats. The [empirical posterior archives](../posteriors/README.md) supply the saved full-session and First20 draws. The [Par4 recovery archive](../posteriors/recovery/par4/README.md) supplies the original individual draws and fit reports for the ten recovery fits. The [fixed-target recovery archive](../posteriors/recovery/fixed_target/README.md) supplies the corresponding chain arrays and scientific records for M4. The [nested-length archive](../posteriors/recovery/nested/README.md) provides the original inputs, posterior arrays and available fit records for the exploratory comparison. The [bidirectional mimicry archive](../posteriors/mimicry/bidirectional/README.md) provides the corresponding cross-fit and cross-PPC inputs and outputs for Appendix G. The [own-generator archive](../posteriors/own_generator/README.md) supplies the stored trajectories and source mapping for Appendix F.
