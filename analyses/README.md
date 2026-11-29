# Analysis guide

| Analysis | Manuscript location | Numerical outputs | Current reproduction requirement |
| --- | --- | --- | --- |
| Paired behavior and session order | Table 1; Appendix A | `results/behavior/`, `results/session_order/` | Approved corrected trial data and participant/session linkage |
| Model specification and fitting | Appendix B; Table 4 | `results/publication_tables/` | Archived source included; approved data and verified fitting environment required |
| Full30 comparison and temporal prediction | Tables 2–3; Appendix C | `results/comparison/`, `results/prediction/` | Saved posterior draws and validated scoring wrappers |
| Real posterior predictive checks | Appendix D | `results/posterior_predictive/` | Archived fits; conditional calibration and specified simulation environment |
| Parameter recovery and sensitivity | Appendix E | `results/par4_recovery/`, `results/fixed_target_recovery/` | Archived simulation inputs, verified fitting scripts and posterior summaries |
| Own-generator validation | Appendix F | `results/own_generator/` | Saved synthetic fits and predictive-check runner |
| Cross-model mimicry | Appendix G | `results/mimicry/` | Saved synthetic cross-fits and predictive-check runner |

The runnable checks are file integrity, synthetic dataset contracts, conditional likelihood and analysis-kernel tests, and reconstruction of 24 figures from numerical source tables (four with a preceding layout) from archived result tables. See [figure reproduction](figure_reproduction.md), [temporal prediction](temporal_prediction.md), and [model fitting](model_fitting.md). Selected fitting, posterior extraction and simulation routines are included; full execution has not been independently verified. See [recovery and predictive checks](recovery_and_predictive_checks.md). do not substitute new fits or simulations for archived results without documenting the change.
