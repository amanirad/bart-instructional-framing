# Analysis guide

| Analysis | Manuscript location | Numerical outputs | Current reproduction requirement |
| --- | --- | --- | --- |
| Paired behavior and session order | Table 1; Appendix A | `results/behavior/`, `results/session_order/` | Trial, sequence and earnings CSVs included; main contrasts verified |
| Model specification and fitting | Appendix B; Table 4 | `results/publication_tables/` | Archived source included; approved data and verified fitting environment required |
| Full30 comparison and temporal prediction | Tables 2–3; Appendix C | `results/comparison/`, `results/prediction/` | Saved posterior draws and validated scoring wrappers |
| Real posterior predictive checks | Appendix D | `results/posterior_predictive/` | Archived fits; conditional calibration and specified simulation environment |
| Parameter recovery and sensitivity | Appendix E | `results/par4_recovery/`, `results/fixed_target_recovery/` | Archived simulation inputs, verified fitting scripts and posterior summaries |
| Own-generator validation | Appendix F | `results/own_generator/` | Saved synthetic fits and predictive-check runner |
| Cross-model mimicry | Appendix G | `results/mimicry/` | Saved synthetic cross-fits and predictive-check runner |

The verification scripts check file integrity, the synthetic data, the conditional likelihood and selected numerical results. Figure generation uses the saved numerical inputs. Twenty-four figures have generators, four of which use the preceding layout. See [figure reproduction](figure_reproduction.md), [temporal prediction](temporal_prediction.md), and [model fitting](model_fitting.md). The [saved-input analysis guide](saved_input_analysis.md) describes the original analysis routines and input receipts. The [recovery and predictive checks guide](recovery_and_predictive_checks.md) explains the posterior inputs. Full replay of the model-based workflows using the original posterior files remains unverified.
