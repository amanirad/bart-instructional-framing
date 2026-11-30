# Analysis guide

The following sections correspond to the supplementary materials of the study.

| Analysis | Manuscript location | Results | Inputs |
| --- | --- | --- | --- |
| Paired behavior and session order | Table 1; Appendix A | [Behavior](../results/behavior/), [session order](../results/session_order/) | Trial, sequence and earnings CSVs |
| Model specification and fitting | Table 4; Appendix B | [Publication tables](../results/publication_tables/) | Condition-specific inputs and fitted samples |
| Full-session comparison and temporal prediction | Tables 2–3; Appendix C | [Comparison](../results/comparison/), [prediction](../results/prediction/) | Trial records and posterior samples |
| Experimental posterior predictive checks | Appendix D | [Predictive results](../results/posterior_predictive/) | Full-session Par4 draws and observed choices |
| Parameter recovery and sensitivity | Appendix E | [Par4](../results/par4_recovery/), [M4](../results/fixed_target_recovery/) | Synthetic trajectories, generating parameters and fitted draws |
| Own-generator validation | Appendix F | [Results](../results/own_generator/) | Synthetic fits and predictive simulations |
| Cross-model mimicry | Appendix G | [Results](../results/mimicry/) | Synthetic cross-fits and predictive simulations |

See the [posterior archive](../posteriors/README.md) for the input files. The guides below describe the commands and data formats for each analysis.

- [Model fitting](model_fitting.md)
- [Temporal prediction](temporal_prediction.md)
- [Recovery and predictive checks](recovery_and_predictive_checks.md)
- [Calculations from saved inputs](saved_input_analysis.md)
- [Figure generation](figure_reproduction.md)
