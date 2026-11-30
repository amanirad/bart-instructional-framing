# Reward Maximization versus Burst Minimization in the BART: What Instructions Change and What Models Can Tell Us

**Jamal Amani Rad and Vahid Nejati**

Data and analysis code accompanying our manuscript submitted to the *Journal of Risk and Uncertainty* (JRU 2026-150).

## Study

We studied how two sets of instructions, maximizing earnings and minimizing balloon bursts, affect sequential risky decisions in the Balloon Analogue Risk Task (BART). Sixty participants completed 30 balloons under each instruction in a counterbalanced design. The analyses examine pumping behavior, realized earnings, session order, and the extent to which cognitive models can distinguish the processes underlying these decisions.

The study compares five models of continuation choices:

| Model | Description |
| --- | --- |
| M0 | Random responding |
| M1 | Constant continuation probability |
| M2 | Pump-index logistic regression |
| M3 | Four-parameter belief-updating model (Par4; hBayesDM 1.1.1) |
| M4 | Hierarchical fixed-target model |

We compare conditional choice scores over the full session and predictions for the final ten balloons. Posterior predictive checks, parameter recovery and synthetic cross-fitting examine model adequacy and the interpretation of the fitted parameters.

## Data and materials

The [experimental data](data/empirical/) contain 3,600 balloon records, condition-specific fitting inputs, session order and recorded earnings for the 60 participants. Variable definitions and coding are given in the [data dictionary](data/empirical/DATA_DICTIONARY.md).

The [synthetic data](data/synthetic/) include the generating parameters and independent trajectories for the recovery and model-mimicry analyses. The [posterior archive](posteriors/README.md) provides the fitted samples and predictive simulations used in the analyses. The samples retain their original joint-draw order.

The [publication tables](results/publication_tables/) contain all 41 tables from the manuscript and supplementary materials. The 28 publication figures are available in [PNG, PDF and SVG formats](figures/publication/).

## Analysis and supplementary materials

| Section | Analysis | Results |
| --- | --- | --- |
| Appendix A | Paired behavior, earnings, period and sequence | [Behavior](results/behavior/), [session order](results/session_order/) |
| Appendix B | Choice models and hierarchical estimation | [Models](src/models/), [fitting code](src/fitting/) |
| Appendix C | Full-session scores and time-ordered prediction | [Comparison](results/comparison/), [prediction](results/prediction/) |
| Appendix D | Experimental posterior predictive checks | [Predictive results](results/posterior_predictive/) |
| Appendix E | Recovery and practical identification | [Par4](results/par4_recovery/), [fixed-target](results/fixed_target_recovery/) |
| Appendix F | Own-generator predictive validation | [Results](results/own_generator/), [predictive paths](posteriors/own_generator/) |
| Appendix G | Bidirectional model mimicry | [Results](results/mimicry/), [cross-fit archive](posteriors/mimicry/bidirectional/) |

## Running the analyses

Use Python 3.13.5 for the verification and figure scripts. From the repository root:

```bash
python -m pip install -r environment/requirements-verification.txt
python scripts/verify_manifest.py
python scripts/verify_empirical_data.py
python scripts/verify_synthetic_data.py
python scripts/verify_saved_results.py
python -m unittest discover -s tests -v
python scripts/rebuild_figures.py --output outputs/figure_rebuild
```

These commands check the data and selected numerical results, run the unit tests and generate 24 figures in a separate output directory. The [analysis guide](analyses/README.md) describes the individual analyses, including [scoring with saved posterior samples](analyses/temporal_prediction.md), [recovery and predictive checks](analyses/recovery_and_predictive_checks.md), [saved-input analysis](analyses/saved_input_analysis.md) and [figure generation](analyses/figure_reproduction.md).

For model fitting, use the separate [fitting environment](environment/README.md) and follow the [fitting guide](analyses/model_fitting.md). The original Par4 training fit in condition A exceeded the tree-depth criterion; its predictive scores are exploratory. The nested-length recovery comparison is also exploratory.

## Citation and use

Please cite the accompanying study when using these materials. Author and repository information is available in [CITATION.cff](CITATION.cff). The repository contains deidentified experimental records and synthetic data.

The bundled hBayesDM sources retain their [upstream license](src/models/hbayesdm/LICENSE). Please contact the authors for permission to reuse the original project code and materials.
