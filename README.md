# Reward Maximization versus Burst Minimization in the BART: What Instructions Change and What Models Can Tell Us

**Jamal Amani Rad and Vahid Nejati**

Research materials for our manuscript submitted to the *Journal of Risk and Uncertainty*.

## About the study

We examine how instructional goals influence sequential risky decisions in the Balloon Analogue Risk Task (BART). Sixty male participants completed two counterbalanced sessions of 30 balloons, with instructions to maximize earnings in one session and minimize balloon bursts in the other.

We compare pumping behavior, realized earnings and session effects, and evaluate five models of choice:

| Model | Choice rule |
| --- | --- |
| M0 | Random responding |
| M1 | Constant continuation probability |
| M2 | Pump-index logistic regression |
| M3 | Four-parameter belief-updating model (Par4) |
| M4 | Hierarchical fixed-target model |

Our analyses include full-session conditional log scores, prediction on the final ten balloons, posterior predictive checks, parameter recovery and bidirectional model mimicry. Together, these analyses examine how much of the observed behavior can be explained by simpler choice policies and what the fitted cognitive parameters tell us.

## Data, code and results

| Directory | Contents |
| --- | --- |
| [data/empirical](data/empirical/) | 3,600 balloon records, model inputs, session order and recorded earnings |
| [data/synthetic](data/synthetic/) | Generating parameters and simulated trajectories |
| [src](src/) | Statistical analyses, model implementations, fitting, prediction and plotting functions |
| [posteriors](posteriors/) | Posterior samples, sampler statistics and predictive simulations |
| [results](results/) | Numerical results for the manuscript and supplementary analyses |
| [figures](figures/) | Publication figures in PNG, PDF and SVG |
| [scripts](scripts/) | Analysis, fitting, verification and figure-generation commands |
| [environment](environment/) | Software versions and dependencies |
| [provenance](provenance/) | Source information, fitting settings and file checksums |

The experimental [data dictionary](data/empirical/DATA_DICTIONARY.md) explains participant indices, outcome coding and the monetary records. The [posterior archive guide](posteriors/README.md) describes the arrays and their joint-draw order.

## Manuscript and supplementary materials

All 41 publication tables are available as [CSV files](results/publication_tables/), and the 28 publication figures are in [figures/publication](figures/publication/). The [table index](results/publication_tables/TABLE_MANIFEST.csv) and [figure index](figures/FIGURE_MANIFEST.csv) link the published materials to the repository.

![Conditional prediction on balloons 21–30](figures/publication/Main/Figure_2.png)

*Figure 2. Prediction on balloons 21–30 after fitting the first 20 balloons.*

| Supplement | Analysis | Results |
| --- | --- | --- |
| A | Paired behavior, earnings, period and sequence | [Behavior](results/behavior/), [session order](results/session_order/) |
| B | Choice models and hierarchical estimation | [Models](src/models/), [fitting code](src/fitting/) |
| C | Full-session scores and temporal prediction | [Comparison](results/comparison/), [prediction](results/prediction/) |
| D | Experimental posterior predictive checks | [Predictive results](results/posterior_predictive/) |
| E | Parameter recovery and local information | [Par4](results/par4_recovery/), [fixed-target](results/fixed_target_recovery/) |
| F | Own-generator predictive checks | [Results](results/own_generator/), [predictive paths](posteriors/own_generator/) |
| G | Bidirectional model mimicry | [Results](results/mimicry/), [cross-fits](posteriors/mimicry/bidirectional/) |

## Running the code

Clone the repository and use Python 3.13.5 for the analysis and figure scripts. The posterior archive is included in the repository.

```bash
git clone https://github.com/amanirad/bart-instructional-framing.git
cd bart-instructional-framing
python -m pip install -r environment/requirements-verification.txt
python scripts/verify_manifest.py
python scripts/verify_empirical_data.py
python scripts/verify_synthetic_data.py
python scripts/verify_saved_results.py
python -m unittest discover -s tests -v
python scripts/rebuild_figures.py --output outputs/figure_rebuild
```

These commands check the data and selected numerical summaries, run the tests and generate 24 figures. The publication versions of all figures are supplied separately. See the [analysis guide](analyses/README.md) for individual workflows, including [prediction](analyses/temporal_prediction.md), [recovery and predictive checks](analyses/recovery_and_predictive_checks.md), and [calculations from saved inputs](analyses/saved_input_analysis.md).

For new model fits, use the [fitting environment](environment/README.md) and [fitting guide](analyses/model_fitting.md). Par4 uses hBayesDM 1.1.1 with PyStan 2.19.1.1. The condition A Par4 training fit exceeded the tree-depth criterion; its predictive scores are exploratory. The nested-length recovery study is also exploratory.

## Citation

Amani Rad, J., & Nejati, V. (2026). *Reward Maximization versus Burst Minimization in the BART: What Instructions Change and What Models Can Tell Us*. Manuscript submitted to the Journal of Risk and Uncertainty.

Citation metadata is available in [CITATION.cff](CITATION.cff).

## Use of the materials

The repository contains deidentified experimental records and synthetic data. For permission to reuse the original study code and materials, please contact the authors. The bundled [hBayesDM sources](src/models/hbayesdm/) retain their upstream [license](src/models/hbayesdm/LICENSE).
