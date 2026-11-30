# Reward Maximization versus Burst Minimization in the BART: What Instructions Change and What Models Can Tell Us

Jamal Amani Rad and Vahid Nejati

## Study

We examined how instructions to maximize earnings or minimize balloon bursts affect decisions in the Balloon Analogue Risk Task (BART). Sixty participants completed two counterbalanced sessions of 30 balloons. We compared paired behavioral outcomes and five conditional choice models: random responding (M0), constant continuation probability (M1), pump-index logistic regression (M2), the four-parameter belief-updating model (M3, Par4), and a hierarchical fixed-target model (M4). We also assessed prediction on the final ten balloons, posterior predictive performance, parameter recovery and cross-model mimicry.

## Repository structure

| Directory | Contents |
| --- | --- |
| `data/` | Experimental trials, session order, earnings, model inputs and synthetic datasets |
| `src/` | Model implementations, analysis functions and plotting routines |
| `posteriors/` | Empirical posterior draws, sampler diagnostics, predictive replicates and synthetic recovery draws |
| `analyses/` | Analysis methods and execution instructions |
| `results/` | Numerical results and 41 manuscript and supplementary tables |
| `figures/publication/Main/` | Figures 1–3 |
| `figures/publication/Supplementary_Materials/` | Figures A1, C1, D1, E1–E12, F1–F4 and G1–G6 |
| `scripts/` | Data checks, model fitting, posterior export, analysis and figure generation |
| `tests/` | Numerical and input-validation tests |
| `environment/` | Software versions |
| `provenance/` | Source information, sampling settings and file checksums |

## Data

The experimental dataset contains 3,600 trials from 60 participants. The study index links the two conditions. The condition-specific CSVs provide the inputs to the fitted models. Participant-level files contain session sequence, outcome counts and recorded monetary totals. We use the recorded condition totals for the paired earnings analysis in Table 1.

The synthetic recovery experiments use 60 generating vectors per model and ten independent trajectories for each cohort. The full trajectories contain 200 balloons per person for Par4 and 30 for M4. Simulations assume a discrete uniform threshold distribution over integers 1–128. See the [data guide](data/README.md) and [experimental data dictionary](data/empirical/DATA_DICTIONARY.md).

## Posterior samples

The eight empirical fits contain 40,000 retained joint posterior draws across the two models, two conditions and two fitting windows. We provide the original chain arrays and sampler fields, together with the permuted Par4 draws and 500 predictive replicates per condition. The ten Par4 recovery fits provide 80,000 permuted joint draws and numerical fit reports. The ten fixed-target recovery fits provide 40,000 joint draws in their original chain order, along with scalar labels, Stan inputs and recovery tables. See the [posterior file guide](posteriors/README.md).

## Running the code

From the repository root, install the verification dependencies and run:

```bash
python -m pip install -r environment/requirements-verification.txt
python scripts/verify_manifest.py
python scripts/verify_synthetic_data.py
python scripts/verify_empirical_data.py
python scripts/verify_saved_results.py
python -m unittest discover -s tests -v
python scripts/rebuild_figures.py --output outputs/figure_rebuild
```

The figure builders generate 24 figures from the numerical tables. Figures 3, D1, E5 and E6 use an alternative graphical layout. The publication directory contains all 28 manuscript figures; generators for Figures 1, 2, A1 and C1 remain to be supplied. The [figure guide](analyses/figure_reproduction.md) describes the output formats.

Full-session scores describe fit to the observed sessions. Temporal prediction uses the posterior fitted to balloons 1–20 and the observed feedback history. The condition A Par4 training fit failed the strict tree-depth criterion, so its predictive scores are exploratory. The nested-length recovery study also includes exploratory fits; see the diagnostic tables.

## Analysis guides

The [analysis guide](analyses/README.md) lists the workflows and numerical outputs. [Model fitting](analyses/model_fitting.md) describes the M0–M4 implementations and sampling settings. [Temporal prediction](analyses/temporal_prediction.md), [recovery and predictive checks](analyses/recovery_and_predictive_checks.md), and [saved-input analysis](analyses/saved_input_analysis.md) explain the required inputs and scoring conventions.

The included tests and saved-result checks cover the released numerical inputs. The empirical posterior archives are included in `posteriors/`. The Par4 and fixed-target recovery archives are supplied in `posteriors/recovery/`. The exploratory nested-length archive includes the nine original fitting lengths, the N15 sensitivity fit, original inputs and diagnostic records. The bidirectional cross-fit archive in `posteriors/mimicry/bidirectional/` supplies the original cross-fit draws, sampler statistics, selected PPC indices, trajectories and numerical records for Appendix G. The own-generator archive in `posteriors/own_generator/` supplies the 5,120 stored predictive paths, original draw indices and source receipts for Appendix F. Model refitting uses the sampler environment. The original hBayesDM 1.1.1 model files are provided with their upstream licence. The repository-wide code licence is pending.
