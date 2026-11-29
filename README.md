# Reward Maximization versus Burst Minimization in the BART: What Instructions Change and What Models Can Tell Us

Jamal Amani Rad and Vahid Nejati

## Study

We examined how instructions to maximize earnings or minimize balloon bursts change decisions in the Balloon Analogue Risk Task (BART). Sixty participants completed two counterbalanced sessions of 30 balloons. We compared paired behavioral outcomes and fitted five conditional choice models: random responding (M0), constant continuation probability (M1), pump-index logistic regression (M2), the four-parameter belief-updating model (M3, Par4), and a hierarchical fixed-target model (M4). We also examined prediction on the final ten balloons, posterior predictive performance, parameter recovery and cross-model mimicry.

## Repository structure

| Directory | Contents |
| --- | --- |
| `data/` | Experimental trials and model inputs; synthetic generating parameters and trajectories |
| `src/` | Model implementations, analysis functions and figure-generation code |
| `analyses/` | Analysis methods, inputs and execution instructions |
| `results/` | Numerical results and all 41 manuscript and supplementary tables |
| `figures/publication/Main/` | Figures 1–3 |
| `figures/publication/Supplementary_Materials/` | Figures A1, C1, D1, E1–E12, F1–F4 and G1–G6 |
| `scripts/` | Data checks, figure generation, saved-input analyses and conditional prediction |
| `tests/` | Numerical and input-validation tests |
| `environment/` | Software versions |
| `provenance/` | File checksums and source information |

## Data

The synthetic recovery experiments use 60 generating vectors per model and ten independent trajectories for each cohort. The complete trajectories contain 200 balloons per person for Par4 and 30 for M4. The synthetic threshold distribution is discrete uniform from 1 to 128. This assumption does not independently establish the threshold law of the original experiment. See [data documentation](data/README.md) for the input format.

We provide 3,600 experimental trial records for 60 participants and the two condition-specific model inputs in `data/empirical/`. The study indices link the two conditions. The trial records contain the five scientific fields and omit administrative spreadsheet references. The corresponding model inputs retain their original row order and coding. See the [data dictionary](data/empirical/DATA_DICTIONARY.md). We also provide the recorded session sequence, outcome counts and monetary totals for all 60 participants. Table 1 reports the paired contrast using these monetary records. The original workbook and individual posterior draws are not included. The earnings panels of the supplied publication figures have not yet been independently regenerated from the released records. The trial-level payout rule has not been independently verified. Access to participant-level data is governed by participant consent and ethical approval.

## Running the code

Install the verification dependencies in a separate Python environment. Run the following commands from the repository root:

```bash
python -m pip install -r environment/requirements-verification.txt
python scripts/verify_manifest.py
python scripts/verify_synthetic_data.py
python scripts/verify_empirical_data.py
python scripts/verify_saved_results.py
python -m unittest discover -s tests -v
python scripts/rebuild_figures.py --output outputs/figure_rebuild
```

The figure builders use saved numerical results. They regenerate 24 figures in a separate directory and leave the publication artwork unchanged. Four of these builders (Figures 3, D1, E5 and E6) still use the preceding graphical layout; the final artwork is included in the publication folder. The remaining four figures (1, 2, A1 and C1) do not yet have portable generators. See [figure reproduction](analyses/figure_reproduction.md). The [analysis guide](analyses/README.md) explains the model comparisons, recovery studies and predictive checks. The [temporal prediction guide](analyses/temporal_prediction.md) describes the required training-posterior inputs.

Full-session scores are descriptive leave-in scores. Prediction on balloons 21–30 uses the training posterior and observed feedback. The condition A Par4 training fit did not meet the strict sampling diagnostic criterion. Recovery across varying session lengths includes exploratory fits with unsuccessful diagnostics. These limitations are retained in the numerical tables.

## Reproduction and access

The verification and plotting commands do not fit models or regenerate posterior draws. The saved-result checks reproduce selected recovery, local-information and synthetic predictive summaries from the included numerical inputs. See [saved-input analysis](analyses/saved_input_analysis.md) for the thirteen analysis workflows, the required original posterior files and their verification status. The archived Par4 Stan source, Python wrapper and preprocessor from hBayesDM 1.1.1 are included with the upstream licence and Stan include. Our fixed-target Stan model is included separately. See [model fitting](analyses/model_fitting.md) and [recovery and predictive checks](analyses/recovery_and_predictive_checks.md) for the fitting routines, posterior formats, simulations and documented limitations. We transferred the selected analysis routines without running new fits or simulations. The workflows requiring the original fits, the nested fitting runner, and the remaining figure and table generators require further verification. Code licensing and final release review remain outstanding.
