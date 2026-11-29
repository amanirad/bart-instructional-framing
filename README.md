# Discriminating Positive and Negative Components of Risky Decision Making Through Instructional Framing and Cognitive Modeling

Vahid Nejati and Jamal Amani Rad

## Overview

This repository is intended to accompany the study of instructional framing in the Balloon Analogue Risk Task (BART). The experiment compares reward-maximization and burst-minimization instructions in a paired design. The computational analyses compare random responding, constant and pump-index continuation policies, the hierarchical four-parameter model (Par4), and a hierarchical fixed-target model.

## Repository structure

```
data/             Synthetic generating parameters and trajectories
src/              Model definitions and analysis kernels
analyses/         Analysis descriptions and execution requirements
results/          Numerical source tables and publication tables
figures/          Publication figures cleared for candidate staging
scripts/          Data and file-integrity verification
tests/            Conditional likelihood checks
environment/      Software versions
provenance/       File inventory and checksums
```

## Verification

From the repository root, run:

```bash
python scripts/verify_manifest.py
python scripts/verify_synthetic_data.py
python -m unittest discover -s tests -v
```

The first two commands use the Python standard library. The analysis-kernel tests require NumPy, SciPy, pandas and statsmodels (see `environment/`). These commands do not fit models, modify data or reproduce posterior draws.

## Data and scope

Each model's synthetic cohort contains 60 fixed generating vectors and ten independent realizations. The synthetic explosion thresholds are independent discrete uniform integers from 1 to 128; this is a simulation assumption, not independent verification of the experimental task software. Real participant-level data and posterior draws are excluded from this candidate. Access to anonymized participant-level data is subject to participant consent and ethical approval.

The numerical tables include archived aggregate outputs and the displayed values of the manuscript tables. The latter retain publication rounding and are not a substitute for full-precision analysis inputs. The First20 Par4 fit in condition A did not pass the strict sampling diagnostic screen; the corresponding held-out score is qualified. Nested-length recovery results with unsuccessful diagnostics remain exploratory. The monetary comparison remains provisional and is not included in this candidate. Model scores use voluntary choice opportunities; an explosion censors the unobserved stop decision. Full30 scores are descriptive leave-in scores and the First20/Last10 comparison is conditional on observed feedback.

## Reproducing figures and conditional prediction

```bash
python scripts/rebuild_figures.py --output outputs/figure_rebuild
```

The command rebuilds all 24 included publication figures from the numerical source tables in three formats. The publication files themselves are immutable. See [figure reproduction](analyses/figure_reproduction.md) for the figure registry and rendering checks. The [temporal prediction guide](analyses/temporal_prediction.md) documents the conditional scoring command and required First20 posterior exports. [Historical fitting settings](analyses/model_fitting.md) are documented separately.

## Release status

This is a staging candidate for author and rights review, not a complete executable reproduction or a published release. Figure reconstruction and unit tests have been run locally. Full model fitting, posterior export, real-data scoring, predictive simulation and recovery/mimicry execution workflows remain to be validated. The original Par4 implementation is from hBayesDM 1.1.1 (Ahn, Haines & Zhang, 2017; DOI: 10.1162/CPSY_a_00002); the upstream licence and Stan include must accompany any redistribution. Licensing of author-created materials and data access will be finalized before release.
