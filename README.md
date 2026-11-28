# Discriminating Positive and Negative Components of Risky Decision Making Through Instructional Framing and Cognitive Modeling

Vahid Nejati and Jamal Amani Rad

## Overview

This repository accompanies a study of instructional framing in the Balloon Analogue Risk Task (BART). The experiment compares reward-maximization and burst-minimization instructions in a paired design. The computational analyses compare random responding, constant and pump-index continuation policies, the hierarchical four-parameter model (Par4), and a hierarchical fixed-target model.

## Repository status

This is an initial research repository under development. The first commit of the analysis materials contains independent conditional-likelihood code, baseline policies, a fixed-target Stan definition and lightweight tests. The full analysis archive, synthetic datasets, numerical results and publication figures will be added following verification. No participant-level experimental data are included at this stage.

## Verification

Install the verification dependencies in a separate Python environment, then run from the repository root:

```bash
python -m pip install -r environment/requirements-verification.txt
python -m unittest discover -s tests -v
```

The tests check the conditional choice likelihood, belief updating and the fixed-target limit. They do not fit models or reproduce archived posterior draws.

## Data and code availability

Access to anonymized participant-level data is subject to participant consent and ethical approval. The synthetic threshold distribution is an assumption of the simulation studies, not independent verification of the experimental task software.

Full30 scores are descriptive leave-in scores; First20/Last10 scores are conditional on observed feedback. The First20 Par4 fit for condition A did not pass the strict sampling diagnostic screen. The monetary comparison remains provisional.

The official Par4 implementation is provided by hBayesDM 1.1.1 (Ahn, Haines & Zhang, 2017; DOI: 10.1162/CPSY_a_00002). The independent likelihood implementation here is not the original package source. The fixed-target Stan model is a custom reduced model with moment-calibrated, rather than exactly matched, priors.

Licensing and access conditions will be finalized before public release.
