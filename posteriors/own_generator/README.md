# Own-generator posterior predictive validation

This archive accompanies Appendix F. M3 denotes Par4 (hBayesDM 1.1.1), and M4 denotes the hierarchical fixed-target model. Each model has ten independently generated 30-balloon datasets from its own fixed cohort of 60 synthetic participants. We use 256 predictive paths per dataset, giving 5,120 paths and 9,216,000 simulated balloon episodes.

## Files

Each `rep_XX/` directory contains the original M3 and M4 compressed trajectory CSVs, their zero-based posterior draw indices and the source posterior checksums. The fitting datasets and posterior arrays are in [data/synthetic](../../data/synthetic/) and [posteriors/recovery](../recovery/). The source plan maps the fitting inputs and posterior locations to the repository. Fit-report aliases retain the historical report digests; the published reports may use different path strings.

`FILE_INDEX.csv` records the source and release checksums, including the five [predictive tables](../../results/own_generator/predictive_checks/). The original runner, launcher and completion manifest are retained in the study archive. The independent validation records are in [provenance](../../provenance/own_generator_validation.json). `SHA256SUMS` lists the checksums of this directory's contents.

## Results

The stored paths reproduce all 3,960 rows of the five original numerical tables. The group-level 95% predictive intervals cover 52 of 60 summaries for Par4 and 60 of 60 for M4. Par4 misses occur in replications 1, 3 and 9. These coverage counts describe correlated statistics in two different synthetic cohorts. The simulations use uniformly distributed integer burst thresholds from 1 to 128.
