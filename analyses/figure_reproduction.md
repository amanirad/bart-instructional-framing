# Figure reproduction

From the repository root, install the verification environment and run:

```bash
python scripts/rebuild_figures.py --output outputs/figure_rebuild
```

The output directory must not exist. `--family` selects one family; the registry in `src/figures/registry.py` maps each family to its source tables and manuscript labels. The ten builders retain the numerical checks and plotting functions of the archived analyses, with portable paths. They read the existing aggregate and synthetic-result tables rather than fitting models or generating new posterior predictive samples.

All 24 included publication figures can be rebuilt in PNG, PDF and SVG. An additional fixed-target recovery hyperparameter figure is produced in its family subdirectory. The archived publication figures remain unchanged. Rebuilt graphics are not required to be byte-identical: rendering libraries and metadata can differ. Source hashes and the comparison of rebuilt and publication PNGs are recorded in `provenance/portable_figure_sources.csv` and `provenance/figure_rebuild_qa.csv`. Figures 1 and A1 await monetary-data reconciliation; Figures 2 and C1 await participant-level disclosure review.
