# Figures

The publication directory contains all 28 manuscript and supplementary figures in PNG, PDF and SVG formats. Figure 3 and Figures D1, E5 and E6 contain raster artwork in their PDF and SVG versions.

Run the figure builders from the repository root:

```bash
python scripts/rebuild_figures.py --output outputs/figure_rebuild
```

Choose a new output directory for each run. The optional `--family` argument selects a figure family. The builders read the numerical tables and generate 24 figures in PNG, PDF and SVG formats. Figure 3 and Figures D1, E5 and E6 have an alternative layout in the builders. Figures 1, 2, A1 and C1 are available as publication artwork.

[FIGURE_MANIFEST.csv](../figures/FIGURE_MANIFEST.csv) lists the publication files and their checksums.
