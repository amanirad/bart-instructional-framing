# Figures

The publication directory contains the 28 manuscript and supplementary figures in PNG, PDF and SVG formats. Figures 3, D1, E5 and E6 use embedded raster images in the PDF and SVG files.

Run the following command from the repository root, choosing a fresh output directory:

```bash
python scripts/rebuild_figures.py --output outputs/figure_rebuild
```

Use `--family` to select a family of plots. The builders read numerical tables and generate PNG, PDF and SVG files. They cover 24 figures; Figures 3, D1, E5 and E6 use an alternative layout. Figures 1, 2, A1 and C1 are supplied as publication artwork, with generators still to be supplied. The output directory keeps regenerated figures separate from the publication artwork. `figures/FIGURE_MANIFEST.csv` gives the file information and checksums.
