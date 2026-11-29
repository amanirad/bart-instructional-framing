"""Regenerate publication artwork from existing numerical summaries."""
from __future__ import annotations

import csv

import hashlib

import math

from dataclasses import dataclass

from pathlib import Path

import matplotlib

import matplotlib.pyplot as plt

from matplotlib.lines import Line2D

from matplotlib.patches import Patch

import numpy as np

import pandas as pd

from scipy import stats

PARAMETERS = (
    ("phi", r"$\phi$", (0.945, 1.007), 1),
    ("eta", r"$\eta\;(\times10^{-3})$", (0.0, 7.2), 1000),
    ("gam", r"$\gamma$", (0.0, 2.17), 1),
    ("tau", r"$\tau$", (0.0, 0.330), 1),
)

P_LABEL = {p[0]: p[1] for p in PARAMETERS}

BLACK = "#111111"

GRAY = "#777777"

LIGHT = "#C9CCCE"

VERY_LIGHT = "#E4E5E5"

def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.labelsize": 10.6,
        "axes.labelweight": "medium",
        "axes.linewidth": 1.13,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.major.size": 4,
        "ytick.major.size": 4,
        "svg.fonttype": "none",  # Preserve vector text for editing.
        "pdf.fonttype": 42,
        "pdf.use14corefonts": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
    })

def frame(ax, *, identity=False) -> None:
    ax.grid(False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(direction="out", top=False, right=False)
    if identity:
        ax.axline((0, 0), (1, 1), ls=(0, (5, 4)), lw=1.0,
                  color=GRAY, zorder=1)

def panel_label(ax, letter: str) -> None:
    ax.text(-0.11, 1.035, letter, transform=ax.transAxes, fontweight="bold",
            fontsize=12.5, ha="left", va="bottom", clip_on=False)

def save(fig, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        path = destination.with_suffix("." + ext)
        if path.exists():
            raise FileExistsError(f"Refusing to replace existing figure: {path}")
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

FIGURES = ('FigS_Recovery_ErrorMetrics_2Panel',)

def build(source, output):
    from src.figures.par4_recovery import validate_sources
    audit = validate_sources(source)
    t = {'replication': pd.DataFrame(audit['repmap'].values())}
    for field in ('bias','rmse'):
        t['replication'][field] = t['replication'][field].astype(float)
    style()
    out = output
    # Bias and RMSE have different native parameter units. Eta is rescaled
    # to 10^-3 for readability; its raw values remain unchanged in the tables.
    error_specs = (
        ("bias", "Signed bias", "Bias (parameter units)", 0.),
        ("rmse", "Root mean squared error", "RMSE (parameter units)", None),
    )
    errors_fig, errors_axes = plt.subplots(1, 2, figsize=(9.3, 3.9),
                                           constrained_layout=False)
    errors_fig.subplots_adjust(left=.075, right=.98, top=.94,
                               bottom=.24, wspace=.27)
    for letter, ax, (metric, title, ylab, reference) in zip("AB", errors_axes, error_specs):
        for index, (parameter, _, _, factor) in enumerate(PARAMETERS):
            vals = t["replication"].query("parameter == @parameter")[metric].to_numpy() * factor
            assert len(vals) == 10 and np.isfinite(vals).all()
            x = index + (np.arange(10) - 4.5) * .028
            ax.scatter(x, vals, color=GRAY, alpha=.80, s=17, linewidth=0, zorder=3)
            ax.hlines(vals.mean(), index-.21, index+.21, lw=2.35, color=BLACK, zorder=4)
        ax.set_xlim(-.55, 3.55)
        ax.set_xticks(range(4), [r"$\phi$", r"$\eta$", r"$\gamma$", r"$\tau$"])
        if reference is not None:
            ax.axhline(reference, color=GRAY, lw=1.0, ls=(0, (4, 3)), zorder=1)
        ax.set_title(title, fontsize=10.7, pad=7)
        ax.set_ylabel(ylab)
        frame(ax)
        panel_label(ax, letter)
    errors_fig.text(.5, .095,
        r"$\eta$ values are multiplied by $10^3$; other parameters use native units."
        "  Cross-parameter magnitudes are not directly comparable.",
        ha="center", va="center", fontsize=8.1, color=BLACK)
    save(errors_fig, out / 'FigS_Recovery_ErrorMetrics_2Panel')

