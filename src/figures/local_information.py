"""Regenerate publication artwork from existing numerical summaries."""
from __future__ import annotations

import hashlib

from pathlib import Path

import matplotlib

import matplotlib.pyplot as plt

from matplotlib.lines import Line2D

from matplotlib.ticker import LogLocator, NullFormatter

import numpy as np

import pandas as pd

PARAMETER_SETS = (2, 3, 7, 28, 58)

BALLOON_COUNTS = (30, 200)

REPLICATES = tuple(range(1, 11))

EXPECTED_SHA256 = "c5bbc7891203de8b59848de02a9cc4a3baebdc74f5ca0d155629850244adad03"

REQUIRED = {
    "subjID", "replication", "n_balloons", "n_observed_decisions",
    "conditional_min_information_eigenvalue", "effective_min_information_eigenvalue",
    "full_four_parameter_min_information_eigenvalue", "remaining_information_fraction",
    "conditional_2D_sensitivity_cosine", "conditional_2D_condition_number", "nuisance_rank",
}

BLACK, GRAY, PALE, VERY_PALE = "#111111", "#777777", "#B3B6B9", "#DDDFE1"

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def verify(data: pd.DataFrame) -> None:
    absent = REQUIRED.difference(data.columns)
    if absent:
        raise ValueError(f"Missing columns: {sorted(absent)}")
    if len(data) != 100 or data[list(REQUIRED)].isna().any().any():
        raise ValueError("Expected 100 complete information-audit records")
    if data.duplicated(["subjID", "replication", "n_balloons"]).any():
        raise ValueError("Duplicate simulation identifiers")
    expected = {(s, r, n) for s in PARAMETER_SETS for r in REPLICATES for n in BALLOON_COUNTS}
    actual = set(zip(data.subjID, data.replication, data.n_balloons))
    if actual != expected:
        raise ValueError("Information-audit design is incomplete or inconsistent")
    cols = list(REQUIRED.difference({"subjID", "replication", "n_balloons"}))
    if not np.isfinite(data[cols].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite observed-state information statistic")
    if (data.n_observed_decisions < data.n_balloons).any():
        raise ValueError("Fewer decisions than balloons")
    if (data.nuisance_rank != 2).any():
        raise ValueError("Unexpected nuisance sensitivity rank")
    cond = data.conditional_min_information_eigenvalue.to_numpy(dtype=float)
    adjusted = data.effective_min_information_eigenvalue.to_numpy(dtype=float)
    full = data.full_four_parameter_min_information_eigenvalue.to_numpy(dtype=float)
    fraction = data.remaining_information_fraction.to_numpy(dtype=float)
    if not (np.all(cond > 0) and np.all(adjusted > 0) and np.all(full > 0)):
        raise ValueError("Information spectra contain nonpositive entries")
    if (adjusted > cond * (1 + 1e-7) + 1e-10).any():
        raise ValueError("Nuisance adjustment increased weakest-direction information")
    np.testing.assert_allclose(fraction, adjusted / cond, rtol=1e-5, atol=1e-12)
    if ((fraction < 0) | (fraction > 1 + 1e-6)).any():
        raise ValueError("Weakest-direction retention ratio out of bounds")
    if (data.conditional_2D_condition_number < 1).any():
        raise ValueError("Unexpected two-parameter information condition number")
    if (data.conditional_2D_sensitivity_cosine.abs() > 1 + 1e-10).any():
        raise ValueError("Invalid sensitivity cosine")
    checkpoints = {
        (7, 30, "effective_min_information_eigenvalue"): 1.4198326276263141e-14,
        (7, 30, "remaining_information_fraction"): 6.3189441e-11,
        (58, 30, "effective_min_information_eigenvalue"): 0.033855348985369335,
        (3, 200, "effective_min_information_eigenvalue"): 0.018878179,
    }
    for (sid, n, metric), expected_value in checkpoints.items():
        observed = data.loc[(data.subjID == sid) & (data.n_balloons == n), metric].median()
        np.testing.assert_allclose(observed, expected_value, rtol=1e-6, atol=5e-14)

def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.0,
        "axes.labelsize": 10.3, "axes.labelweight": "medium",
        "axes.linewidth": 1.16, "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0, "xtick.major.size": 4.3,
        "xtick.major.width": 1.0, "ytick.major.width": 1.0,
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "svg.fonttype": "none", "pdf.fonttype": 42,
    })

def axes_style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    ax.tick_params(direction="out", top=False, right=False)
    ax.set_xlim(-0.55, len(PARAMETER_SETS) - 0.45)
    ax.set_xticks(range(len(PARAMETER_SETS)), [str(v) for v in PARAMETER_SETS])
    ax.set_xlabel("Generating vector ID")

def letter(ax, label):
    ax.text(-.11, 1.03, label, transform=ax.transAxes,
            fontsize=12.5, fontweight="bold", ha="left", va="bottom", clip_on=False)

def base_points(ax, sub, metric, *, log=False, hollow=False, offset=0.0,
                medians=True, color=GRAY, size=23):
    for pos, sid in enumerate(PARAMETER_SETS):
        vals = sub.loc[sub.subjID == sid].sort_values("replication")[metric].to_numpy(dtype=float)
        x = pos + np.linspace(-.17, .17, len(vals)) + offset
        ax.scatter(x, vals, s=size, color=color if not hollow else None,
                   edgecolors=GRAY if hollow else "none",
                   facecolors="none" if hollow else color,
                   lw=.9 if hollow else 0, zorder=3, alpha=.85)
        if medians:
            median = float(np.median(vals))
            ax.plot([pos - .23 + offset, pos + .23 + offset],
                    [median, median], color=BLACK, lw=2.25, zorder=5)
    axes_style(ax)
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=(2, 5)))
        ax.yaxis.set_minor_formatter(NullFormatter())

def panel_cos(ax, data, n):
    sub = data.loc[data.n_balloons == n]
    base_points(ax, sub, "conditional_2D_sensitivity_cosine")
    ax.set_ylim(.795, 1.012)
    ax.set_ylabel("Sensitivity cosine")
    ax.set_title(f"{n} balloons", fontsize=10.5, pad=8)

def panel_fraction(ax, data, n):
    sub = data.loc[data.n_balloons == n]
    base_points(ax, sub, "remaining_information_fraction", log=True)
    ax.set_ylim(1e-12, 2.2)
    ax.set_ylabel("Weakest-direction retention ratio (log)")
    ax.set_title(f"{n} balloons", fontsize=10.5, pad=8)

def panel_eigen_pair(ax, data, n):
    sub = data.loc[data.n_balloons == n]
    for pos, sid in enumerate(PARAMETER_SETS):
        values = sub.loc[sub.subjID == sid].sort_values("replication")
        for index, (_, row) in enumerate(values.iterrows()):
            shift = (index - 4.5) * .019
            x0, x1 = pos -.13 + shift, pos + .13 + shift
            c = float(row.conditional_min_information_eigenvalue)
            e = float(row.effective_min_information_eigenvalue)
            ax.plot([x0, x1], [c, e], color=VERY_PALE, lw=.65, zorder=1)
            ax.scatter(x0, c, s=20, facecolors="white", edgecolors=GRAY,
                       linewidth=.8, zorder=3)
            ax.scatter(x1, e, s=20, color=BLACK, edgecolors="none", zorder=3)
        ax.hlines(np.median(values.conditional_min_information_eigenvalue),
                  pos-.25, pos-.05, color=BLACK, lw=2.1, zorder=5)
        ax.hlines(np.median(values.effective_min_information_eigenvalue),
                  pos+.05, pos+.25, color=BLACK, lw=2.1, zorder=5)
    axes_style(ax)
    ax.set_yscale("log")
    ax.set_ylim(1e-15, 1e3)
    ax.set_ylabel("Minimum information eigenvalue (log)")
    ax.set_title(f"{n} balloons", fontsize=10.5, pad=8)

def panel_full(ax, data, n):
    sub = data.loc[data.n_balloons == n]
    base_points(ax, sub, "full_four_parameter_min_information_eigenvalue", log=True)
    ax.set_ylim(1e-16, 1e2)
    ax.set_ylabel("Minimum full-4D eigenvalue (log)")
    ax.set_title(f"{n} balloons", fontsize=10.5, pad=8)

def write_figure(fig, path_no_ext):
    path_no_ext.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        target = path_no_ext.with_suffix("." + ext)
        if target.exists():
            raise FileExistsError(str(target))
        fig.savefig(target, dpi=260, bbox_inches="tight", pad_inches=.11)
    plt.close(fig)

def make_figure(data, out, name, panels, *, legend=None):
    number = len(panels)
    if number == 4:
        fig, axes = plt.subplots(2, 2, figsize=(9.0, 7.3))
        fig.subplots_adjust(left=.085, right=.985, top=.948,
                            bottom=.12 if legend else .092, wspace=.32, hspace=.45)
    elif number == 2:
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
        fig.subplots_adjust(left=.083, right=.99, top=.9,
                            bottom=.23 if legend else .175, wspace=.34)
    else:
        raise ValueError("Expected 2 or 4 panels")
    for j, (ax, (function, n)) in enumerate(zip(axes.flat, panels)):
        function(ax, data, n)
        letter(ax, "ABCD"[j])
    if legend:
        fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5,.025),
                   ncol=len(legend), fontsize=8.5, frameon=False,
                   columnspacing=1.9, handletextpad=.5)
    write_figure(fig, out / "combined" / name)

FIGURES = ('FigS_LocalInformationOverview_4Panel',)

def build(source, output):
    path = source / 'diagnostics_observed_state_information_all_replications.csv'
    assert sha256(path) == EXPECTED_SHA256, path
    data = pd.read_csv(path)
    verify(data)
    setup_style()
    make_figure(data, output, FIGURES[0], [(panel_cos,30),(panel_fraction,30),(panel_eigen_pair,30),(panel_full,30)])

