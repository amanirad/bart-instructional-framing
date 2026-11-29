"""Regenerate publication artwork from existing numerical summaries."""
from __future__ import annotations

import hashlib

from pathlib import Path

import matplotlib

import matplotlib.pyplot as plt

from matplotlib.lines import Line2D

import numpy as np

import pandas as pd

VECTORS = (2, 3, 7, 28, 58)

REPLICATIONS = tuple(range(1, 11))

PREDICTION_HASH = "bcbcc2b646fd11ab8198c09bae74bbff34fa53e1226b35870bea5ef5b06709d4"

COMPOSITE_HASH = "5c42eac4d9b0d1e52e349c25126fe96775cdaed96c86289a9cb67c39a126fea3"

BLACK, GRAY, PALE = "#111111", "#737373", "#D3D6D8"

def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()

def checked_read(path: Path, digest: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = sha256_file(path)
    if actual != digest:
        raise ValueError(f"Source checksum differs for {path.name}: {actual}")
    return pd.read_csv(path)

def verify_sources(pred: pd.DataFrame, comp: pd.DataFrame) -> None:
    """Verify key uniqueness, saved score identities, posterior intervals and checkpoints."""
    required_pred = {
        "replication", "subjID", "train_delta_log_score_fitted_minus_true",
        "eval_delta_log_score_fitted_minus_true", "eval_delta_log_score_per_decision",
        "eval_absolute_mean_pump_probability_difference", "eval_n_observed_decisions",
    }
    required_comp = {
        "replication", "subjID", "true_gamma_tau", "posterior_mean_gamma_tau",
        "gamma_tau_q025", "gamma_tau_q975", "gamma_tau_95_covered",
        "true_initial_pump_probability", "posterior_mean_initial_pump_probability",
        "initial_pump_probability_q025", "initial_pump_probability_q975",
        "initial_probability_95_covered", "posterior_corr_gamma_tau",
        "posterior_corr_phi_gamma_tau",
    }
    for name, data, required in (("predictive", pred, required_pred),
                                 ("composite", comp, required_comp)):
        absent = required.difference(data.columns)
        if absent:
            raise ValueError(f"Missing {name} columns: {sorted(absent)}")
        if len(data) != 50 or data.duplicated(["replication", "subjID"]).any():
            raise ValueError(f"Incorrect {name} row count or duplicate index")
        expected = {(r, v) for r in REPLICATIONS for v in VECTORS}
        observed = set(map(tuple, data[["replication", "subjID"]].itertuples(index=False, name=None)))
        if observed != expected:
            raise ValueError(f"Incorrect replication/vector pairing in {name}")
        numeric = data.select_dtypes(include=[np.number]).to_numpy(dtype=float)
        if not np.isfinite(numeric).all():
            raise ValueError(f"Nonfinite {name} measurements")
    if (pred.eval_n_observed_decisions <= 0).any():
        raise ValueError("Invalid number of observed held-out pump decisions")
    derived_delta = pred.eval_delta_log_score_fitted_minus_true / pred.eval_n_observed_decisions
    if not np.allclose(derived_delta, pred.eval_delta_log_score_per_decision, atol=1e-12, rtol=1e-10):
        raise ValueError("Per-decision log score fails recomputation")
    if not pred.eval_absolute_mean_pump_probability_difference.between(0, 1).all():
        raise ValueError("Absolute pump-probability difference out of range")
    for prefix, truth, estimate, coverage in (
        ("gamma_tau", "true_gamma_tau", "posterior_mean_gamma_tau", "gamma_tau_95_covered"),
        ("initial_pump_probability", "true_initial_pump_probability", "posterior_mean_initial_pump_probability", "initial_probability_95_covered"),
    ):
        if prefix == "gamma_tau":
            low, high = comp.gamma_tau_q025, comp.gamma_tau_q975
        else:
            low, high = comp.initial_pump_probability_q025, comp.initial_pump_probability_q975
        if not ((low <= comp[estimate]) & (comp[estimate] <= high)).all():
            raise ValueError(f"Posterior means outside intervals for {prefix}")
        calculated = (low <= comp[truth]) & (comp[truth] <= high)
        status = comp[coverage].astype(str).str.lower().map({"true": True, "false": False})
        if status.isna().any() or not np.array_equal(calculated.to_numpy(), status.to_numpy()):
            raise ValueError(f"Credible coverage differs from quantiles for {prefix}")
        if comp.groupby("subjID")[truth].nunique().ne(1).any():
            raise ValueError(f"Generating {prefix} changes across replications")
    prob_cols = ["true_initial_pump_probability", "posterior_mean_initial_pump_probability",
                 "initial_pump_probability_q025", "initial_pump_probability_q975"]
    if not comp[prob_cols].apply(lambda x: x.between(0, 1)).all().all():
        raise ValueError("Initial pump probabilities outside [0, 1]")
    if not comp[["posterior_corr_gamma_tau", "posterior_corr_phi_gamma_tau"]].apply(
            lambda x: x.between(-1, 1)).all().all():
        raise ValueError("Posterior correlations outside [-1, 1]")
    predictive_checkpoints = {2: -.016595, 3: -.029602, 7: -.011397,
                              28: -.004051, 58: -.010043}
    for vector, check in predictive_checkpoints.items():
        observed = pred.loc[pred.subjID == vector, "eval_delta_log_score_per_decision"].mean()
        if abs(observed - check) > 6e-7:
            raise ValueError(f"Predictive mean checkpoint mismatch for vector {vector}")
    expected_coverage = {2: (10, 10), 3: (8, 8), 7: (3, 10),
                         28: (10, 10), 58: (9, 10)}
    for vector, (product, initial) in expected_coverage.items():
        part = comp.loc[comp.subjID == vector]
        actual = (int(part.gamma_tau_95_covered.sum()),
                  int(part.initial_probability_95_covered.sum()))
        if actual != (product, initial):
            raise ValueError(f"Credible interval coverage checkpoint mismatch: {vector}")

def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5,
        "axes.labelsize": 10.5, "axes.labelweight": "medium",
        "axes.linewidth": 1.25, "xtick.labelsize": 9.0, "ytick.labelsize": 9.0,
        "xtick.major.size": 4.5, "ytick.major.size": 4.5,
        "xtick.major.width": 1.05, "ytick.major.width": 1.05,
        "svg.fonttype": "none", "pdf.fonttype": 42,
        "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": 300,
    })

def axes_style(ax: plt.Axes) -> None:
    ax.grid(False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(direction="out", top=False, right=False)

def plot_metric(ax: plt.Axes, d: pd.DataFrame, column: str, *, ylabel: str,
                baseline: float, title: str, yscale: str = "linear",
                multiplier: float = 1) -> None:
    # Replicate dots are offset only along the categorical axis, never in value.
    jitter = np.linspace(-.20, .20, 10)
    for i, vector in enumerate(VECTORS):
        rows = d.loc[d.subjID == vector].sort_values("replication")
        values = rows[column].to_numpy(dtype=float) * multiplier
        ax.scatter(i + jitter, values, s=21, color=GRAY, alpha=.68, linewidths=0, zorder=2)
        mean = values.mean()
        ax.hlines(mean, i-.27, i+.27, lw=2.5, color=BLACK, zorder=3)
    ax.axhline(baseline, lw=1.1, color=GRAY, ls=(0, (5, 4)), zorder=1)
    ax.set_xticks(np.arange(len(VECTORS)), [str(vector) for vector in VECTORS])
    ax.set_xlim(-.48, len(VECTORS)-.52)
    ax.set_yscale(yscale)
    ax.set_ylabel(ylabel, labelpad=7)
    ax.set_xlabel("Generating vector ID", labelpad=5)
    ax.set_title(title, loc="left", fontsize=10.3, pad=8, fontweight="medium")
    axes_style(ax)

def make_derived(pred: pd.DataFrame, comp: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = pred.copy()
    c = comp.copy()
    c["gamma_tau_posterior_mean_to_truth_ratio"] = c.posterior_mean_gamma_tau / c.true_gamma_tau
    c["initial_pump_probability_deviation_percentage_points"] = 100.0 * (
        c.posterior_mean_initial_pump_probability - c.true_initial_pump_probability)
    if not (c.gamma_tau_posterior_mean_to_truth_ratio > 0).all():
        raise ValueError("Non-positive ratio for logarithmic composite plot")
    return p, c

def prediction_panel(ax, p, which):
    if which == "delta":
        plot_metric(ax, p, "eval_delta_log_score_per_decision",
                    ylabel="Held-out Δ log score / decision", baseline=0,
                    title="Plug-in fitted minus generating truth")
    else:
        plot_metric(ax, p, "eval_absolute_mean_pump_probability_difference",
                    ylabel="Mean absolute difference in pump probability", baseline=0,
                    title="Fitted vs generating pump probabilities")

def composite_panel(ax, c, which):
    if which == "product":
        plot_metric(ax, c, "gamma_tau_posterior_mean_to_truth_ratio",
                    ylabel=r"Posterior mean $\gamma\tau$ / generating $\gamma\tau$",
                    baseline=1, yscale="log", title="Composite parameter ratio (log scale)")
        ax.set_yticks([.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
        ax.minorticks_off()
    else:
        plot_metric(ax, c, "initial_pump_probability_deviation_percentage_points",
                    ylabel="Initial pump probability difference (pp)",
                    baseline=0, title="Posterior mean minus generating probability")

def save(fig: plt.Figure, output_stem: Path) -> None:
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "svg", "png"):
        dest = output_stem.with_suffix("." + suffix)
        if dest.exists():
            raise FileExistsError(f"Refusing to overwrite {dest}")
        fig.savefig(dest, dpi=300, bbox_inches="tight", pad_inches=.13)
    plt.close(fig)
    print(f"RENDERED: {output_stem.name}", flush=True)

def legend(fig: plt.Figure, *, baseline_label: str) -> None:
    handles = [
        Line2D([], [], linestyle="none", marker="o", color=GRAY, markersize=5,
               label="Independent replication (n = 10 per vector)"),
        Line2D([], [], color=BLACK, lw=2.5, label="Mean across replications"),
        Line2D([], [], color=GRAY, lw=1.1, ls=(0, (5, 4)), label=baseline_label),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .018),
               ncol=3, fontsize=8.2, frameon=False,
               handlelength=2.1, columnspacing=1.4)

def combined_2(panels: list[tuple[str, object]], name: str,
               out: Path, *, baseline_label: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.9, 4.85))
    fig.subplots_adjust(left=.07, right=.992, top=.91, bottom=.235,
                        wspace=.30)
    for ax, (letter, fn) in zip(axes, panels):
        fn(ax)
        ax.text(-.12, 1.14, letter, transform=ax.transAxes, fontsize=13,
                ha="left", va="top", fontweight="bold")
    legend(fig, baseline_label=baseline_label)
    save(fig, out / "combined" / name)

FIGURES = ('FigS_ConditionalPrediction_2Panel', 'FigS_PosteriorComposites_2Panel')

def build(source, output):
    pred = checked_read(source / 'diagnostics_conditional_prediction_all_replications.csv', PREDICTION_HASH)
    comp = checked_read(source / 'diagnostics_composite_posterior_all_replications.csv', COMPOSITE_HASH)
    verify_sources(pred, comp)
    p, c = make_derived(pred, comp)
    configure_style()
    combined_2([('A', lambda a: prediction_panel(a,p,'delta')),('B', lambda a: prediction_panel(a,p,'difference'))], FIGURES[0], output, baseline_label='Reference: zero difference')
    combined_2([('A', lambda a: composite_panel(a,c,'product')),('B', lambda a: composite_panel(a,c,'probability'))], FIGURES[1], output, baseline_label='Reference: exact recovery')

