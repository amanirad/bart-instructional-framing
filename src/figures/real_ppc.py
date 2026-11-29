"""Regenerate publication artwork from existing numerical summaries."""
from __future__ import annotations

from pathlib import Path

import matplotlib

import matplotlib.pyplot as plt

import numpy as np

import pandas as pd

def make_figure(df: pd.DataFrame, metric: str, ylabel: str, name: str, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.1, 4.8))
    for condition, label in (("A", "Reward maximization"), ("B", "Loss minimization")):
        subset = df.loc[(df["condition"] == condition) & (df["metric"] == metric)].sort_values("balloon")
        if len(subset) != 30 or list(subset["balloon"]) != list(range(1, 31)):
            raise ValueError(f"Expected 30 ordered balloons in {condition}/{metric}")
        x = subset["balloon"].to_numpy(dtype=float)
        sim = subset["replication_mean"].to_numpy(dtype=float)
        observed = subset["observed"].to_numpy(dtype=float)
        lower = subset["replication_q025"].to_numpy(dtype=float)
        upper = subset["replication_q975"].to_numpy(dtype=float)
        line = ax.plot(x, sim, linewidth=2.0, label=f"{label}: replicated mean")[0]
        ax.fill_between(x, lower, upper, alpha=0.15, color=line.get_color())
        ax.plot(x, observed, linestyle="--", linewidth=1.4, marker="o", markersize=2.6,
                color=line.get_color(), label=f"{label}: observed")
    ax.set_xlim(1, 30)
    if metric == "burst_fraction":
        ax.set_ylim(0, 1)
    ax.set_xlabel("Balloon index")
    ax.set_ylabel(ylabel)
    ax.set_title("Par4 full-30 posterior predictive check (500 replications)")
    ax.grid(alpha=.18)
    ax.legend(loc="best", ncol=2, fontsize=8.0, frameon=False)
    fig.text(.5, .01,
             "Pointwise 95% simulated intervals; Uniform(1–128) thresholds are an unverified task-rule assumption.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .055, 1, 1))
    fig.savefig(output / f"{name}.png", dpi=300)
    fig.savefig(output / f"{name}.svg")
    fig.savefig(output / f"{name}.pdf")
    plt.close(fig)

import hashlib
FIGURES = ('Fig_R1_PPC_Pumps_v22','Fig_R1_PPC_Bursts_v22')
SOURCE_SHA256 = 'b0e6bfec78098e3d984d72713b170dce6c3d297d33c6f4c45d2d31801f614426'

def build(source, output):
    path = source / 'ppc_balloon_trajectories.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SOURCE_SHA256, path
    df = pd.read_csv(path)
    must = {'condition','metric','balloon','observed','replication_mean','replication_q025','replication_q975','replicates'}
    if not must.issubset(df.columns) or len(df) != 120 or not df.replicates.eq(500).all():
        raise ValueError('PPC table schema or replication count mismatch')
    make_figure(df, 'mean_pumps', 'Mean pumps per balloon', FIGURES[0], output)
    make_figure(df, 'burst_fraction', 'Fraction of balloons bursting', FIGURES[1], output)

