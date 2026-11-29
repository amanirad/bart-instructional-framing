"""Regenerate publication artwork from existing numerical summaries."""
from __future__ import annotations

import hashlib

from pathlib import Path

import numpy as np

import pandas as pd

import matplotlib

import matplotlib.pyplot as plt

from matplotlib.lines import Line2D

from matplotlib.ticker import FuncFormatter

EXPECTED_HASH = 'd9878936f552a08ec30530696ffaabbc9fc314418b8b23c9fde15ff811e9001e'

COUNTS = (10, 15, 20, 30, 40, 60, 100, 150, 200)

VALID = (10, 20, 30, 40)

UNACCEPTABLE = (15, 60, 100, 150, 200)

PARS = ('phi', 'eta', 'gam', 'tau')

LABEL = {'phi':r'$\phi$', 'eta':r'$\eta$', 'gam':r'$\gamma$', 'tau':r'$\tau$'}

COLORS = {'dark':'#1D1D1D', 'grey':'#797979', 'light':'#D7D7D7', 'soft':'#EDEDED'}

def sha256(file):
    digest = hashlib.sha256()
    with Path(file).open('rb') as f:
        for buf in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(buf)
    return digest.hexdigest()

def read_checked(path):
    """Check that v2 adds only the archived N=60 numeric report to v1.

    Correlations for 60 were printed with four decimals in the original
    Aire transcript, and are NOT treated as an independently verified fit.
    """
    actual = sha256(path)
    if actual != EXPECTED_HASH:
        raise ValueError(f"v2 source checksum mismatch: {actual}")
    df = pd.read_csv(path)
    required = {'n_balloons', 'report_exists', 'reported_status',
                'all_diagnostics_pass', 'max_rhat', 'min_ess', 'divergences',
                'treedepth_hits', 'value_provenance', 'likelihood_check_abs_error',
                'posterior_saved_reported', 'diagnostics_csv_saved_reported'}
    required |= {'pearson_r_' + p for p in PARS}
    if set(df.columns) != required or len(df) != 9:
        raise ValueError('Unexpected schema or number of nested-N records')
    if df.n_balloons.duplicated().any() or tuple(sorted(df.n_balloons)) != COUNTS:
        raise ValueError('Nine distinct nested-N counts are required')
    df = df.sort_values('n_balloons').reset_index(drop=True)
    by_n = df.set_index('n_balloons')
    if not by_n.loc[list(VALID), 'all_diagnostics_pass'].all():
        raise ValueError('A previously passing fit has changed status')
    if by_n.loc[list(UNACCEPTABLE), 'all_diagnostics_pass'].any():
        raise ValueError('A nonpassing fit has been promoted to PASS')
    if not set(by_n.loc[[10,20,30,40], 'reported_status']) == {'DIAGNOSTICS_PASS'}:
        raise ValueError('Original passing statuses differ')
    if not set(by_n.loc[[15,100,150,200], 'reported_status']) == {'NEEDS_DIAGNOSTIC_REVIEW'}:
        raise ValueError('Original diagnostic-failure statuses differ')
    if by_n.loc[60, 'reported_status'] != 'REPORT_ABSENT_LOG_ERRORS':
        raise ValueError('Original N=60 report is still missing and must not be imputed')
    if bool(by_n.loc[60, 'report_exists']):
        raise ValueError('Original N=60 recovery report cannot be represented as present')
    all_numbers = ['max_rhat', 'min_ess', 'divergences', 'treedepth_hits'] + ['pearson_r_'+p for p in PARS]
    if df[all_numbers].isna().any().any() or not np.isfinite(df[all_numbers].to_numpy(float)).all():
        raise ValueError('All nine points must have numeric saved diagnostics')
    if ((df[['pearson_r_'+p for p in PARS]] < -1) |
            (df[['pearson_r_'+p for p in PARS]] > 1)).any().any():
        raise ValueError('Recovery Pearson r must be in [-1,1]')
    if (df.min_ess <= 0).any() or (df.max_rhat < 1).any():
        raise ValueError('Inconsistent sampler summaries')
    row60 = by_n.loc[60]
    np.testing.assert_allclose(row60[['pearson_r_'+p for p in PARS]].to_numpy(float),
                               [0.5973, 0.7549, 0.8464, 0.9173], atol=0, rtol=0)
    np.testing.assert_allclose(float(row60.max_rhat), 1.0117425445850132, atol=2e-15)
    np.testing.assert_allclose(float(row60.min_ess), 507.94929541020656, atol=1e-8)
    np.testing.assert_allclose(float(row60.likelihood_check_abs_error),
                               422.0404140988762, atol=1e-10)
    assert row60.value_provenance == 'ARCHIVED_AIRE_TERMINAL_AUDIT_2026-10-21_4DP'
    assert row60.divergences == 0 and row60.treedepth_hits == 0
    np.testing.assert_allclose(by_n.loc[30,['pearson_r_'+p for p in PARS]].to_numpy(float),
                               [0.489218,0.653771,0.821482,0.832012],atol=1e-6,rtol=0)
    np.testing.assert_allclose(by_n.loc[150,['max_rhat','min_ess','treedepth_hits']].to_numpy(float),
                               [1.026532710989816, 256.32531472317044, 13],rtol=1e-5)
    np.testing.assert_allclose(by_n.loc[200,['min_ess','treedepth_hits']].to_numpy(float),
                               [395.121809,22],rtol=1e-6)
    return df

def set_style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
      'axes.labelsize':10.3, 'axes.titlesize':10.5, 'axes.linewidth':1.15,
      'axes.labelweight':'medium','xtick.labelsize':9,'ytick.labelsize':9,
      'xtick.direction':'out', 'ytick.direction':'out', 'xtick.major.width':.9,
      'ytick.major.width':.9,'xtick.major.size':4,'ytick.major.size':4,
      'svg.fonttype':'none','pdf.fonttype':42,'figure.facecolor':'white',
      'savefig.facecolor':'white'})

def style_ax(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_xticks(range(len(COUNTS)), [str(x) for x in COUNTS])
    ax.set_xlim(-.43, len(COUNTS)-.57)
    ax.tick_params(top=False, right=False)
    ax.set_xlabel('Balloons per generating vector')

def label_panel(ax, letter):
    ax.text(.0,1.10,letter,transform=ax.transAxes,fontsize=12.7,
            ha='left',va='top',fontweight='bold',clip_on=False)

def add_points(ax,df,metric,ylabel=None,ylim=None):
    """Use the same filled black circle for every fit, regardless of quality.

    Diagnostic quality is disclosed in the full audit table, not marker shape.
    This is a visual convention, not certification of the data point.
    """
    ordered = df.set_index('n_balloons').loc[list(COUNTS)]
    assert ordered[metric].notna().all(), metric
    ax.scatter(np.arange(len(COUNTS)), ordered[metric].to_numpy(float), s=54,
               facecolors=COLORS['dark'], edgecolors='white', linewidths=.65,
               marker='o', zorder=5)
    style_ax(ax)
    if ylabel: ax.set_ylabel(ylabel)
    if ylim is not None: ax.set_ylim(*ylim)

def panel_recovery(ax,df,par):
    add_points(ax,df,'pearson_r_'+par, 'Pearson correlation (r)',(0,1.02))
    ax.set_title('Recovery: '+LABEL[par],pad=10)

def panel_rhat(ax,df):
    add_points(ax,df,'max_rhat',r'Maximum $\widehat{R}$',(0.997,1.034))
    ax.axhline(1.01,ls='--',color=COLORS['grey'],lw=1.0,zorder=2)
    ax.text(.03, 1.011, 'Threshold: 1.01', fontsize=8.2,color=COLORS['grey'])
    ax.set_title('Between-chain diagnostic',pad=10)

def panel_ess(ax,df):
    add_points(ax,df,'min_ess','Minimum effective sample size',(0,1550))
    ax.axhline(400,ls='--',color=COLORS['grey'],lw=1.0,zorder=2)
    ax.text(.03, 415, 'Threshold: 400', fontsize=8.2,color=COLORS['grey'])
    ax.set_title('Effective sample size',pad=10)

def panel_div(ax,df):
    add_points(ax,df,'divergences','Number of divergences',(-.4,3.7))
    ax.axhline(0,color='#A0A0A0',lw=.8,zorder=1)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_title('Divergent transitions',pad=10)

def panel_tree(ax,df):
    add_points(ax,df,'treedepth_hits','Maximum-treedepth hits',(-.6,26))
    ax.axhline(0,color='#A0A0A0',lw=.8,zorder=1)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_title('Sampling-depth warning',pad=10)

def legend_handles():
    return [Line2D([], [], marker='o', linestyle='none', markersize=6,
                   markeredgecolor='white', markerfacecolor=COLORS['dark'],
                   label='Original nested-series results (see diagnostic audit)')]

def save(fig,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    for fmt in ('pdf','svg','png'):
        dest=path.with_suffix('.'+fmt)
        if dest.exists():raise FileExistsError(dest)
        fig.savefig(dest,dpi=240,bbox_inches='tight',pad_inches=.16)
    plt.close(fig)

def combined(df,out,name,panels):
    fig,axs=plt.subplots(2,2,figsize=(10.3,7.95))
    fig.subplots_adjust(left=.083,right=.985,top=.94,bottom=.105,wspace=.27,hspace=.43)
    for letter,ax,(fun,arg) in zip('ABCD',axs.flat,panels):
        fun(ax,df,arg) if arg is not None else fun(ax,df)
        label_panel(ax,letter)
    save(fig,out/'combined'/name)
    print('GENERATED combined:',name,flush=True)

FIGURES = ('FigS_NestedRecovery_4Panel', 'FigS_NestedMCMC_4Panel')

def build(source, output):
    df = read_checked(source / 'nested_exploratory_diagnostic_audit_v2.csv')
    set_style()
    combined(df, output, FIGURES[0], [(panel_recovery,p) for p in PARS])
    combined(df, output, FIGURES[1], [(panel_rhat,None),(panel_ess,None),(panel_div,None),(panel_tree,None)])

