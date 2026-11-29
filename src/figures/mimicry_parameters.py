"""Rebuild publication figures from archived numerical tables."""
import csv
import hashlib
import math
from pathlib import Path

SOURCE_SHA = {
    'Table_G3_3_M4gen_M3fit_Individual_Parameter_Correspondence.csv':
        '8b2971f397bb82dd334d9355c3e5fc324e3eafa111cae53fcd9655c20f4cfa8b',
    'Table_G3_4_M3gen_M4fit_Individual_Parameter_Correspondence.csv':
        '827a3a8b45aa24d8e2d0ddcd8d14280f21e7adfbf4649a76220cd2dde2cac1ef',
    'Table_G3_5_Cross_Model_Parameter_Correspondence_Summary.csv':
        '1acaa010b8b52e99f19909114434d828b90331ac534658b345e2b414669890cd',
    'Table_G3_6_Individual_Behavioural_CrossPPC.csv':
        '7a2c8a5e430775d54fc70c00037b5b176e7bf51f4a109621da9578e9ecabc04b',
}

FIGURES = (
    'Figure_G3_4_M4Generated_M3Fitted_Parameter_Correspondence',
    'Figure_G3_5_M3Generated_M4Fitted_Parameter_Correspondence',
    'Figure_G3_6_Individual_Behavioural_Cross_Model_PPC',
)

COLOR = '#23658A'

DARK = '#203341'

GUIDE = '#8A969D'

GRID = '#E8EDF0'

INTERVAL = '#72A7C1'

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1048576), b''):
            h.update(part)
    return h.hexdigest()

def read_rows(path):
    with Path(path).open('r', encoding='utf-8', newline='') as stream:
        rdr = csv.DictReader(stream)
        assert rdr.fieldnames, 'Missing table header: {}'.format(path)
        rows = list(rdr)
    return rows

def numerical(rows, key):
    import numpy as np
    values = np.asarray([float(r[key]) for r in rows], dtype=np.float64)
    assert len(values) and np.isfinite(values).all(), ('Invalid numeric field',key)
    return values

def paired_stats(x, y):
    """Raw-scale Pearson r, its square, and signed mean(y−x), not predictive R²."""
    import numpy as np
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    assert x.shape == y.shape == (60,) and np.isfinite(x).all() and np.isfinite(y).all()
    assert float(np.std(x)) > 0 and float(np.std(y)) > 0
    r = float(np.corrcoef(x, y)[0, 1])
    d = y-x
    return {'n': 60, 'pearson_r': r, 'pearson_r_squared': r*r,
            'bias': float(np.mean(d)), 'mae': float(np.mean(np.abs(d))),
            'rmse': float(np.sqrt(np.mean(d*d)))}

def one_per_subject(rows, id_col='subjID'):
    ids = [int(r[id_col]) for r in rows]
    assert len(rows) == 60 and sorted(ids) == list(range(1,61)), (
        'Expected each synthetic subject once', id_col)
    return sorted(rows, key=lambda r:int(r[id_col]))

def figure_theme():
    """Journal-oriented, vector-safe typography and controlled visual hierarchy."""
    import matplotlib as mpl
    mpl.use('Agg',force=True)
    from matplotlib import pyplot as plt
    plt.rcParams.update({
        'font.family':'DejaVu Sans', 'font.size':7.5,
        'axes.labelsize':8.0,'axes.titlesize':8.8,
        'xtick.labelsize':7.1,'ytick.labelsize':7.1,
        'legend.fontsize':7.1,
        'axes.linewidth':0.72,
        'lines.linewidth':0.85,
        'xtick.major.width':0.65,'ytick.major.width':0.65,
        'xtick.minor.width':0.45,'ytick.minor.width':0.45,
        'xtick.major.size':3.0,'ytick.major.size':3.0,
        'axes.edgecolor':DARK,
        'text.color':DARK,'axes.labelcolor':DARK,
        'xtick.color':DARK,'ytick.color':DARK,
        'figure.facecolor':'white','axes.facecolor':'white',
        'savefig.facecolor':'white',
        'pdf.fonttype':42, 'ps.fonttype':42, 'svg.fonttype':'none',
        'mathtext.fontset':'dejavusans',
        'axes.unicode_minus':True,
    })

def set_axes(ax, log=False):
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(True,axis='y',which='major',color=GRID,lw=0.52,zorder=-10)
    ax.tick_params(which='both',direction='out',pad=2)
    if log:
        ax.set_xscale('log')
        ax.set_yscale('log')
        from matplotlib.ticker import LogLocator, NullFormatter
        for axis in (ax.xaxis,ax.yaxis):
            axis.set_major_locator(LogLocator(base=10,numticks=4))
            axis.set_minor_formatter(NullFormatter())
    ax.set_box_aspect(1.0)

def same_limits(x, lower, upper, log=False):
    import numpy as np
    all_vals=np.concatenate((x,lower,upper))
    assert np.isfinite(all_vals).all()
    if log:
        assert np.all(all_vals>0)
        vmin=float(np.min(all_vals))
        vmax=float(np.max(all_vals))
        ratio=(vmax/vmin)**.055
        return vmin/ratio, vmax*ratio
    spread=float(np.ptp(all_vals))
    assert spread>0
    pad=0.065*spread
    return float(np.min(all_vals))-pad,float(np.max(all_vals))+pad

def statistic_strip(ax,stat,compact=False):
    """Place only essential statistics above the data field on the raw scale."""
    if compact:
        lines=[(1.095, r'$r = {:.3f}$    $r^2 = {:.3f}$'.format(
                    stat['pearson_r'],stat['pearson_r_squared'])),
               (1.015, r'bias $= {:+.3f}$'.format(stat['bias']))]
    else:
        lines=[(1.065, r'$r = {:.3f}$    $r^2 = {:.3f}$    bias $= {:+.3f}$'.format(
                    stat['pearson_r'],stat['pearson_r_squared'],stat['bias']))]
    for height,text in lines:
        ax.text(0,height,text,transform=ax.transAxes,
                va='bottom',ha='left',fontsize=6.65 if compact else 7.1,
                color=DARK,clip_on=False)

def panel_header(ax,panel,title,stat=None,compact=False):
    ax.text(0,1.235,panel+'   '+title,transform=ax.transAxes,
            va='bottom',ha='left',fontsize=9.1,fontweight='bold',color=DARK,clip_on=False)
    if stat is not None:
        statistic_strip(ax,stat,compact=compact)

def scatter_with_interval(ax,x,y,lo,hi,log=False):
    import numpy as np
    assert x.shape==y.shape==lo.shape==hi.shape==(60,)
    assert np.all(lo<=y) and np.all(y<=hi)
    set_axes(ax,log=log)
    border=same_limits(x,lo,hi,log=log)
    ax.plot(border,border,ls=(0,(3.4,3.2)),lw=0.8,color=GUIDE,zorder=1)
    ax.vlines(x,lo,hi,colors=INTERVAL,lw=.68,alpha=.51,zorder=2)
    ax.scatter(x,y,s=11.2,facecolor=COLOR,edgecolor='#194762',
               linewidth=.32,alpha=.84,zorder=3)
    ax.set_xlim(*border)
    ax.set_ylim(*border)

def legend_for_points(fig,predictive=False):
    """Two accurate glyph keys (point and vertical whisker); no identity legend."""
    from matplotlib.lines import Line2D
    point=Line2D([0],[0],marker='o',linestyle='None',markersize=4.1,
                 markerfacecolor=COLOR,markeredgecolor='#194762',
                 markeredgewidth=.35,color=COLOR)
    interval=Line2D([0],[0],marker='|',linestyle='None',markersize=11,
                    markeredgewidth=.9,color=INTERVAL)
    names=['PPC mean','95% PI'] if predictive else ['Posterior median','95% CrI']
    fig.legend([point,interval],names,ncol=2,loc='upper right',
               bbox_to_anchor=(.992,.995),frameon=False,
               columnspacing=.8,labelspacing=0.1,
               handlelength=.8,handletextpad=.45,borderaxespad=0.)

def save_figure(fig,stem):
    """Produce vector figures and high-resolution bitmap on Aire only."""
    from matplotlib import pyplot as plt
    for ext in ('pdf','svg','png'):
        options={'facecolor':'white','edgecolor':'none'}
        if ext=='png': options['dpi']=450
        fig.savefig(str(stem)+'.'+ext,**options)
    plt.close(fig)

def metrics_by_label(metrics,label):
    matches=[row for row in metrics if row['label']==label]
    assert len(matches)==1,label
    return matches[0]

def make_figures(ev,publication):
    """Draw exactly G3.4–G3.6 from previously verified subject-level CSVs."""
    import numpy as np
    from matplotlib import pyplot as plt
    a=one_per_subject(ev['archive']['Table_G3_3_M4gen_M3fit_Individual_Parameter_Correspondence.csv'])
    b=one_per_subject(ev['archive']['Table_G3_4_M3gen_M4fit_Individual_Parameter_Correspondence.csv'])
    ppc=ev['archive']['Table_G3_6_Individual_Behavioural_CrossPPC.csv']
    metrics=ev['metrics']
    figdir=publication/'figures'
    figdir.mkdir(parents=True,exist_ok=False)
    figure_theme()

    # Figure G3.4: M4 generator to official M3 cross-fit, three panels.
    fig,axes=plt.subplots(1,3,figsize=(7.6,3.05))
    fig.subplots_adjust(left=.075,right=.987,bottom=.17,top=.73,wspace=.48)
    legend_for_points(fig)
    for ax,truth,base,panel,title,xlabel,ylabel,label in (
        (axes[0],'true_omega0','omega0_initial_policy_proxy','A','Initial target',
         r'M4-generated $\omega_0$',r'M3-fitted $-\gamma/\log(\phi)$',
         'M4 generated: omega0 vs M3 initial-policy proxy'),
        (axes[1],'true_tau','tau','B','Choice slope',
         r'M4-generated $\tau$',r'M3-fitted $\tau$',
         'M4 generated: tau vs M3 fitted tau'),
    ):
        x=numerical(a,truth)
        y=numerical(a,base+'_posterior_median')
        lo=numerical(a,base+'_posterior_q025')
        hi=numerical(a,base+'_posterior_q975')
        scatter_with_interval(ax,x,y,lo,hi)
        panel_header(ax,panel,title,metrics_by_label(metrics,label),compact=(len(axes)==3))
        ax.set(xlabel=xlabel,ylabel=ylabel)
    ax=axes[2]
    eta=sorted(a,key=lambda r:float(r['eta_posterior_median']))
    x=np.arange(1,61)
    y=numerical(eta,'eta_posterior_median')*1000
    lo=numerical(eta,'eta_posterior_q025')*1000
    hi=numerical(eta,'eta_posterior_q975')*1000
    assert np.all(lo>=0) and np.all(lo<=y) and np.all(y<=hi)
    set_axes(ax)
    ax.vlines(x,lo,hi,colors=INTERVAL,lw=.62,alpha=.54,zorder=2)
    ax.scatter(x,y,s=9.0,facecolor=COLOR,edgecolor='#194762',
               linewidth=.27,alpha=.80,zorder=3)
    ax.axhline(0,ls=(0,(3.4,3.2)),lw=.8,color=GUIDE,zorder=1)
    ax.set_xlim(0,61)
    ax.set_ylim(-.12,float(np.max(hi))*1.045)
    panel_header(ax,'C',r'Fitted learning $\eta$')
    ax.set(xlabel='Synthetic subject rank', ylabel=r'Fitted $\eta$ ($\times10^{-3}$)')
    save_figure(fig,figdir/FIGURES[0])

    # Figure G3.5: M3 generator to no-learning M4 cross-fit, two log panels.
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.65))
    fig.subplots_adjust(left=.1,right=.98,bottom=.14,top=.755,wspace=.34)
    legend_for_points(fig)
    for ax,truth,base,panel,title,xlabel,ylabel,label in (
        (axes[0],'true_omega0_initial_policy_proxy','omega0','A','Initial target',
         r'M3 initial $-\gamma/\log(\phi)$',r'M4-fitted $\omega_0$',
         'M3 generated: initial-policy proxy vs M4 omega0'),
        (axes[1],'true_tau','tau','B','Choice slope',
         r'M3-generated $\tau$',r'M4-fitted $\tau$',
         'M3 generated: tau vs M4 fitted tau'),
    ):
        x=numerical(b,truth)
        y=numerical(b,base+'_posterior_median')
        lo=numerical(b,base+'_posterior_q025')
        hi=numerical(b,base+'_posterior_q975')
        scatter_with_interval(ax,x,y,lo,hi,log=True)
        panel_header(ax,panel,title,metrics_by_label(metrics,label),compact=(len(axes)==3))
        ax.set(xlabel=xlabel,ylabel=ylabel)
    save_figure(fig,figdir/FIGURES[1])

    # Figure G3.6: compare each cohort to its own cross-fit PPC mean, not heldout.
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.62))
    fig.subplots_adjust(left=.1,right=.98,bottom=.14,top=.755,wspace=.34)
    legend_for_points(fig,predictive=True)
    for ax,direction,panel,title in (
        (axes[0],'M3-generated/M4-fitted','A','M3 generated · M4 fitted'),
        (axes[1],'M4-generated/M3-fitted','B','M4 generated · M3 fitted'),
    ):
        rows=one_per_subject([r for r in ppc
                              if r['direction']==direction and r['metric']=='mean_pumps'])
        x=numerical(rows,'observed')
        y=numerical(rows,'cross_ppc_mean')
        lo=numerical(rows,'cross_ppc_q025')
        hi=numerical(rows,'cross_ppc_q975')
        scatter_with_interval(ax,x,y,lo,hi)
        panel_header(ax,panel,title,
                     metrics_by_label(metrics,direction+': mean_pumps'))
        ax.set(xlabel='Generated mean pumps / balloon',
               ylabel='Cross-fit PPC mean pumps / balloon')
    save_figure(fig,figdir/FIGURES[2])

def prepare_data(source):
    import numpy as np
    archive = {}
    for name, expected in SOURCE_SHA.items():
        path = source / name
        assert sha256(path) == expected, name
        archive[name] = read_rows(path)
    a = one_per_subject(archive['Table_G3_3_M4gen_M3fit_Individual_Parameter_Correspondence.csv'])
    b = one_per_subject(archive['Table_G3_4_M3gen_M4fit_Individual_Parameter_Correspondence.csv'])
    summary=archive['Table_G3_5_Cross_Model_Parameter_Correspondence_Summary.csv']
    ppc=archive['Table_G3_6_Individual_Behavioural_CrossPPC.csv']
    assert len(summary)==4 and len(ppc)==240
    assert all(r['generator']=='M4' and r['fitted_model']=='M3' and r['eta_true']=='NOT_DEFINED_IN_M4' for r in a)
    assert all(r['generator']=='M3' and r['fitted_model']=='M4' for r in b)
    parameter_specs=(
        ('M4 generated: omega0 vs M3 initial-policy proxy',a,'true_omega0','omega0_initial_policy_proxy'),
        ('M4 generated: tau vs M3 fitted tau',a,'true_tau','tau'),
        ('M3 generated: initial-policy proxy vs M4 omega0',b,'true_omega0_initial_policy_proxy','omega0'),
        ('M3 generated: tau vs M4 fitted tau',b,'true_tau','tau'),
    )
    metrics=[]
    for label,rows,truth,base in parameter_specs:
        x=numerical(rows,truth)
        y=numerical(rows,base+'_posterior_median')
        lo=numerical(rows,base+'_posterior_q025')
        hi=numerical(rows,base+'_posterior_q975')
        assert np.all(x>0) and np.all(lo>0) and np.all(lo<=y) and np.all(y<=hi)
        st=paired_stats(x,y)
        coverage=int(np.count_nonzero((x>=lo)&(x<=hi)))
        previous=[item for item in summary if item['comparison']==label]
        assert len(previous)==1, ('Summary label mismatch',label)
        old=previous[0]
        for old_key,actual in (
            ('pearson_r_descriptive',st['pearson_r']),
            ('mean_signed_difference_fitted_minus_generator',st['bias']),
            ('mean_absolute_difference',st['mae']),
            ('root_mean_square_difference',st['rmse'])
        ):
            assert math.isclose(float(old[old_key]), actual, rel_tol=1e-11, abs_tol=1e-11), (
                'Archived metric mismatch',label,old_key)
        assert int(old['true_in_cross_model_marginal_95_interval_count'])==coverage
        metrics.append({'label':label,'type':'parameter correspondence','units':'raw parameter units',
                        'interval':'95% posterior CrI','within_interval':coverage,**st})
    directions=('M3-generated/M4-fitted','M4-generated/M3-fitted')
    observed_rows=set()
    for direction in directions:
        for metric in ('mean_pumps','total_bursts'):
            subset=[r for r in ppc if r['direction']==direction and r['metric']==metric]
            subset=one_per_subject(subset)
            assert all(int(r['ppc_paths'])==256 for r in subset)
            x=numerical(subset,'observed')
            y=numerical(subset,'cross_ppc_mean')
            lo=numerical(subset,'cross_ppc_q025')
            hi=numerical(subset,'cross_ppc_q975')
            assert np.all(x>=0) and np.all(lo>=0) and np.all(lo<=y) and np.all(y<=hi)
            assert all((direction,int(r['subjID']),metric) not in observed_rows for r in subset)
            observed_rows.update((direction,int(r['subjID']),metric) for r in subset)
            st=paired_stats(x,y)
            metrics.append({'label':direction+': '+metric,'type':'behavioural in-sample PPC',
                            'units':'pumps per balloon' if metric=='mean_pumps' else 'burst balloons per 30',
                            'interval':'95% posterior predictive interval',
                            'within_interval':int(np.count_nonzero((x>=lo)&(x<=hi))),**st})
    assert len(observed_rows)==240 and len(metrics)==8
    return {'archive': archive, 'metrics': metrics}


def build(source, output):
    make_figures(prepare_data(source), output)

