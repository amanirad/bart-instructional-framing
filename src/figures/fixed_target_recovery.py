"""Rebuild publication figures from archived numerical tables."""
import csv
import hashlib
import math
from pathlib import Path

SOURCE_TABLES = {
    'Table_S1_replicate_metrics.csv': '8caef074d3f03536402742bc22d620deef39961a1f5760a0f673e581554fee50',
    'Table_S2_group_parameter_recovery.csv': '35b65b0d505e6bd08cb1631de999f02cb7df5191c2cf4563ffd877b028d7da84',
    'Table_S3_individual_parameter_recovery.csv': 'bd1c96f7f28e3c5d9d5191669a32ac042b6544b56bfeb3bb9eabadc8c7cf01e2',
    'Table_S4_diagnostic_components.csv': '8b3f467536631018ca149158655a7c02a04048a6ea17f043b5d6876c03e3c9d7',
    'Table_S5_between_replication_descriptives.csv': 'd2b39c9825619ce9309e2d1f28c8b5d0306d7d7d7768ea5e0098e7b9015bc2ee',
    'Table_S6_participant_repeated_path_summary.csv': '96df59ca1dd8f5414688a17eb6a1ed715b3de85fa3c496c0defe531e10893e97',
}

FIGURES = (
    'Figure_S1_replication_correlations',
    'Figure_S2_subject_recovery',
    'Figure_S3_credible_interval_coverage',
    'Figure_S4_hyperparameter_intervals',
)

COLOR = '#23658A'

ACCENT = '#B06B43'

DARK = '#203341'

GUIDE = '#8A969D'

GRID = '#E8EDF0'

INTERVAL = '#72A7C1'

def sha256(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()

def read_csv(p):
    with Path(p).open('r', encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames, ('Missing CSV header', p)
        return list(reader)

def numerical(rows, field):
    import numpy as np
    a = np.asarray([float(r[field]) for r in rows], dtype=np.float64)
    assert a.size and np.isfinite(a).all(), ('Bad numeric field', field)
    return a

def corr_and_bias(x, y):
    """Correspondence of 60 paired subjects, not held-out predictive R²."""
    import numpy as np
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    assert x.shape == y.shape == (60,)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert np.std(x) > 0 and np.std(y) > 0
    r = float(np.corrcoef(x, y)[0, 1])
    delta = y - x
    return {'n_subjects': 60, 'pearson_r': r, 'pearson_r_squared': r*r,
            'bias_estimated_minus_true': float(np.mean(delta)),
            'mae': float(np.mean(np.abs(delta))),
            'rmse': float(np.sqrt(np.mean(delta**2)))}

def sorted_parameter(rows, parameter, expected):
    vals = [r for r in rows if r['parameter'] == parameter]
    assert len(vals) == expected
    if expected == 60:
        keys = [int(r['subjID']) for r in vals]
        assert sorted(keys) == list(range(1,61)), 'Synthetic subject IDs not 1..60'
        return sorted(vals, key=lambda r: int(r['subjID']))
    keys = [int(r['replicate']) for r in vals]
    assert sorted(keys) == list(range(1,11)), 'Replicates not 1..10'
    return sorted(vals, key=lambda r: int(r['replicate']))

def validate_tables(d):
    """Independently recompute summary statistics from all 1,200 saved rows."""
    import numpy as np
    m = d['Table_S1_replicate_metrics.csv']
    h = d['Table_S2_group_parameter_recovery.csv']
    i = d['Table_S3_individual_parameter_recovery.csv']
    diag = d['Table_S4_diagnostic_components.csv']
    stats = d['Table_S5_between_replication_descriptives.csv']
    s = d['Table_S6_participant_repeated_path_summary.csv']
    assert tuple(len(d[n]) for n in SOURCE_TABLES) == (10,40,1200,60,12,120), 'Source row counts differ'
    assert sorted(int(r['replicate']) for r in m) == list(range(1,11))
    assert all(int(r['n_frozen_subjects']) == 60 and int(r['balloons_per_subject']) == 30 for r in m)
    assert all(int(r['divergences_fit_report']) == 0 and int(r['treedepth_hits_fit_report']) == 0 for r in m)
    assert all(r['independent_population_samples'] == 'False' for r in stats)
    assert len({(int(r['replicate']),r['parameter']) for r in h}) == 40
    assert len({(int(r['replicate']),r['parameter'],int(r['subjID'])) for r in i}) == 1200
    assert len({(int(r['subjID']),r['parameter']) for r in s}) == 120
    assert len({(int(r['replicate']),r['parameter_family']) for r in diag}) == 60
    out = []
    for p in ('omega0','tau'):
        persons = sorted_parameter(s,p,60)
        for subj in range(1,61):
            entries = [r for r in i if r['parameter']==p and int(r['subjID'])==subj]
            assert len(entries)==10 and sorted(int(r['replicate']) for r in entries)==list(range(1,11))
            truth = numerical(entries,'true')
            assert np.allclose(truth,truth[0],atol=1e-13,rtol=0)
            avg = numerical(entries,'posterior_mean')
            row = persons[subj-1]
            assert math.isclose(float(row['true']),float(truth[0]),abs_tol=1e-11)
            assert math.isclose(float(row['mean_of_10_posterior_means']),float(avg.mean()),abs_tol=1e-10)
            assert math.isclose(float(row['sd_between_10_posterior_means']),float(avg.std(ddof=1)),abs_tol=1e-10)
            assert math.isclose(float(row['mean_bias_over_10']),float(np.mean(avg-truth)),abs_tol=1e-10)
            assert int(row['coverage_count_of_10']) == sum(int(z['true_in_95ci']) for z in entries)
        x=numerical(persons,'true')
        y=numerical(persons,'mean_of_10_posterior_means')
        metric=corr_and_bias(x,y)
        metric['parameter']=p
        metric['plotted_statistic']='mean of ten posterior means per frozen subject'
        metric['error_bar']='plus/minus one sample SD across ten trajectory-specific posterior means'
        out.append(metric)
        for j,rep in enumerate(m):
            ri=[r for r in i if int(r['replicate']) == int(rep['replicate']) and r['parameter']==p]
            ri=sorted(ri,key=lambda r:int(r['subjID']))
            original=corr_and_bias(numerical(ri,'true'),numerical(ri,'posterior_mean'))
            assert math.isclose(original['pearson_r'],float(rep[p+'_pearson_r']),abs_tol=1e-9)
            assert math.isclose(original['bias_estimated_minus_true'],float(rep[p+'_mean_bias']),abs_tol=1e-9)
            assert math.isclose(original['rmse'],float(rep[p+'_rmse']),abs_tol=1e-9)
            assert int(sum(int(row['true_in_95ci']) for row in ri)) == int(rep[p+'_coverage_count'])
        vals=np.asarray([float(r[p+'_pearson_r']) for r in m])
        recorded=[z for z in stats if z['parameter']==p and z['metric']=='pearson_r']
        assert len(recorded)==1 and math.isclose(float(recorded[0]['mean']),float(vals.mean()),abs_tol=1e-11)
    for p in ('mu_log_omega','sigma_log_omega','mu_log_tau','sigma_log_tau'):
        hr=sorted_parameter(h,p,10)
        truth=numerical(hr,'true')
        assert np.allclose(truth,truth[0],atol=1e-12,rtol=0),('Truth changed between fits',p)
        for z in hr:
            lo, mid, hi = (float(z[k]) for k in ('ci025','posterior_mean','ci975'))
            assert lo <= mid <= hi
            assert int(z['true_in_95ci']) == int(lo <= float(z['true']) <= hi)
    return out

def theme():
    import matplotlib as mpl
    mpl.use('Agg',force=True)
    from matplotlib import pyplot as plt
    plt.rcParams.update({
        'font.family':'DejaVu Sans','font.size':7.5,
        'axes.labelsize':8.0,'axes.titlesize':8.8,
        'xtick.labelsize':7.1,'ytick.labelsize':7.1,
        'legend.fontsize':7.1,'axes.linewidth':0.72,
        'lines.linewidth':0.85,
        'xtick.major.width':0.65,'ytick.major.width':0.65,
        'xtick.minor.width':0.45,'ytick.minor.width':0.45,
        'xtick.major.size':3.0,'ytick.major.size':3.0,
        'axes.edgecolor':DARK,'text.color':DARK,
        'axes.labelcolor':DARK,'xtick.color':DARK,'ytick.color':DARK,
        'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white',
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
        'mathtext.fontset':'dejavusans','axes.unicode_minus':True,
    })

def clean_axes(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(True,axis='y',which='major',color=GRID,lw=.52,zorder=-10)
    ax.tick_params(which='both',direction='out',pad=2)

def panel_header(ax,letter,title,stats=None):
    ax.text(0,1.19,letter+'   '+title,transform=ax.transAxes,
            fontsize=9.1,fontweight='bold',va='bottom',ha='left',clip_on=False)
    if stats is not None:
        ax.text(0,1.045,r'$r={:.3f}$   $r^2={:.3f}$   bias $={:+.3f}$'.format(
            stats['pearson_r'],stats['pearson_r_squared'],stats['bias_estimated_minus_true']),
            transform=ax.transAxes,fontsize=7.0,va='bottom',ha='left',clip_on=False)

def save_fig(fig,path):
    from matplotlib import pyplot as plt
    for ext in ('pdf','svg','png'):
        kw={'facecolor':'white','edgecolor':'none'}
        if ext=='png': kw['dpi']=450
        fig.savefig(str(path)+'.'+ext,**kw)
    plt.close(fig)

def plot_all(ev, pub):
    import numpy as np
    theme()
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    figdir=pub/'figures'
    figdir.mkdir(parents=True,exist_ok=False)
    inp=ev['archive']
    m=sorted(inp['Table_S1_replicate_metrics.csv'],key=lambda z:int(z['replicate']))
    subj=inp['Table_S6_participant_repeated_path_summary.csv']
    group=inp['Table_S2_group_parameter_recovery.csv']
    x=np.arange(1,11)
    # S1: two separate panels; no line for a constant mean that might look inferential.
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.30))
    fig.subplots_adjust(left=.09,right=.985,bottom=.18,top=.79,wspace=.27)
    for ax,p,letter,label,c in zip(axes,('omega0','tau'),('A','B'),
                                  (r'Target $\omega_0$',r'Choice slope $\tau$'),(COLOR,ACCENT)):
        vals=numerical(m,p+'_pearson_r')
        clean_axes(ax)
        ax.plot(x,vals,color=c,lw=.95,alpha=.85,zorder=2)
        ax.scatter(x,vals,s=22,facecolor=c,edgecolor='white',linewidth=.5,zorder=3)
        ax.set(xlim=(.75,10.25),ylim=(0,1.0),xticks=x,xlabel='Synthetic trajectory replicate',
               ylabel='Person-level Pearson r')
        panel_header(ax,letter,label)
    save_fig(fig,figdir/FIGURES[0])
    # S2: 60 frozen people; mean posterior point estimates across ten paths.
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.75))
    fig.subplots_adjust(left=.095,right=.985,bottom=.155,top=.755,wspace=.31)
    legend=Line2D([0],[0],marker='|',linestyle='None',color=INTERVAL,
                  markersize=9,markeredgewidth=.95)
    fig.legend([legend],[r'$\pm$1 between-path SD'],ncol=1,frameon=False,
               loc='upper right',bbox_to_anchor=(.985,.995),handlelength=.7)
    for ax,p,letter,label,c in zip(axes,('omega0','tau'),('A','B'),
                                  (r'Target $\omega_0$',r'Choice slope $\tau$'),(COLOR,ACCENT)):
        r=sorted_parameter(subj,p,60)
        xx=numerical(r,'true')
        yy=numerical(r,'mean_of_10_posterior_means')
        sd=numerical(r,'sd_between_10_posterior_means')
        st=next(t for t in ev['metrics'] if t['parameter']==p)
        clean_axes(ax)
        xy=np.concatenate([xx,yy-sd,yy+sd])
        pad=.07*float(np.ptp(xy))
        limits=(float(np.min(xy)-pad),float(np.max(xy)+pad))
        ax.plot(limits,limits,color=GUIDE,ls=(0,(3.4,3.2)),lw=.82,zorder=1)
        ax.vlines(xx,yy-sd,yy+sd,lw=.72,color=INTERVAL,alpha=.57,zorder=2)
        ax.scatter(xx,yy,s=12.4,facecolor=c,edgecolor='#194762' if p=='omega0' else '#794529',
                   linewidth=.35,alpha=.85,zorder=3)
        ax.set(xlim=limits,ylim=limits,xlabel='Generating parameter value',
               ylabel='Mean fitted posterior mean')
        panel_header(ax,letter,label,st)
    save_fig(fig,figdir/FIGURES[1])
    # S3: empirical coverage in each synthetic path, NOT independent calibration proof.
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.30))
    fig.subplots_adjust(left=.10,right=.985,bottom=.18,top=.79,wspace=.28)
    for ax,p,letter,label,c in zip(axes,('omega0','tau'),('A','B'),
                                  (r'Target $\omega_0$',r'Choice slope $\tau$'),(COLOR,ACCENT)):
        y=numerical(m,p+'_coverage_count')/60.0*100.0
        clean_axes(ax)
        ax.axhline(95,color=GUIDE,ls=(0,(3.4,3.2)),lw=.8,zorder=1)
        ax.plot(x,y,lw=.95,color=c,zorder=2)
        ax.scatter(x,y,s=22,facecolor=c,edgecolor='white',linewidth=.5,zorder=3)
        ax.set(xlim=(.75,10.25),ylim=(85,101.3),xticks=x,
               xlabel='Synthetic trajectory replicate',ylabel='True values within 95% CrI (%)')
        from matplotlib.ticker import PercentFormatter
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
        panel_header(ax,letter,label)
    save_fig(fig,figdir/FIGURES[2])
    # S4: four hyperparameter panels with credible intervals and true values.
    hyper=[('mu_log_omega',r'$\mu_{\log \omega}$'),
           ('sigma_log_omega',r'$\sigma_{\log \omega}$'),
           ('mu_log_tau',r'$\mu_{\log \tau}$'),
           ('sigma_log_tau',r'$\sigma_{\log \tau}$')]
    fig,axes=plt.subplots(2,2,figsize=(7.2,5.65))
    fig.subplots_adjust(left=.085,right=.985,bottom=.115,top=.84,
                        wspace=.30,hspace=.70)
    from matplotlib.lines import Line2D
    legend1=Line2D([0],[0],marker='|',ls='None',color=INTERVAL,markersize=9,
                   markeredgewidth=.95)
    legend2=Line2D([0],[0],ls=(0,(3.4,3.2)),color=GUIDE,lw=.8)
    fig.legend([legend1,legend2],['95% CrI','Generator value'],ncol=2,
               frameon=False,loc='upper right',bbox_to_anchor=(.986,.997))
    for ax,(p,label),letter in zip(axes.flat,hyper,'ABCD'):
        rows=sorted_parameter(group,p,10)
        y=numerical(rows,'posterior_mean')
        lo=numerical(rows,'ci025')
        hi=numerical(rows,'ci975')
        truth=numerical(rows,'true')
        assert np.all(lo<=y) and np.all(y<=hi)
        clean_axes(ax)
        ax.axhline(truth[0],color=GUIDE,lw=.8,ls=(0,(3.4,3.2)),zorder=1)
        ax.vlines(x,lo,hi,color=INTERVAL,lw=.75,alpha=.65,zorder=2)
        ax.scatter(x,y,s=16,facecolor=COLOR,edgecolor='#194762',linewidth=.3,zorder=3)
        spread=max(float(np.ptp(np.concatenate((lo,hi,truth)))),1e-6)
        ax.set(xlim=(.65,10.35),ylim=(float(min(lo.min(),truth[0])-spread*.07),
                                     float(max(hi.max(),truth[0])+spread*.07)),
               xticks=x,xlabel='Synthetic trajectory replicate',
               ylabel='Hierarchical parameter estimate')
        panel_header(ax,letter,label)
    save_fig(fig,figdir/FIGURES[3])

def build(source, output):
    archive = {}
    for name, expected in SOURCE_TABLES.items():
        path = source / name
        assert sha256(path) == expected, name
        archive[name] = read_csv(path)
    plot_all({'archive': archive, 'metrics': validate_tables(archive)}, output)

