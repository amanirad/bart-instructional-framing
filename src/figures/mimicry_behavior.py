"""Rebuild publication figures from archived numerical tables."""
import csv
import hashlib
import math
from pathlib import Path

FIGURES = (
    'Figure_G3_1_TwoWay_Group_PPC',
    'Figure_G3_2_Balloon_Position_CrossPPC',
    'Figure_G3_3_Observed_Exposure_Continuation',
)

TABLE_GROUP = 'Table_G3_1_TwoWay_Group_Comparison.csv'

TABLE_COVERAGE = 'Table_G3_2_Pointwise_Coverage_Summary.csv'

INPUTS = {
    'M3': {'fitted': 'M4',
        'balloon': 'Table_G3_M3gen_M4fit_Rep01_Balloon_PPC.csv',
        'level': 'Table_G3_M3gen_M4fit_Rep01_Level_PPC.csv'},
    'M4': {'fitted': 'M3',
        'balloon': 'Table_G3_M4gen_M3fit_Rep01_Balloon_PPC.csv',
        'level': 'Table_G3_M4gen_M3fit_Rep01_Level_PPC.csv'},
}

METRICS = ('mean_pumps', 'total_pumps', 'total_bursts',
           'burst_rate', 'total_cashouts', 'mean_cashout_pumps')

EXPECTED_TRENDS = {
    ('M3','mean_pumps'): (30, 0.2425697143771399, -1.5439952256944445),
    ('M3','burst_rate'): (30, -0.020858372291998113, 0.016801215277777812),
    ('M3','conditional_continuation'): (11, 0.8727906137126427, -0.001199360114473797),
    ('M4','mean_pumps'): (30, 0.12463365865693748, -0.007280815972222217),
    ('M4','burst_rate'): (30, 0.22552036043017012, -0.0020638020833333337),
    ('M4','conditional_continuation'): (5, 0.9998092328930085, 0.007370965010312108),
}

COLOR = '#23658A'

DARK = '#203341'

GUIDE = '#8A969D'

GRID = '#E8EDF0'

INTERVAL = '#72A7C1'

GENERATED = '#303D45'

SELF = '#6494B0'

CROSS = '#23658A'

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

def read_rows(path):
    with Path(path).open('r', newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    assert rows, ('Empty table', str(path))
    return rows

def numerical(rows, column):
    import numpy as np
    value = np.asarray([float(row[column]) for row in rows], dtype=np.float64)
    assert value.size > 0 and np.isfinite(value).all(), ('Invalid values', column)
    return value

def descriptive_pair(x, y):
    """Descriptive raw-scale Pearson correlation and cross-minus-observed bias.

    The square of r is NOT an out-of-sample predictive R². Repeated positions
    and pump levels are not treated as independent inferential replicates.
    """
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    assert x.ndim == 1 and x.shape == y.shape and 3 <= len(x) <= 60
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert np.std(x) > 0 and np.std(y) > 0
    r = float(np.corrcoef(x, y)[0, 1])
    dif = y-x
    return {'n': len(x), 'pearson_r': r, 'pearson_r_squared': r*r,
            'bias_fitted_minus_observed': float(np.mean(dif)),
            'mean_absolute_difference': float(np.mean(np.abs(dif))),
            'rmse': float(np.sqrt(np.mean(dif*dif)))}

def check_interval(obs, pred, lo, hi):
    """Validate interval ordering and return pointwise inclusion counts."""
    import numpy as np
    arrays = [np.asarray(a, dtype=np.float64) for a in (obs, pred, lo, hi)]
    assert all(v.shape == arrays[0].shape for v in arrays)
    assert all(np.isfinite(v).all() for v in arrays)
    assert np.all(arrays[2] <= arrays[1]) and np.all(arrays[1] <= arrays[3])
    inside = (arrays[2] <= arrays[0]) & (arrays[0] <= arrays[3])
    return {'within_95_pi': int(np.sum(inside)), 'outside_95_pi': int(np.sum(~inside))}

def validate_balloon(rows, generator, fitted, metric):
    """Return one observed/cross-fit trajectory with all 30 ordinal balloon indices."""
    import numpy as np
    selected = sorted((v for v in rows if v['metric'] == metric),
                      key=lambda v: int(v['balloon_index']))
    assert len(selected) == 30
    assert [int(v['balloon_index']) for v in selected] == list(range(1, 31))
    assert all(v['generator'] == generator and v['fit_model'] == fitted
               and int(v['replicate']) == 1 and int(v['n_ppc_paths']) == 256
               for v in selected)
    x = np.arange(1, 31, dtype=np.float64)
    obs, pred, lo, hi = [numerical(selected, key) for key in
                         ('observed', 'ppc_mean', 'ppc_q025', 'ppc_q975')]
    interval = check_interval(obs, pred, lo, hi)
    if metric == 'burst_rate':
        assert np.all((0 <= obs) & (obs <= 1))
        assert np.all((0 <= lo) & (hi <= 1))
    else:
        assert np.all(obs >= 0) and np.all(lo >= 0)
    return {'x': x, 'obs': obs, 'pred': pred, 'lo': lo, 'hi': hi,
            'coverage': interval,
            'statistics': descriptive_pair(obs, pred)}

def validate_levels(rows, generator, fitted):
    """Drop unobserved exposures rather than turning missing levels into zeros."""
    import numpy as np
    selected = sorted(rows, key=lambda v: int(v['level']))
    assert len(selected) == 11
    assert [int(v['level']) for v in selected] == [1,2,3,5,7,10,20,40,60,80,100]
    assert all(v['generator'] == generator and v['fit_model'] == fitted and
               int(v['replicate']) == 1 and int(v['n_ppc_paths_total']) == 256
               for v in selected)
    valid = [v for v in selected if v['observed_p_continue'] not in ('', None, 'nan', 'NaN')]
    absent = [int(v['level']) for v in selected if v not in valid]
    expected = 11 if generator == 'M3' else 5
    assert len(valid) == expected and len(absent) == 11-expected
    assert all(int(v['observed_exposures']) > 0 for v in valid)
    assert all(int(v['observed_exposures']) == 0 for v in selected if v not in valid)
    x = np.asarray([int(v['level']) for v in valid], dtype=np.float64)
    obs, pred, lo, hi = [numerical(valid, key) for key in
                         ('observed_p_continue', 'ppc_mean_p_continue',
                          'ppc_q025', 'ppc_q975')]
    assert all(np.all((0 <= a) & (a <= 1)) for a in (obs, pred, lo, hi))
    coverage = check_interval(obs, pred, lo, hi)
    return {'x': x, 'obs': obs, 'pred': pred, 'lo': lo, 'hi': hi,
            'coverage': coverage, 'missing_indices': absent,
            'statistics': descriptive_pair(obs, pred)}

def figure_theme():
    """Use approved G3.4–G3.6 v2 fonts, weights, and palette consistently."""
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
        'figure.facecolor':'white','axes.facecolor':'white',
        'savefig.facecolor':'white','pdf.fonttype':42,'ps.fonttype':42,
        'svg.fonttype':'none','mathtext.fontset':'dejavusans',
        'axes.unicode_minus':True,
    })

def clean_axes(ax,grid_axis='y'):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis,which='major',color=GRID,lw=0.52,zorder=-10)
    ax.tick_params(which='both',direction='out',pad=2)

def panel_header(ax,letter,title,stat=None,kind='position'):
    """Short panel heading and a non-obscuring strip of essential statistics."""
    ax.text(0,1.205,letter+'   '+title,transform=ax.transAxes,
            ha='left',va='bottom',fontsize=8.8,fontweight='bold',
            clip_on=False,color=DARK)
    if stat is not None:
        r=stat['pearson_r'];rsq=stat['pearson_r_squared']
        bias=stat['bias_fitted_minus_observed'];n=stat['n']
        bias_digits=4 if (kind in ('rate','level')) else 3
        r2_digits=4 if rsq<0.01 else 3
        text=(r'$r={:+.3f}$   $r^2={:.{r2}f}$   bias $={:+.{b}f}$   $n={}$'
              .format(r,rsq,bias,n,r2=r2_digits,b=bias_digits))
        ax.text(0,1.075,text,transform=ax.transAxes,ha='left',va='bottom',
                fontsize=6.9,color=DARK,clip_on=False)

def save(fig,pub,stem):
    from matplotlib import pyplot as plt
    target=pub/'figures'
    target.mkdir(parents=True,exist_ok=True)
    for ext in ('pdf','svg','png'):
        file=target/(stem+'.'+ext)
        assert not file.exists(), ('Refuse to overwrite figure',file)
        options={'facecolor':'white','edgecolor':'none'}
        if ext=='png': options['dpi']=450
        fig.savefig(str(file),**options)
    plt.close(fig)

def shared_legend(fig,handles,labels,ncol):
    fig.legend(handles,labels,ncol=ncol,loc='lower center',
               bbox_to_anchor=(0.5,0.015),frameon=False,
               columnspacing=1.15,handlelength=1.5,handletextpad=.4,
               borderaxespad=0,labelspacing=0.1)

def make_figures(ev,pub):
    """Draw only from validated archived tables; never generate posterior paths."""
    import numpy as np
    figure_theme()
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    # G3.1: one dataset summary per statistic; r/r² is mathematically undefined.
    fig,axes=plt.subplots(2,2,figsize=(8.65,5.55))
    fig.subplots_adjust(left=.10,right=.98,top=.89,bottom=.15,hspace=.62,wspace=.29)
    for index,g in enumerate(ev['group']):
        gen=g['generator'];metric=g['metric'];r=index//2;c=index%2
        ax=axes[r,c]
        obs=float(g['observed'])
        clean_axes(ax,grid_axis='x')
        for fit,mark,y,color in (('self','o',.34,SELF),('cross','s',.74,CROSS)):
            mean,lo,hi=(float(g[fit+'_ppc_'+f]) for f in ('mean','q025','q975'))
            ax.errorbar(mean,y,xerr=np.asarray([[mean-lo],[hi-mean]]),
                        fmt=mark,markersize=4.6,markeredgewidth=.50,
                        markeredgecolor=DARK,markerfacecolor=color,
                        color=color,ecolor=color,elinewidth=.9,
                        capsize=2.5,capthick=.85,zorder=4)
        ax.axvline(obs,color=GENERATED,lw=.95,ls=(0,(3,2.7)),zorder=1)
        ax.set_yticks([.34,.74]);ax.set_yticklabels(['Self-fit','Cross-fit'])
        ax.set_ylim(.05,1.04)
        all_data=[obs]+[float(g[f'{fit}_ppc_{part}']) for fit in ('self','cross')
                        for part in ('q025','q975')]
        low,high=min(all_data),max(all_data)
        width=high-low if high>low else max(abs(high),1.0)*.05
        ax.set_xlim(low-.07*width,high+.07*width)
        ax.set_xlabel('Pumps / balloon' if metric=='mean_pumps' else 'Bursts / 1,800 balloons')
        panel_header(ax,'ABCD'[index],gen+'-generated · '+('Mean pumps' if metric=='mean_pumps' else 'Bursts'))
    handles=[Line2D([0],[0],color=GENERATED,lw=.95,ls=(0,(3,2.7))),
             Line2D([0],[0],marker='o',ls='None',color=SELF,
                    markerfacecolor=SELF,markeredgecolor=DARK,markersize=5),
             Line2D([0],[0],marker='s',ls='None',color=CROSS,
                    markerfacecolor=CROSS,markeredgecolor=DARK,markersize=5),
             Line2D([0],[0],marker='|',ls='None',color=INTERVAL,
                    markersize=10,markeredgewidth=.95)]
    shared_legend(fig,handles,['Generated','Self-fit','Cross-fit','95% PI'],4)
    save(fig,pub,FIGURES[0])

    # G3.2: two 30-position trajectories per synthetic generator.
    fig,axes=plt.subplots(2,2,figsize=(9.0,6.45))
    fig.subplots_adjust(left=.10,right=.985,top=.86,bottom=.13,hspace=.68,wspace=.27)
    for i,gen in enumerate(('M3','M4')):
        for j,metric in enumerate(('mean_pumps','burst_rate')):
            ax=axes[i,j]
            c=ev['cases'][gen][metric]
            x,obs,pred,lo,hi=(c[k] for k in ('x','obs','pred','lo','hi'))
            clean_axes(ax)
            ax.fill_between(x,lo,hi,color=INTERVAL,alpha=.20,lw=0,zorder=1)
            ax.plot(x,obs,lw=1.03,color=GENERATED,marker='o',ms=2.5,
                    markeredgewidth=0,zorder=3)
            ax.plot(x,pred,lw=1.22,color=CROSS,marker='s',ms=2.15,
                    markeredgewidth=0,zorder=4)
            ax.set_xlim(.7,30.3);ax.set_xticks([1,5,10,15,20,25,30])
            values=np.concatenate((obs,lo,hi))
            low,high=float(np.min(values)),float(np.max(values))
            if metric=='burst_rate':
                low=max(0,low-.07*(high-low));high=min(1,high+.07*(high-low))
            else:
                padding=.09*(high-low)
                low=max(0,low-padding);high+=padding
            assert low<high
            ax.set_ylim(low,high)
            ax.set_xlabel('Balloon position')
            ax.set_ylabel('Pumps / balloon' if metric=='mean_pumps' else 'Burst proportion')
            panel_header(ax,'ABCD'[2*i+j],gen+'-generated · '+(
                         'Mean pumps' if metric=='mean_pumps' else 'Burst rate'),
                         c['statistics'],kind='rate' if metric=='burst_rate' else 'position')
    handles=[Line2D([0],[0],color=GENERATED,lw=1.2,marker='o',ms=3),
             Line2D([0],[0],color=CROSS,lw=1.2,marker='s',ms=3),
             Patch(facecolor=INTERVAL,alpha=.25,edgecolor='none')]
    shared_legend(fig,handles,['Generated','Cross-fit PPC mean','95% PI'],3)
    save(fig,pub,FIGURES[1])

    # G3.3: missing pump opportunities have NO displayed estimate or band.
    fig,axes=plt.subplots(1,2,figsize=(9.1,3.65))
    fig.subplots_adjust(left=.085,right=.985,top=.75,bottom=.24,wspace=.28)
    for i,gen in enumerate(('M3','M4')):
        ax=axes[i]
        c=ev['cases'][gen]['continuation']
        x,obs,pred,lo,hi=(c[k] for k in ('x','obs','pred','lo','hi'))
        clean_axes(ax)
        if gen=='M3':
            ax.set_xscale('log')
            from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
            ticks=[1,2,5,10,20,50,100]
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_major_formatter(FixedFormatter([str(v) for v in ticks]))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlim(.85,115)
            ax.set_ylim(.88,1.01)
            ax.set_xlabel('Pump index (log scale)')
        else:
            ax.set_xlim(.65,7.35)
            ax.set_ylim(0,.9)
            ax.set_xticks([1,2,3,5,7])
            ax.set_xlabel('Pump index')
        ax.vlines(x,lo,hi,colors=INTERVAL,lw=1.05,alpha=.74,zorder=1)
        ax.plot(x,obs,marker='o',ms=3.5,lw=1.05,color=GENERATED,zorder=4)
        ax.plot(x,pred,marker='s',ms=3.2,lw=1.17,color=CROSS,zorder=5)
        ax.set_ylabel('P(continue | exposed)')
        panel_header(ax,'AB'[i],gen+'-generated · Continuation',
                     c['statistics'],kind='level')
    handles=[Line2D([0],[0],color=GENERATED,lw=1.1,marker='o',ms=3.6),
             Line2D([0],[0],color=CROSS,lw=1.2,marker='s',ms=3.3),
             Line2D([0],[0],color=INTERVAL,ls='None',marker='|',ms=11,
                    markeredgewidth=1.0)]
    shared_legend(fig,handles,['Generated','Cross-fit PPC mean','95% PI'],3)
    save(fig,pub,FIGURES[2])

INPUT_SHA = {'Table_G3_1_TwoWay_Group_Comparison.csv': '24607e6aa80903e6596a68eba9b472c31607ca63ad74f4a9f3f3756ebfd73600', 'Table_G3_2_Pointwise_Coverage_Summary.csv': 'ead932d7be9fe7c65703cab69e24f830807a99e375f0c156951856aa67b3e12b', 'source_tables/Table_G3_M3gen_M4fit_Rep01_Balloon_PPC.csv': '629264392733a73449f8bb746f222dafc279cf7332d7401ee2a60b6d42b7d1ed', 'source_tables/Table_G3_M3gen_M4fit_Rep01_Level_PPC.csv': '245bf2184dd671ae238b83837328d1fb3a19ca855d819554734f038b5fc3b7ba', 'source_tables/Table_G3_M4gen_M3fit_Rep01_Balloon_PPC.csv': '73003fe9196212726869076ac7febf138adc2934a7bf58ff2cfe17350a51bb5b', 'source_tables/Table_G3_M4gen_M3fit_Rep01_Level_PPC.csv': '25e0ab48c453b1bd0da62589aaf125f6cf72dc4862202a12d06d1100d600abbc'}

def prepare(public):
    for name, expected in INPUT_SHA.items():
        assert sha256(public / name) == expected, name
    group = read_rows(public/TABLE_GROUP)
    coverage = read_rows(public/TABLE_COVERAGE)
    assert len(group) == 12 and len(coverage) == 10
    assert sorted((v['generator'],v['metric']) for v in group) == sorted(
        (gen,metric) for gen in ('M3','M4') for metric in METRICS)
    inputs = {}
    metrics = []
    for gen in ('M3','M4'):
        spec = INPUTS[gen]
        fitted = spec['fitted']
        balloon = read_rows(public/'source_tables'/spec['balloon'])
        level = read_rows(public/'source_tables'/spec['level'])
        assert len(balloon) == 60 and len(level) == 11
        cases = {}
        for metric in ('mean_pumps','burst_rate'):
            result = validate_balloon(balloon,gen,fitted,metric)
            cases[metric]=result
            stats=result['statistics']
            metrics.append({'figure':'G3.2','generator':gen,'cross_fitted_model':fitted,
                'metric':metric,'unit':'pumps/balloon' if metric=='mean_pumps' else 'burst proportion',
                'dimension':'balloon positions','n':stats['n'],
                'pearson_r':stats['pearson_r'],
                'pearson_r_squared':stats['pearson_r_squared'],
                'bias_fitted_minus_observed':stats['bias_fitted_minus_observed'],
                'mean_absolute_difference':stats['mean_absolute_difference'],
                'rmse':stats['rmse'],
                'within_95_pi':result['coverage']['within_95_pi'],
                'outside_95_pi':result['coverage']['outside_95_pi']})
        cases['continuation']=validate_levels(level,gen,fitted)
        stats=cases['continuation']['statistics']
        metrics.append({'figure':'G3.3','generator':gen,'cross_fitted_model':fitted,
            'metric':'conditional_continuation','unit':'probability',
            'dimension':'observed pump opportunities','n':stats['n'],
            'pearson_r':stats['pearson_r'],
            'pearson_r_squared':stats['pearson_r_squared'],
            'bias_fitted_minus_observed':stats['bias_fitted_minus_observed'],
            'mean_absolute_difference':stats['mean_absolute_difference'],
            'rmse':stats['rmse'],
            'within_95_pi':cases['continuation']['coverage']['within_95_pi'],
            'outside_95_pi':cases['continuation']['coverage']['outside_95_pi']})
        inputs[gen]=cases

    # Recompute pointwise interval inclusion from the exact archived CSVs.
    # Balloon coverage combines two metrics; Level excludes missing exposure.
    for gen in ('M3','M4'):
        selected=[r for r in coverage if r['generator']==gen and r['table']=='Balloon_PPC']
        assert len(selected)==1
        observed=inputs[gen]['mean_pumps']['coverage']
        other=inputs[gen]['burst_rate']['coverage']
        assert int(selected[0]['inside'])==observed['within_95_pi']+other['within_95_pi']
        assert int(selected[0]['outside'])==observed['outside_95_pi']+other['outside_95_pi']
        assert int(selected[0]['total'])==60
        selected=[r for r in coverage if r['generator']==gen and r['table']=='Level_PPC']
        assert len(selected)==1
        level=inputs[gen]['continuation']
        assert int(selected[0]['inside'])==level['coverage']['within_95_pi']
        assert int(selected[0]['outside'])==level['coverage']['outside_95_pi']
        assert int(selected[0]['undefined'])==len(level['missing_indices'])
        assert int(selected[0]['total'])==11
    # Check all four group figure rows and their pointwise PI inclusion flags.
    selected_group=[]
    for gen in ('M3','M4'):
        for metric in ('mean_pumps','total_bursts'):
            selected=[v for v in group if v['generator']==gen and v['metric']==metric]
            assert len(selected)==1
            g=selected[0]
            assert int(g['replicate'])==1 and g['fitted_cross_model']==INPUTS[gen]['fitted']
            for prefix in ('self','cross'):
                mean,lo,hi=(float(g[prefix+'_ppc_'+f]) for f in ('mean','q025','q975'))
                assert math.isfinite(mean) and lo<=mean<=hi
                assert int(g[prefix+'_observed_inside_95'])==int(lo<=float(g['observed'])<=hi)
            selected_group.append(g)
    assert len(metrics)==6 and len(selected_group)==4
    assert set((r['generator'], r['metric']) for r in metrics) == set(EXPECTED_TRENDS)
    for item in metrics:
        n, r_expected, bias_expected = EXPECTED_TRENDS[(item['generator'],item['metric'])]
        assert item['n'] == n
        assert math.isclose(item['pearson_r'],r_expected,rel_tol=1e-10,abs_tol=1e-10)
        assert math.isclose(item['bias_fitted_minus_observed'],bias_expected,
                            rel_tol=1e-10,abs_tol=1e-10)
        assert math.isclose(item['pearson_r_squared'],item['pearson_r']**2,
                            rel_tol=1e-12,abs_tol=1e-12)
    return {'group': selected_group, 'cases': inputs, 'metrics': metrics}


def build(source, output):
    make_figures(prepare(source), output)

