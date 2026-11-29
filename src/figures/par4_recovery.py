"""Rebuild publication figures from archived numerical tables."""
import csv
import hashlib
import math
from pathlib import Path

SOURCE_SHA = {
 'manifests/FIGURE_SELECTION.csv':'5da2c74ec8ab729ed6a5b6258ac2e5d9cdc8b9bd02b34a72bff60129f49c627a',
 'tables/validated_synthetic_source/core_individual_posterior_recovery.csv':'5b2b065f2955e43d63d261513a56678b32039fb2f4c80021d7a61fef231ff16a',
 'tables/validated_synthetic_source/core_recovery_by_replication.csv':'b9a580a04abf972b1b1bf4b6fc2a82bd9ee88c5c17157a1ae64befbb55a632eb',
 'tables/validated_synthetic_source/core_fit_diagnostics.csv':'d1ba595c0ab17dfd58c5b76ad270bb5b0042a22f0694bc1062298f43a4005566',
 'tables/02_metrics/TableS_RecoverySummary.csv':'41454a092e5fc0f01ad134303e23b9d112b7727d531f4f2385fc3f6b0321260c',
 'tables/03_problem_vectors/TableS_ProblemVectors_Summary.csv':'ddeaad63f09fde960e884347677c1a260011002480dba59086e2d7160f6eb848',
 'manuscript_and_responses/SUPPLEMENT_PARAMETER_RECOVERY_DRAFT.md':'361015b902e4664364d785652a8b16609973cc198f23dc0a845469e159282e47',
}

PARAMS = ('phi','eta','gam','tau')

LABELS = {'phi':r'$\phi$','eta':r'$\eta$','gam':r'$\gamma$','tau':r'$\tau$'}

FIGURES = (
 ('FigS_Recovery_4Panel','01_recovery'),
 ('FigS_Recovery_Metrics_4Panel','02_metrics'),
 ('FigS_ProblemVectors_4Panel_Linear','03_problem_vectors'),
)

COLOR = '#23658A'

DARK='#203341'

GUIDE='#8A969D'

GRID='#E8EDF0'

INTERVAL='#72A7C1'

ACCENT='#B06B43'

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1048576),b''):h.update(part)
    return h.hexdigest()

def csv_read(path):
    with Path(path).open('r',encoding='utf-8',newline='') as f:
        reader=csv.DictReader(f)
        assert reader.fieldnames, ('empty CSV',str(path))
        return list(reader)

def setup_style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
      'font.family':'DejaVu Sans','font.size':9.0,'axes.titlesize':10.3,
      'axes.labelsize':9.4,'axes.linewidth':.8,'axes.edgecolor':DARK,
      'xtick.labelsize':8.2,'ytick.labelsize':8.2,
      'xtick.major.width':.75,'ytick.major.width':.75,
      'xtick.major.size':3.0,'ytick.major.size':3.0,
      'legend.fontsize':8,'savefig.facecolor':'white','figure.facecolor':'white',
      'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
    })
    return plt

def beautify(ax,ygrid=True):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y',color=GRID,linewidth=.55,zorder=0) if ygrid else None
    ax.tick_params(direction='out',width=.75,length=3.0,color=DARK)
    ax.set_axisbelow(True)

def short_bias(value,pid):
    if pid=='eta':return '{:+.4f}'.format(value*1000)+' (×10⁻³)'
    return '{:+.4f}'.format(value)

def plot_recovery(a,output,plt):
    import numpy as np
    fig,axs=plt.subplots(2,2,figsize=(10.8,8.05))
    fig.subplots_adjust(left=.09,right=.98,top=.91,bottom=.075,hspace=.54,wspace=.29)
    rows=a['rows']; reps=a['repmap'];summaries=a['summaries']
    for ax,pid,letter in zip(axs.flat,PARAMS,'ABCD'):
        x=np.array([float(rows[(1,i,pid)]['true_value']) for i in range(1,61)])
        y=np.array([np.mean([float(rows[(rep,i,pid)]['posterior_mean']) for rep in range(1,11)]) for i in range(1,61)])
        scale=1000.0 if pid=='eta' else 1.0
        x*=scale;y*=scale
        slopes=np.array([float(reps[(j,pid)]['regression_slope']) for j in range(1,11)])
        intercepts=np.array([float(reps[(j,pid)]['regression_intercept'])*scale for j in range(1,11)])
        xmin=min(np.min(x),np.min(y));xmax=max(np.max(x),np.max(y))
        span=max(xmax-xmin,1e-8)
        limlo=xmin-.07*span;limhi=xmax+.07*span
        if pid in ('eta','gam','tau'):limlo=max(0,limlo)
        xx=np.linspace(limlo,limhi,180)
        curves=slopes[:,None]*xx[None,:]+intercepts[:,None]
        q05,q95=np.quantile(curves,[.05,.95],axis=0)
        ax.fill_between(xx,q05,q95,color=INTERVAL,alpha=.19,zorder=1,linewidth=0)
        line=np.polyfit(x,y,1)
        ax.plot(xx,np.polyval(line,xx),color=COLOR,lw=1.35,zorder=3)
        ax.plot([limlo,limhi],[limlo,limhi],color=GUIDE,lw=.92,linestyle=(0,(5,4)),zorder=2)
        ax.scatter(x,y,s=16,marker='o',alpha=.80,c=COLOR,edgecolors='white',linewidths=.3,zorder=4)
        for subj in (3,7):
            xx0=x[subj-1]; yy0=y[subj-1]
            if pid in ('gam','tau'):
                ax.scatter([xx0],[yy0],s=46,facecolors='none',edgecolors=ACCENT,linewidths=1.0,zorder=5)
        ax.set_xlim(limlo,limhi);ax.set_ylim(limlo,limhi)
        if pid=='eta':unit=' (×10⁻³)'
        else:unit=''
        ax.set_xlabel('Generating '+LABELS[pid]+unit)
        ax.set_ylabel('Mean fitted '+LABELS[pid]+unit)
        ax.set_title(letter+'  '+LABELS[pid],loc='left',fontweight='bold',pad=10)
        s=summaries[pid]
        txt=(r'$\overline{r}$'+' = '+format(float(s['pearson_r_mean']),'.3f')+'   '
             +r'$\overline{R^2_{rec}}$'+' = '+format(float(s['predictive_R2_mean']),'.3f')+'\n'
             +'Bias = '+short_bias(float(s['bias_mean']),pid))
        ax.text(.025,.973,txt,transform=ax.transAxes,ha='left',va='top',fontsize=7.6,
                color=DARK,bbox={'boxstyle':'round,pad=.25','facecolor':'white','edgecolor':GRID,'alpha':.93},zorder=7)
        beautify(ax)
    return fig

def plot_metrics(a,output,plt):
    import numpy as np
    fig,axs=plt.subplots(2,2,figsize=(10.8,7.35))
    fig.subplots_adjust(left=.09,right=.98,top=.91,bottom=.085,hspace=.53,wspace=.3)
    metrics=[('pearson_r','Pearson '+r'$r$',None),
             ('predictive_R2','Recovery '+r'$R^2$',0.0),
             ('regression_slope','Regression slope',1.0),
             ('credible_interval_coverage95','95% CrI inclusion (%)',95.0)]
    rng=np.random.RandomState(20261114)
    for ax, (field,ylabel,ref),letter in zip(axs.flat,metrics,'ABCD'):
        for j,pid in enumerate(PARAMS):
            values=np.array([float(a['repmap'][(i,pid)][field]) for i in range(1,11)])
            if field=='credible_interval_coverage95': values*=100
            jitter=rng.uniform(-.105,.105,size=10)
            ax.scatter(j+jitter,values,s=17,facecolor=COLOR,edgecolor='white',linewidth=.25,alpha=.64,zorder=3)
            ax.plot([j-.18,j+.18],[np.mean(values)]*2,color=DARK,lw=2.0,solid_capstyle='round',zorder=4)
        if ref is not None:ax.axhline(ref,color=GUIDE,lw=.9,ls=(0,(5,4)),zorder=1)
        ax.set_xlim(-.55,3.55)
        ax.set_xticks(range(4));ax.set_xticklabels([LABELS[p] for p in PARAMS],fontsize=10)
        ax.set_ylabel(ylabel)
        ax.set_title(letter+'  '+ylabel,loc='left',pad=9,fontweight='bold')
        beautify(ax)
    return fig

def plot_examples(a,output,plt):
    import numpy as np
    fig,axs=plt.subplots(2,2,figsize=(10.8,7.65))
    fig.subplots_adjust(left=.095,right=.98,top=.92,bottom=.09,hspace=.55,wspace=.32)
    for ax,(sid,pid),letter in zip(axs.flat,((3,'gam'),(3,'tau'),(7,'gam'),(7,'tau')),'ABCD'):
        sub=[a['rows'][(j,sid,pid)] for j in range(1,11)]
        x=np.arange(1,11)
        med=np.array([float(z['posterior_mean']) for z in sub])
        lower=np.array([float(z['posterior_q025']) for z in sub]);upper=np.array([float(z['posterior_q975']) for z in sub])
        true=float(sub[0]['true_value'])
        err=np.vstack((med-lower,upper-med))
        assert (err>=0).all()
        ax.errorbar(x,med,yerr=err,fmt='o',markersize=3.8,capsize=1.8,
            markerfacecolor=COLOR,markeredgecolor='white',markeredgewidth=.35,
            ecolor=INTERVAL,elinewidth=.9,capthick=.7,color=COLOR,zorder=3)
        ax.axhline(true,color=GUIDE,lw=1.,ls=(0,(5,4)),zorder=2)
        ax.set_xlim(.5,10.5);ax.set_xticks((1,2,4,6,8,10))
        ax.set_ylabel('Fitted '+LABELS[pid]);ax.set_xlabel('Independent trajectory replication')
        ax.set_title('{}  Vector {} · {}'.format(letter,sid,LABELS[pid]),loc='left',fontweight='bold',pad=9)
        cov=a['examples'][(sid,pid)]['n_credible_intervals_covering_truth']
        ax.text(.97,.96,'Coverage '+str(cov)+'/10',transform=ax.transAxes,
            va='top',ha='right',fontsize=8,color=DARK,bbox={
                'boxstyle':'round,pad=.23','facecolor':'white','edgecolor':GRID},zorder=8)
        beautify(ax)
    return fig

def save_fig(fig,stem,dest,plt):
    dest.mkdir(parents=True,exist_ok=True)
    for ext in ('pdf','svg','png'):
        fig.savefig(str(dest/(stem+'.'+ext)),dpi=450,bbox_inches='tight',pad_inches=.13)
    plt.close(fig)

def validate_sources(source):
    """Verify numerical source files and recompute recovery summaries."""
    import numpy as np
    for rel,digest in SOURCE_SHA.items():
        if not rel.startswith('tables/'):
            continue
        path=source/rel
        assert path.is_file() and sha256(path)==digest, ('Source checksum mismatch',rel)
    rows=csv_read(source/'tables/validated_synthetic_source/core_individual_posterior_recovery.csv')
    rep=csv_read(source/'tables/validated_synthetic_source/core_recovery_by_replication.csv')
    fits=csv_read(source/'tables/validated_synthetic_source/core_fit_diagnostics.csv')
    summary=csv_read(source/'tables/02_metrics/TableS_RecoverySummary.csv')
    examples=csv_read(source/'tables/03_problem_vectors/TableS_ProblemVectors_Summary.csv')
    assert (len(rows),len(rep),len(fits),len(summary),len(examples))==(2400,40,10,4,4)
    rep_ids={int(z['replication']) for z in rep}
    assert rep_ids==set(range(1,11))
    keyed={}
    for z in rows:
        key=(int(z['replication']),int(z['subjID']),z['parameter'])
        assert key not in keyed and key[0] in range(1,11) and key[1] in range(1,61) and key[2] in PARAMS
        lo,hi,mean,true=[float(z[v]) for v in ('posterior_q025','posterior_q975','posterior_mean','true_value')]
        assert np.isfinite([lo,hi,mean,true]).all() and lo<=mean<=hi
        assert (z['interval_covers_truth'].lower()=='true')==(lo<=true<=hi)
        assert np.isclose(float(z['error']),mean-true,atol=1e-10,rtol=0)
        keyed[key]=z
    assert len(keyed)==10*60*4
    for pid in PARAMS:
        for subject in range(1,61):
            truth=[float(keyed[(r,subject,pid)]['true_value']) for r in range(1,11)]
            assert np.max(np.abs(np.array(truth)-truth[0]))<1e-12,('Truth changed',pid,subject)
    repmap={(int(z['replication']),z['parameter']):z for z in rep}
    assert len(repmap)==40
    recalc=[]
    for pid in PARAMS:
        for rid in range(1,11):
            sub=[keyed[(rid,i,pid)] for i in range(1,61)]
            x=np.array([float(z['true_value']) for z in sub]); y=np.array([float(z['posterior_mean']) for z in sub])
            delta=y-x; r=float(np.corrcoef(x,y)[0,1]);bias=float(np.mean(delta))
            r2=float(1-np.sum(delta**2)/np.sum((x-x.mean())**2))
            slope=float(np.polyfit(x,y,1)[0])
            cov=float(np.mean([z['interval_covers_truth'].lower()=='true' for z in sub]))
            origin=repmap[(rid,pid)]
            for key,v in [('pearson_r',r),('predictive_R2',r2),('bias',bias),('regression_slope',slope),('credible_interval_coverage95',cov)]:
                assert np.isclose(float(origin[key]),v,atol=2e-9,rtol=1e-8),('Recovery row disagrees',rid,pid,key,origin[key],v)
            recalc.append((rid,pid,r,r2,bias,slope,cov))
    summaries={z['parameter']:z for z in summary}
    assert set(summaries)==set(PARAMS)
    for pid in PARAMS:
        a=np.asarray([[z[j] for j in range(2,7)] for z in recalc if z[1]==pid])
        assert a.shape==(10,5)
        for key,value in [('pearson_r_mean',a[:,0].mean()),('predictive_R2_mean',a[:,1].mean()),('bias_mean',a[:,2].mean()),('regression_slope_mean',a[:,3].mean()),('credible_interval_coverage95_mean',a[:,4].mean())]:
            assert np.isclose(float(summaries[pid][key]),value,atol=2e-9,rtol=1e-8),('Summary disagrees',pid,key)
    assert sorted(int(z['replication']) for z in fits)==list(range(1,11))
    for fit in fits:
        assert fit['status']=='DIAGNOSTICS_PASS'
        assert float(fit['max_rhat'])<1.01 and float(fit['min_ess'])>=400
        assert int(fit['divergences'])==0 and int(fit['treedepth_hits'])==0
        assert float(fit['min_bfmi'])>.3 and float(fit['stan_python_loglik_max_abs_error'])<1e-9
        if int(fit['replication'])==3:assert fit['initialization']=='random'
    examplemap={(int(z['subjID']),z['parameter']):z for z in examples}
    assert set(examplemap)=={(i,p) for i in (3,7) for p in ('gam','tau')}
    for (subject,pid),z in examplemap.items():
        sel=[keyed[(r,subject,pid)] for r in range(1,11)]
        assert int(z['n_independent_replications'])==10
        assert np.isclose(float(z['generating_value']),float(sel[0]['true_value']),atol=1e-12)
        assert np.isclose(float(z['mean_posterior_mean']),np.mean([float(s['posterior_mean']) for s in sel]),atol=1e-11)
        assert int(z['n_credible_intervals_covering_truth'])==sum(s['interval_covers_truth']=='True' for s in sel)
    return {'rows':keyed,'repmap':repmap,'summaries':summaries,'examples':examplemap,'fits':fits,
            'source_files_checked':sum(k.startswith('tables/') for k in SOURCE_SHA)}

def build(source, output):
    audit = validate_sources(source)
    plt = setup_style()
    for (stem, _), fun in zip(FIGURES, (plot_recovery, plot_metrics, plot_examples)):
        save_fig(fun(audit, output, plt), stem, output / 'figures', plt)

