"""Rebuild publication figures from archived numerical tables."""
import csv
import hashlib
import math
from pathlib import Path

SOURCE_SHA = {
'Table_G2_1_summary_for_journal.csv':'aa2c5e365f0acb65bd98d320c83e71677fe3e6e3cacb94d835f0094297e1a48a',
'Table_G2_2_replicate_results_for_journal.csv':'3bfa738b41ce689255f1a464be62382282da689f8f7bbe4b7ee04c8c6c6e0a76',
'Table_G2_balloon_index_ppc.csv':'3a7a7b76a5dd97a799c25fcd9d6ddd5260c1d995f66a26271ab1e1f998e51fda',
'Table_G2_group_ppc_by_replicate.csv':'5da9a83e782a0d7b5e0bf00f53bae9d2a3df26017655e9e65e8723a1f8f4c9a2',
'Table_G2_pump_index_ppc.csv':'8483e5ca31ea7f1cea72fe7fe38bd14bde537fd2e8438b1ae5d7c51d6a476966',
'Table_G2_source_descriptives.csv':'ee44c6ecb3b74fa1ce0e600df3c0cb3819a60937e34c0b6534ec7deb35b74eb1',
'Table_G2_subject_ppc_by_replicate.csv':'c20438b70bb4c29fb41d252f36595dcf3c8368fc697acd7d88cd6f0467d4cb30',
}

FIGURES = ('Figure_G2_1_Replication_PPC','Figure_G2_2_Balloon_Position',
           'Figure_G2_3_Pump_Index_Continuation','Figure_G2_4_Individual_Residuals')

COLOR = '#23658A'

DARK = '#203341'

GUIDE = '#8A969D'

GRID = '#E8EDF0'

INTERVAL = '#72A7C1'

PALE = '#CAD9E1'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for blob in iter(lambda:f.read(1<<20),b''): h.update(blob)
    return h.hexdigest()

def read_rows(path):
    with Path(path).open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))

def valid_float(row,key):
    number=float(row[key])
    assert math.isfinite(number), ('Non-finite',key)
    return number

def numeric_stats(x,y):
    """Pairwise *descriptive* raw-scale r, r² and bias=mean(PPC−generated)."""
    import numpy as np
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    assert x.shape==y.shape and len(x)>=3
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert np.std(x)>1e-12 and np.std(y)>1e-12
    correlation=float(np.corrcoef(x,y)[0,1]);d=y-x
    return {'n':len(x),'pearson_r':correlation,'pearson_r_squared':correlation**2,
            'bias_ppc_minus_generated':float(d.mean()),
            'mean_absolute_difference':float(np.abs(d).mean())}

def prepare_descriptive(data):
    """Derive and cross-check only plotting coordinates from archived CSV rows."""
    import numpy as np
    replicates={};trends={};exposure={};residuals={};stats=[]
    rows=data['Table_G2_2_replicate_results_for_journal.csv']
    summaries={(r['model'],r['metric']):r for r in data['Table_G2_1_summary_for_journal.csv']}
    for model in ('M3','M4'):
        for metric in ('mean_pumps','total_bursts'):
            a=sorted([r for r in rows if r['model']==model and r['metric']==metric],key=lambda r:int(r['replicate']))
            assert [int(r['replicate']) for r in a]==list(range(1,11))
            obs=np.array([valid_float(r,'observed') for r in a]);pred=np.array([valid_float(r,'ppc_mean') for r in a])
            lo=np.array([valid_float(r,'ppc_q025') for r in a]);hi=np.array([valid_float(r,'ppc_q975') for r in a])
            assert np.all(lo<=pred) and np.all(pred<=hi)
            outside=int(np.sum((obs<lo)|(obs>hi)))
            assert outside==int(summaries[model,metric]['n_replications_outside_pointwise_95'])
            assert math.isclose(float(summaries[model,metric]['mean_observed_minus_ppc']),float(np.mean(obs-pred)),abs_tol=1e-12)
            replicates[model,metric]={'x':np.arange(1,11),'observed':obs,'ppc':pred,'low':lo,'high':hi,'outside':outside}
            stats.append({'figure':'G2.1','model':model,'metric':metric,**numeric_stats(obs,pred),
                          'outside_95_PI':outside,'interval_type':'replicate-level posterior predictive'})
        for metric in ('mean_pumps','burst_rate'):
            a=[r for r in data['Table_G2_balloon_index_ppc.csv'] if r['generator']==model and r['metric']==metric]
            assert len(a)==300
            ab=np.full((10,30),np.nan);pp=np.full((10,30),np.nan)
            for r in a:
                rep=int(r['replicate']);pos=int(r['balloon_index'])
                assert 1<=rep<=10 and 1<=pos<=30
                assert math.isnan(ab[rep-1,pos-1]);ab[rep-1,pos-1]=valid_float(r,'observed')
                pp[rep-1,pos-1]=valid_float(r,'ppc_mean')
            assert np.isfinite(ab).all() and np.isfinite(pp).all()
            obs=ab.mean(axis=0);pred=pp.mean(axis=0)
            trends[model,metric]={'replicate_values':ab,'observed':obs,'ppc':pred}
            stats.append({'figure':'G2.2','model':model,'metric':metric,**numeric_stats(obs,pred),
                          'outside_95_PI':'NOT_APPLICABLE','interval_type':'no interval; averaged means'})
        ar=[r for r in data['Table_G2_pump_index_ppc.csv'] if r['generator']==model]
        levels=sorted({int(r['level']) for r in ar})
        pts=[]
        for level in levels:
            rs=[r for r in ar if int(r['level'])==level]
            assert len(rs)==10 and {int(r['replicate']) for r in rs}==set(range(1,11))
            total_exposure=sum(int(r['observed_exposures']) for r in rs)
            if total_exposure==0:continue
            continuing=sum(int(r['observed_continued']) for r in rs)
            assert 0<=continuing<=total_exposure
            predictions=[]
            for r in rs:
                n=int(r['n_ppc_paths_with_exposure'])
                if n:
                    p=valid_float(r,'ppc_mean_p_continue')
                    predictions.append((p,n))
            assert predictions,('No PPC exposures',model,level)
            predicted=sum(p*n for p,n in predictions)/sum(n for _,n in predictions)
            pts.append({'generator':model,'pump_index':level,'observed_exposures':total_exposure,
                        'observed_continued':continuing,'observed_probability':continuing/total_exposure,
                        'ppc_descriptive_probability':predicted,
                        'ppc_exposed_paths':sum(n for _,n in predictions)})
        assert len(pts)==(11 if model=='M3' else 5),('Unexpected observed exposure points',model,len(pts))
        assert int(sum(p['observed_exposures'] for p in pts))==(117619 if model=='M3' else 47431)
        exposure[model]=pts
        stats.append({'figure':'G2.3','model':model,'metric':'conditional_continuation',
                      **numeric_stats([p['observed_probability'] for p in pts],
                                      [p['ppc_descriptive_probability'] for p in pts]),
                      'outside_95_PI':'NOT_APPLICABLE','interval_type':'descriptive, exposure-conditioned means'})
        for metric in ('mean_pumps','total_bursts'):
            a=[r for r in data['Table_G2_subject_ppc_by_replicate.csv'] if r['generator']==model and r['metric']==metric]
            assert len(a)==600
            values={s:[] for s in range(1,61)}
            for r in a:
                sid=int(r['subject_id']);rep=int(r['replicate'])
                assert sid in values and 1<=rep<=10
                values[sid].append((rep,valid_float(r,'observed')-valid_float(r,'ppc_mean')))
            desc=[]
            for sid in range(1,61):
                seq=sorted(values[sid]);assert [r for r,_ in seq]==list(range(1,11))
                desc.append({'generator':model,'subject_id':sid,'metric':metric,
                             'mean_generated_minus_ppc':float(np.mean([v for _,v in seq]))})
            residuals[model,metric]=desc
    assert len(stats)==10
    return {'replicates':replicates,'trends':trends,'exposure':exposure,
            'residuals':residuals,'statistics':stats}

def fig_theme():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
      'font.family':'DejaVu Sans', 'font.size':9,
      'axes.labelsize':9,'axes.titlesize':10,'axes.titleweight':'semibold',
      'axes.edgecolor':DARK,'axes.linewidth':0.7,'axes.labelcolor':DARK,
      'xtick.color':DARK,'ytick.color':DARK,'xtick.labelsize':8,'ytick.labelsize':8,
      'xtick.major.width':0.65,'ytick.major.width':0.65,
      'xtick.major.size':3,'ytick.major.size':3,
      'legend.fontsize':8,'legend.frameon':False,
      'figure.facecolor':'white','axes.facecolor':'white',
      'savefig.facecolor':'white','pdf.fonttype':42,'svg.fonttype':'none',
      'path.simplify':False,
    })
    return plt

def ax_style(ax, yzero=False):
    ax.grid(axis='y',color=GRID,linewidth=0.65,zorder=0)
    ax.set_axisbelow(True)
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    if yzero: ax.axhline(0,color=GUIDE,lw=0.9,ls=(0,(4,3)),zorder=1)

def stat_tag(ax,row,extra=''):
    """Small, non-occluding statistical strapline above plotting area."""
    st='r={:.2f}   r²={:.2f}   Bias={:+.3g}'.format(row['pearson_r'],row['pearson_r_squared'],row['bias_ppc_minus_generated'])
    if extra: st+='   '+extra
    ax.text(0.0,1.012,st,transform=ax.transAxes,va='bottom',ha='left',fontsize=7.3,color=GUIDE,clip_on=False)

def figure_g21(ev,pub):
    import numpy as np
    plt=fig_theme();f,axes=plt.subplots(2,2,figsize=(7.4,5.8))
    stats={(r['figure'],r['model'],r['metric']):r for r in ev['statistics']}
    for i,model in enumerate(('M3','M4')):
      for j,metric in enumerate(('mean_pumps','total_bursts')):
        ax=axes[i,j];d=ev['replicates'][model,metric]
        x=d['x'];lo=d['low'];hi=d['high'];p=d['ppc'];obs=d['observed']
        ax.errorbar(x-0.10,p,yerr=np.vstack([p-lo,hi-p]),fmt='o',ms=3.25,
                    mfc=COLOR,mec=DARK,mew=0.3,color=INTERVAL,elinewidth=0.76,
                    capsize=1.7,capthick=0.65,zorder=3,label='PPC mean · 95% PI')
        ax.scatter(x+0.10,obs,marker='D',s=13,color=DARK,alpha=.90,
                   linewidths=0,zorder=4,label='Generated')
        ax.set_title('{}   {} · {}'.format('ABCD'[i*2+j],model,
                      'Pumps / balloon' if j==0 else 'Total bursts'),loc='left',pad=19)
        stat_tag(ax,stats['G2.1',model,metric],'outside: {}/10'.format(d['outside']))
        ax.set_xlabel('Synthetic replication')
        ax.set_ylabel('Mean pumps per balloon' if j==0 else 'Bursts per 1,800 balloons')
        ax.set_xticks([1,3,5,7,9]);ax.set_xlim(.4,10.6);ax_style(ax)
    h,l=axes[0,0].get_legend_handles_labels()
    f.legend(h,l,ncol=2,loc='upper center',bbox_to_anchor=(.5,1.02),
             columnspacing=2,handlelength=1.5)
    f.subplots_adjust(left=.11,right=.985,top=.88,bottom=.09,hspace=.49,wspace=.31)
    return f

def figure_g22(ev,pub):
    import numpy as np
    plt=fig_theme();f,axes=plt.subplots(2,2,figsize=(7.4,5.8))
    stats={(r['figure'],r['model'],r['metric']):r for r in ev['statistics']}
    pos=np.arange(1,31)
    for i,model in enumerate(('M3','M4')):
      for j,metric in enumerate(('mean_pumps','burst_rate')):
        ax=axes[i,j];d=ev['trends'][model,metric]
        for rep in d['replicate_values']:
            ax.plot(pos,rep,lw=.42,alpha=.23,color=PALE,zorder=1)
        ax.plot(pos,d['observed'],lw=1.55,color=COLOR,marker='o',markersize=1.7,
                alpha=.96,zorder=3,label='Generated mean')
        ax.plot(pos,d['ppc'],ls=(0,(4,2)),lw=1.2,color=DARK,zorder=4,
                label='PPC mean')
        ax.set_title('{}   {} · {}'.format('ABCD'[i*2+j],model,
                     'Pumps / balloon' if j==0 else 'Burst proportion'),loc='left',pad=19)
        stat_tag(ax,stats['G2.2',model,metric])
        ax.set_xlabel('Balloon position')
        ax.set_ylabel('Mean attempted pumps' if j==0 else 'Burst proportion')
        ax.set_xlim(1,30);ax_style(ax)
    handles,labels=axes[0,0].get_legend_handles_labels()
    f.legend(handles,labels,ncol=2,loc='upper center',bbox_to_anchor=(.5,1.02),
             columnspacing=2,handlelength=2)
    f.subplots_adjust(left=.10,right=.985,top=.88,bottom=.09,hspace=.49,wspace=.31)
    return f

def figure_g23(ev,pub):
    import numpy as np
    plt=fig_theme();f,axes=plt.subplots(2,1,figsize=(7.1,5.4))
    stats={(r['figure'],r['model'],r['metric']):r for r in ev['statistics']}
    for i,model in enumerate(('M3','M4')):
        ax=axes[i];rows=ev['exposure'][model]
        x=np.array([r['pump_index'] for r in rows]);obs=np.array([r['observed_probability'] for r in rows]);
        pp=np.array([r['ppc_descriptive_probability'] for r in rows]);
        ax.plot(x,obs,color=COLOR,lw=1.6,marker='o',ms=3.5,mec=DARK,mew=.25,
                zorder=3,label='Generated')
        ax.plot(x,pp,color=DARK,lw=1.25,ls=(0,(4,2)),marker='s',ms=3.2,
                mfc='white',mec=DARK,mew=.7,zorder=4,label='PPC mean')
        ax.set_title('{}   {} · Continuation'.format('AB'[i],model),loc='left',pad=16)
        stat_tag(ax,stats['G2.3',model,'conditional_continuation'],'n={}'.format(len(rows)))
        ax.set_xlabel('Observed pump index')
        ax.set_ylabel('Conditional P(pump)')
        ax.set_ylim((.90,1.006) if model=='M3' else (-.035,1.025))
        ax.set_xlim(x.min()-max(1,.07*x.max()),x.max()+max(1,.06*x.max()))
        ax_style(ax)
    handles,labels=axes[0].get_legend_handles_labels()
    f.legend(handles,labels,ncol=2,loc='upper center',bbox_to_anchor=(.5,1.025),
             columnspacing=2,handlelength=2)
    f.subplots_adjust(left=.15,right=.985,top=.86,bottom=.10,hspace=.50)
    return f

def figure_g24(ev,pub):
    import numpy as np
    plt=fig_theme();f,axes=plt.subplots(2,2,figsize=(7.4,5.7))
    for i,model in enumerate(('M3','M4')):
      for j,metric in enumerate(('mean_pumps','total_bursts')):
        ax=axes[i,j];rows=ev['residuals'][model,metric]
        x=np.array([r['subject_id'] for r in rows]);y=np.array([r['mean_generated_minus_ppc'] for r in rows])
        ax.scatter(x,y,s=14,facecolor=COLOR,edgecolor=DARK,linewidths=.32,alpha=.77,zorder=3)
        ax.set_title('{}   {} · {}'.format('ABCD'[i*2+j],model,
                   'Pumps / balloon' if j==0 else 'Total bursts'),loc='left',pad=10)
        ax.set_xlabel('Synthetic participant ID')
        ax.set_ylabel('Generated − PPC')
        ax.set_xlim(0,61)
        ax_style(ax,yzero=True)
    f.subplots_adjust(left=.10,right=.985,top=.95,bottom=.09,hspace=.38,wspace=.31)
    return f

def make_figures(ev,public):
    plt=fig_theme()
    directory=public/'figures';directory.mkdir(parents=True,exist_ok=False)
    for stem,constructor in zip(FIGURES,(figure_g21,figure_g22,figure_g23,figure_g24)):
        fig=constructor(ev['descriptive'],public)
        for suffix in ('pdf','svg','png'):
            fig.savefig(directory/(stem+'.'+suffix),dpi=450,facecolor='white',bbox_inches='tight',pad_inches=.09)
        plt.close(fig)

def build(source, output):
    archive = {}
    for name, expected in SOURCE_SHA.items():
        path = source / name
        assert sha(path) == expected, name
        archive[name] = read_rows(path)
    make_figures({'descriptive': prepare_descriptive(archive)}, output)

