"""Balanced two-period, two-sequence crossover contrasts."""
import math
import numpy as np
from scipy import stats
import statsmodels.api as sm

PERM_SEED = 20261117
BOOT_SEED = 20261118
PERM_N = 150000
BOOT_N = 50000

def desc(v):
    return {'n':int(len(v)), 'mean':float(np.mean(v)), 'sd':float(np.std(v,ddof=1)),
            'median':float(np.median(v)), 'min':float(np.min(v)),
            'max':float(np.max(v))}


def welch(effect, se, df):
    t=float(effect/se)
    lo,hi=stats.t.interval(.95,df,loc=effect,scale=se)
    return {'estimate':float(effect),'se':float(se),'df':float(df),'t':t,
            'p_two_sided':float(2*stats.t.sf(abs(t),df)),
            'ci95_lower':float(lo),'ci95_upper':float(hi)}


def contrast(a,b,order):
    """Balanced 2x2 crossover: no separable carryover estimate with two periods.

    D = A-B. E[D | AB]=treatment - period; E[D | BA]=treatment + period.
    Subject-average sequence difference compares AB vs BA between people.
    """
    ab=order==1;ba=order==2
    assert ab.sum()==ba.sum()==30
    D=a-b; d1=D[ab]; d2=D[ba]
    v1=np.var(d1,ddof=1)/len(d1); v2=np.var(d2,ddof=1)/len(d2)
    se=.5*math.sqrt(v1+v2)
    df=(v1+v2)**2/(v1*v1/(len(d1)-1)+v2*v2/(len(d2)-1))
    trt=welch((np.mean(d1)+np.mean(d2))/2,se,df)
    period=welch((np.mean(d2)-np.mean(d1))/2,se,df)
    means=(a+b)/2
    avg1,avg2=means[ab],means[ba]
    c1=np.var(avg1,ddof=1)/len(avg1); c2=np.var(avg2,ddof=1)/len(avg2)
    dfseq=(c1+c2)**2/(c1*c1/(len(avg1)-1)+c2*c2/(len(avg2)-1))
    seq=welch(np.mean(avg1)-np.mean(avg2),math.sqrt(c1+c2),dfseq)
    p1=np.where(ab,a,b);p2=np.where(ab,b,a)
    paired=stats.ttest_rel(a,b)
    lo,hi=stats.t.interval(.95,len(D)-1,loc=np.mean(D),scale=stats.sem(D))
    return {'condition_A_minus_B':trt,'period_2_minus_1':period,'sequence_AB_minus_BA_subject_average':seq,
            'direct_paired_A_minus_B':dict(estimate=float(np.mean(D)),t=float(paired.statistic),
                    df=59,p_two_sided=float(paired.pvalue),ci95_lower=float(lo),ci95_upper=float(hi)),
            'cell_descriptives':{'AB_P1_A':desc(a[ab]),'AB_P2_B':desc(b[ab]),
                'BA_P1_B':desc(b[ba]),'BA_P2_A':desc(a[ba]),
                'P1_pooled':desc(p1),'P2_pooled':desc(p2)},
            'sequence_specific_A_minus_B':{'AB':desc(d1),'BA':desc(d2)}}


def sensitivity(a,b,order,n_perm=PERM_N,n_boot=BOOT_N):
    ab=order==1;ba=order==2
    x=a-b; means=(a+b)/2
    treatment=(np.mean(x[ab])+np.mean(x[ba]))/2
    period=(np.mean(x[ba])-np.mean(x[ab]))/2
    sequence=np.mean(means[ab])-np.mean(means[ba])
    observed=[treatment,period,sequence]
    rng=np.random.default_rng(PERM_SEED)
    hits_period=hits_sequence=0
    # Balanced label permutation preserves n=30 in each sequence. It checks
    # sensitivity, not an exact randomisation proof without assignment records.
    for j in range(0,n_perm,5000):
        n=min(5000,n_perm-j)
        selected=np.argsort(rng.random((n,60)),axis=1)[:,:30]
        mask=np.zeros((n,60),dtype=bool)
        np.put_along_axis(mask,selected,True,axis=1)  # permuted BA
        perm_period=(np.where(mask,x,-x).sum(axis=1))/60
        perm_seq=(np.where(mask,-means,means).sum(axis=1))/30
        hits_period+=int(np.count_nonzero(np.abs(perm_period)>=abs(period)-1e-12))
        hits_sequence+=int(np.count_nonzero(np.abs(perm_seq)>=abs(sequence)-1e-12))
    rng=np.random.default_rng(BOOT_SEED)
    t_list=[];p_list=[];s_list=[]
    # Stratified resampling preserves the actual 30/30 sequence counts.
    for j in range(0,n_boot,5000):
        n=min(5000,n_boot-j)
        u=rng.integers(0,30,size=(n,30));w=rng.integers(0,30,size=(n,30))
        d1=x[ab][u].mean(axis=1);d2=x[ba][w].mean(axis=1)
        t_list.extend(((d1+d2)/2).tolist());p_list.extend(((d2-d1)/2).tolist())
        s_list.extend((means[ab][u].mean(axis=1)-means[ba][w].mean(axis=1)).tolist())
    def interval(values):return [float(q) for q in np.quantile(values,[.025,.975])]
    # Robust cross-check: 120-row OLS, clustered by person.
    seqBA=np.repeat(ba.astype(int),2);P2=np.tile(np.array([0,1]),60)
    Acnd=np.where(P2==0,ab.repeat(2),ba.repeat(2)).astype(int)
    X=np.column_stack([np.ones(120),Acnd,P2,seqBA])
    Y=np.column_stack([np.where(ab,a,b),np.where(ab,b,a)]).reshape(-1)
    ids=np.repeat(np.arange(60),2)
    reg=sm.OLS(Y,X).fit(cov_type='cluster',cov_kwds={'groups':ids,'use_correction':True})
    assert np.isclose(reg.params[1],treatment,atol=1e-7)
    assert np.isclose(reg.params[2],period,atol=1e-7)
    assert np.isclose(reg.params[3],-sequence,atol=1e-7)
    loo_period=[];loo_p=[]
    for k in range(60):
        sel=np.arange(60)!=k
        d1=x[ab & sel];d2=x[ba & sel]
        a1=np.var(d1,ddof=1)/len(d1);a2=np.var(d2,ddof=1)/len(d2)
        cur=(d2.mean()-d1.mean())/2
        se=.5*math.sqrt(a1+a2)
        df=(a1+a2)**2/(a1*a1/(len(d1)-1)+a2*a2/(len(d2)-1))
        loo_period.append(float(cur));loo_p.append(float(2*stats.t.sf(abs(cur/se),df)))
    return {
        'permutation_approx_two_sided_p_period':float((hits_period+1)/(n_perm+1)),
        'permutation_approx_two_sided_p_sequence':float((hits_sequence+1)/(n_perm+1)),
        'permutation_iterations':int(n_perm),'permutation_seed':int(PERM_SEED),
        'bootstrap_n':int(n_boot),'bootstrap_seed':int(BOOT_SEED),
        'bootstrap95_condition':interval(t_list),'bootstrap95_period':interval(p_list),
        'bootstrap95_sequence':interval(s_list),
        'cluster_ols':{'condition_estimate':float(reg.params[1]),'period_estimate':float(reg.params[2]),
           'sequence_BA_minus_AB_estimate':float(reg.params[3]),
           'condition_cluster_p_z':float(reg.pvalues[1]),
           'period_cluster_p_z':float(reg.pvalues[2]),
           'sequence_cluster_p_z':float(reg.pvalues[3])},
        'leave_one_person_out_period_estimate_range':[float(min(loo_period)),float(max(loo_period))],
        'leave_one_person_out_period_p_range':[float(min(loo_p)),float(max(loo_p))],
    }
