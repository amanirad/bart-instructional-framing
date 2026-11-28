"""Paired behavioral contrasts for 60 linked participants."""
import math
import statistics as stats

def beta_contfrac(a: float, b: float, x: float) -> float:
    """Lentz continued fraction for regularized incomplete beta."""
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a+b)*x/(a+1.0)
    if abs(d) < tiny: d = tiny
    d = 1.0/d
    h = d
    for m in range(1, 2001):
        m2 = m*2
        aa = m*(b-m)*x/((a+m2-1)*(a+m2))
        d = 1+aa*d
        if abs(d) < tiny: d = tiny
        c = 1+aa/c
        if abs(c) < tiny: c = tiny
        d=1/d; h*=d*c
        aa = -(a+m)*(a+b+m)*x/((a+m2)*(a+m2+1))
        d=1+aa*d
        if abs(d) < tiny: d=tiny
        c=1+aa/c
        if abs(c) < tiny: c=tiny
        d=1/d
        z=d*c;h*=z
        if abs(z-1)<3e-14:
            return h
    raise ArithmeticError('Incomplete-beta continued fraction failed')


def betai(x: float, a: float, b: float) -> float:
    if not 0 <= x <= 1 or min(a, b) <= 0:
        raise ValueError('Invalid incomplete beta arguments')
    if x == 0 or x == 1: return x
    front = math.exp(math.lgamma(a+b)-math.lgamma(a)-math.lgamma(b)+a*math.log(x)+b*math.log1p(-x))
    if x < (a+1)/(a+b+2):
        return front*beta_contfrac(a,b,x)/a
    return 1-front*beta_contfrac(b,a,1-x)/b


def p_two_sided_t(t: float, df: int) -> float:
    return betai(df/(df+t*t), df/2, .5)


def tcrit95(df: int) -> float:
    a,b=0.0,100.0
    for _ in range(80):
        m=(a+b)/2
        if p_two_sided_t(m,df)>0.05: a=m
        else: b=m
    return (a+b)/2


def sign_test(x: list[float]) -> tuple[int, int, int, float]:
    positive=sum(v>0 for v in x)
    negative=sum(v<0 for v in x)
    zero=len(x)-positive-negative
    n=positive+negative
    probability=1.0 if n==0 else min(1.0,2*sum(math.comb(n,k) for k in range(min(positive,negative)+1))/2**n)
    return positive, negative, zero, probability


def paired_test(a: list[float], b: list[float]) -> dict:
    if len(a)!=60 or len(b)!=60: raise ValueError('Require 60 linked participant pairs')
    d=[x-y for x,y in zip(a,b)]
    mu=stats.mean(d);sd=stats.stdev(d);se=sd/math.sqrt(60)
    t=mu/se if se>0 else 0.0
    v=tcrit95(59)
    pos,neg,zeros,signp=sign_test(d)
    return {'n_paired':60,'A_mean':stats.mean(a),'A_between_person_sd':stats.stdev(a),
        'B_mean':stats.mean(b),'B_between_person_sd':stats.stdev(b),
        'mean_paired_A_minus_B':mu,'sd_paired_difference':sd,'standard_error':se,
        'ci95_low':mu-v*se,'ci95_high':mu+v*se,'t_df':59,'t_statistic':t,
        'p_two_sided_t':p_two_sided_t(t,59),'cohen_dz':mu/sd if sd else None,
        'positive_differences':pos,'negative_differences':neg,'zero_differences':zeros,
        'p_two_sided_exact_sign':signp}
