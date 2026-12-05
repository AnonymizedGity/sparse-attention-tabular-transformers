"""Statistical procedures used in the edited paper."""
import math
from functools import reduce
import numpy as np
from scipy.stats import rankdata

def metric_ranks(values,regression=False):
    ordered=sorted(values.items(),key=lambda x:x[1],reverse=not regression);result={};i=0
    while i<len(ordered):
        j=i+1
        while j<len(ordered) and math.isclose(ordered[i][1],ordered[j][1],rel_tol=1e-12,abs_tol=1e-15):j+=1
        for k,_ in ordered[i:j]:result[k]=(i+1+j)/2
        i=j
    return result

def sign_p(wins,losses):
    n=wins+losses
    return min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n) if n else 1.

def holm(pvalues):
    p=np.asarray(pvalues,float);order=np.argsort(p);out=np.empty(len(p));running=0.
    for i,k in enumerate(order):running=max(running,(len(p)-i)*p[k]);out[k]=min(1.,running)
    return out

def bh(pvalues):
    p=np.asarray(pvalues,float);order=np.argsort(p);out=np.empty(len(p))
    out[order]=np.minimum(1,np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1])
    return out

def stratified_signed_rank(effects,groups):
    """Exact two-sided independent-sign null for Equation (14), using integer DP.

    Zero effects contribute no rank. Denominators retain original task-group N.
    Average ranks and the two group denominators are represented exactly.
    """
    x=np.asarray(effects,float);g=np.asarray(groups)
    assert np.isfinite(x).all()
    labels=sorted(set(g));sizes={k:int(sum(g==k)) for k in labels}
    denominator=math.lcm(*sizes.values());weights=[];signs=[]
    for k in labels:
        vals=x[g==k];vals=vals[vals!=0]
        r=rankdata(abs(vals),method='average')
        weights.extend((np.rint(2*r).astype(int)*(denominator//sizes[k])).tolist())
        signs.extend(np.sign(vals).astype(int).tolist())
    if not weights:return 1.,0.
    gcd=reduce(math.gcd,weights);weights=[w//gcd for w in weights]
    total=sum(weights);observed=sum(w*s for w,s in zip(weights,signs))
    counts=[0]*(total+1);counts[0]=1;end=0
    for w in weights:
        for s in range(end,-1,-1):counts[s+w]+=counts[s]
        end+=w
    extreme=sum(c for i,c in enumerate(counts) if abs(2*i-total)>=abs(observed))
    return extreme/2**len(weights),observed*gcd/(2*denominator)

def blocked_spearman(x,y,blocks,*,permutations=99999,seed=20261015,batch_size=1000):
    """Two-sided dataset-level blocked permutations, plus-one correction."""
    x=np.asarray(x,float);y=np.asarray(y,float);blocks=np.asarray(blocks)
    keep=np.isfinite(x)&np.isfinite(y);x=x[keep];y=y[keep];blocks=blocks[keep]
    if len(x)<3 or len(set(x))<2 or len(set(y))<2:return len(x),float('nan'),float('nan')
    rx=rankdata(x);ry=rankdata(y);rx-=rx.mean();ry-=ry.mean()
    norm=np.linalg.norm(rx)*np.linalg.norm(ry);observed=float(rx@ry/norm)
    rng=np.random.default_rng(seed);ids=[np.flatnonzero(blocks==b) for b in sorted(set(blocks))];extreme=0
    for start in range(0,permutations,batch_size):
        n=min(batch_size,permutations-start);values=np.tile(ry,(n,1))
        for ix in ids:
            order=np.argsort(rng.random((n,len(ix))),axis=1)
            values[:,ix]=ry[ix][order]
        null=values@rx/norm
        extreme+=int(sum(abs(null)>=abs(observed)-1e-12))
    return len(x),observed,(extreme+1)/(permutations+1)
