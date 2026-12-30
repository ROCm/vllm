"""Numpy model of the window exchange: how many rows resolve, and is the result the installed rule's?"""
import sys
import numpy as np
K,R,CAP,LEFT=2048,4,252,384
NONE=-2**31

def coarse(v,anchor):
    """Monotone, as in own_select.hip: differences near zero follow the value, not the exponent."""
    x=v.astype(np.int32); m=x>>31
    f=np.minimum(x^m,0x7f800000).astype(np.int32).view(np.float32)+np.array([anchor],np.uint32).view(np.float32)
    return ((f.astype(np.float32).view(np.int32)-np.int32(anchor))^m).astype(np.int64)

def window(keys,bins=256,cap=CAP,left=LEFT,max_bins=224):
    """One rank, one row. Two histograms as in the kernel. Returns above, window keys, exhausted."""
    v=np.sort(keys[keys!=NONE].astype(np.int64))[::-1]
    sample=keys[::4]; sample=np.sort(sample[sample!=NONE].astype(np.int64))[::-1]     # every fourth place
    nv=len(v)
    if nv==0: return 0,v,True
    o,t=v,sample
    if v[-1]<0:
        peak=min(max(int(v[0]),~int(v[-1])),0x7e000000)
        anchor=(peak&0x7f800000)+0x800000
        o,t=coarse(v,anchor),coarse(sample,anchor)
    d=o[0]-o
    s1=max(0,int(d[-1]).bit_length()-8)
    b=d>>s1
    cum=4*np.bincount((o[0]-t)>>s1,minlength=256).cumsum()
    b1,b2=int((cum<=min(left,nv-cap)-120).sum()),min(int((cum<min(left+cap,nv)+120).sum()),255)
    b1=min(b1,b2)
    a0=int((b<b1).sum())
    kk=0
    while (b2+1-b1)<<(kk+1)<=max_bins and kk<s1: kk+=1
    sh=s1-kk
    e=(d-(b1<<s1))>>sh
    inside=(b>=b1)&(b<=b2)
    h=np.bincount(e[inside],minlength=bins)
    c=h.cumsum()+a0
    p=min(int((c<=left).sum()),int((nv-c+h>cap).sum()))
    a=int(c[p-1]) if p else a0
    q=int((c<=a+cap).sum()); n=max((int(c[q-1]) if q else a0)-a,0)
    return a,v[a:a+n],a+n==nv

def cut(ws):
    """None if the row must take the full exchange, else the cut."""
    a=sum(w[0] for w in ws); n=sum(len(w[1]) for w in ws)
    if a+n<K: return NONE if all(w[2] for w in ws) else None
    if a>=K: return None
    T=np.sort(np.concatenate([w[1] for w in ws]))[::-1][K-a-1]
    for a,w,ex in ws:
        if a and (len(w)==0 or T>w[0]): return None
        if not ex and (len(w)==0 or T<w[-1]): return None
    return int(T)

def check(rows,name):
    bad=0; ns=[]
    for r in range(rows.shape[1]):
        ws=[window(rows[k,r]) for k in range(R)]
        ns+= [len(w[1]) for w in ws]
        T=cut(ws)
        if T is None: bad+=1; continue
        allk=rows[:,r].ravel()
        assert T==int(np.partition(allk,3*K)[3*K]),(name,r)
    print(f"{name:34s} rows {rows.shape[1]} full exchange {bad} ({100*bad/rows.shape[1]:.2f} %) window keys p1 {np.percentile(ns,1):.0f} median {np.median(ns):.0f}",flush=True)

def monotone(x):
    i=x.astype(np.float32).view(np.int32)
    return np.where(i<0,i^0x7fffffff,i)

def context(rng,n,il,corr,rows,shift=0.,heavy=False):
    """Scores of n tokens with neighbours correlated over corr tokens; every rank keeps its own best 2,048."""
    out=np.full((R,rows,K),NONE,np.int32)
    tok=np.arange(n)
    for r in range(rows):
        x=rng.standard_normal(n)
        if corr>1:
            c=np.convolve(rng.standard_normal(n+corr-1),np.ones(corr)/corr**.5,"valid")
            x=.5*x+.87*c
        if heavy: x=np.exp(x*1.5)
        k=monotone(x+shift)
        for q in range(R):
            m=k[(tok//il)%R==q]
            m=np.sort(m)[::-1][:K]
            out[q,r,:len(m)]=rng.permutation(m)
    return out

if __name__=="__main__":
    sys.path.insert(0,"../xpush")
    rng=np.random.default_rng(1)
    for il in (1,64):
        for n in (1000,5000,20000,60000,200000):
            for corr in (1,16,256,2048):
                check(context(rng,n,il,corr,40),f"il {il} n {n} corr {corr}")
    check(context(rng,60000,1,64,40,shift=9.),"il 1 n 60000 corr 64 all positive")
    check(context(rng,60000,1,64,40,shift=-9.),"il 1 n 60000 corr 64 all negative")
    check(context(rng,60000,1,64,40,heavy=True),"il 1 n 60000 corr 64 long tail")
