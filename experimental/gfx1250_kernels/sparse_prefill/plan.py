"""Host-only construction and validation. The same bytes are regenerated in bench.py before loading the binary."""
import hashlib
import json
import sys
import numpy as np

M, H, K, C, TOTAL_PAGES = 7680, 3840, 2048, 640, 32
SEND_BYTES = H * 3 * 24 * C
PAGE = 2560
SLOTS = TOTAL_PAGES * PAGE
KINDS = ("paged", "edge", "skew", "empty")
assert __debug__ and H * 2 == M and SEND_BYTES == 176947200


def bounds(ip, groups):
    """Absolute rankfix costs. Borders are chosen at the nearest cost or use the uniform fast path."""
    n = len(ip) - 1
    assert n in (M, H) and ip.dtype == np.int32 and ip.flags.c_contiguous
    assert ip[0] == 0 and 0 <= int(ip[-1]) <= n * K and n <= 8192
    lengths = np.diff(ip.astype(np.int64))
    assert lengths.min() >= 0 and lengths.max() <= K and lengths.sum() == ip[-1]
    cost = np.maximum(lengths, 80) + 122
    twice = int(2 * cost.sum())
    uniform = np.arange(groups + 1, dtype=np.int64) * n // groups
    span = np.diff(uniform)
    top = (np.maximum(np.diff(ip[uniform]), 80 * span) + 122 * span).max()
    if 2 * top <= twice // groups + twice // n:
        borders = uniform
    else:
        middle = 2 * cost.cumsum() - cost
        borders = np.searchsorted(middle, np.arange(groups+1, dtype=np.int64) * twice // groups, side="right")
    assert borders[0] == 0 and borders[-1] == n and np.all(np.diff(borders) >= 0)
    assert np.diff(borders).max() <= 8192  # 256 dwords in overflow bitmap
    return [int(np.diff(borders).min()), int(np.diff(borders).max())]


def validate(idx, ips):
    assert idx.shape == (M, K) and idx.dtype == np.int32 and idx.flags.c_contiguous
    lengths = np.diff(ips[0])
    assert np.array_equal(np.concatenate([np.diff(x) for x in ips[1:]]), lengths)
    for a in range(0, M, 128):
        vals = idx[a:a+128]
        valid = np.arange(K) < lengths[a:a+128,None]
        assert np.all((vals[valid] >= 0) & (vals[valid] < SLOTS))
        assert np.all(vals[~valid] == -1)
    return [bounds(ips[0], 256), bounds(ips[1], 192), bounds(ips[1], 160), bounds(ips[1], 256), bounds(ips[2], 256)]


def table(seed,rank):
    return np.random.RandomState(seed%10000+1301*rank).permutation(TOTAL_PAGES).astype(np.int32).reshape(1,-1)


def quotas(kind,seed,v):
    row=np.arange(M,dtype=np.int32)
    j=(row+v)%4
    rng=np.random.RandomState(seed%10000+v*100003)
    counts=rng.multinomial(K,[.25]*4,size=M).astype(np.int32)
    if kind=="paged" and seed>=10000:
        # Same ID scatter and background counts at every severity. For a
        # nested subset, one rank per row wins 896 keys and the others 384.
        # Rotate over ranks so each full group of 4 still owns 2048 keys.
        p=seed//10000
        assert 1<=p<=99
        howmany=(M//4)*p//100
        rg=np.random.RandomState(seed%10000+7919*v)
        subset=rg.permutation(M//4)[:howmany]
        pick=(subset[:,None]*4+np.arange(4)).reshape(-1)
        counts[pick]=384
        if p in (7,32,80):
            # One shard is consistently heavier, rotated by seed across processes.
            heavy=(seed%10000)%4
            counts[pick,heavy]=896
            assert (counts[pick].sum(0)==len(pick)*np.where(np.arange(4)==heavy,896,384)).all()
        else:
            counts[pick,j[pick]]=896
            assert (counts[pick].sum(0)==howmany*2048).all()
    if kind=="skew":
        counts[:]=0
        counts[row,j]=K
    elif kind=="edge":
        counts[0::5]=np.array([0,1,31,2016])
        counts[1::5]=np.array([32,33,48,1935])
        counts[2::5]=np.array([2048,0,0,0])
        counts[3::5]=0
    elif kind=="empty":
        counts[:]=0
    assert np.all((counts>=0)&(counts<=K))
    assert np.isin(counts.sum(1),[0,K]).all()
    return counts


def fixture(kind,seed,rank,v,device_data=False):
    # Synthetic long prompt. One rank owns every fourth position and 32 shuffled physical pages.
    assert kind in KINDS and 0<=seed<=999999 and rank in range(4) and v in range(4)
    q=quotas(kind,seed,v)
    bt=table(seed,rank)
    assert np.array_equal(np.sort(bt[0]),np.arange(32))
    row=np.arange(M,dtype=np.int32)[:,None]
    col=np.arange(K,dtype=np.int32)[None,:]
    n=q[:,rank].copy()
    rng=np.random.RandomState(seed%10000+31*rank+v*7919)
    # Odd strides give distinct IDs mod 65536 and a permutation mod 2048.
    start=rng.randint(65536,size=(M,1),dtype=np.int32)
    skip=rng.randint(32768,size=(M,1),dtype=np.int32)*2+1
    local=((col*skip+start)&65535)+12288+row//4
    assert local.min()>=0 and local.max()<SLOTS
    ids=~(local*4+rank)
    assert ((~ids)%4==rank).all() and ((~ids)<(77824*4+row+4)).all()
    shift=rng.randint(2048,size=(M,1),dtype=np.int32)
    order=((col*997+shift)&2047)
    take=order<n[:,None]
    assert np.array_equal(take.sum(1),n)
    winning=np.where(take,~ids,-1).astype(np.int32)
    idx=np.full((M,K),-1,dtype=np.int32)
    tok=winning[take]//4
    block,within=divmod(tok,PAGE)
    assert ((0<=block)&(block<bt.shape[1])).all()
    idx[col<n[:,None]]=bt[0,block]*PAGE+within
    ips=[np.r_[np.int32(0),np.cumsum(a,dtype=np.int32)] for a in (n,n[:H],n[H:])]
    spans=validate(idx,ips)
    if device_data:
        # Positive FP32 keys are ordered by their signed integer representation.
        keys=((rng.randint(1<<23,size=(M,K),dtype=np.int32))|np.int32(0x3f800000))
        keys[take]+=1<<23
        keys[q.sum(1)==0]=np.int32(-2147483648)
        assert np.array_equal(keys>=np.int32(0x40000000),take)
        return keys,ids,winning,idx,ips,n
    return dict(nnz=int(ips[0][-1]),spans=spans,
        sha256=[hashlib.sha256(z).hexdigest() for z in (ids,winning,bt,idx,*ips,n)])


def make(kind,seed,rank,il,n=2):
    assert il==1 and n in (2,4)
    variants=[fixture(kind,seed,rank,v) for v in range(n)]
    return dict(rows=M,k=K,half=H,il=il,rank=rank,kind=kind,seed=seed,slots=SLOTS,page=PAGE,
                nnz=variants[0]["nnz"],variants=variants)
