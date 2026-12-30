"""Synthetic BF16 Gaussian -> E4M3FN with duplicated per-64 UE8M0, padding 0. CPU only."""
import numpy as np


def gaussian_tables(seed):
    # 65536 deterministic Gaussian draws rounded to BF16, selected independently.
    # Precompute 12 possible scale conversions for all draws to keep fixture generation cheap.
    raw = np.random.RandomState(seed).standard_normal(65536).astype(np.float32).view(np.uint32)
    bf = ((raw + 0x7fff + ((raw >> 16) & 1)) >> 16).astype(np.uint16)
    mag = bf & 0x7fff
    sign = ((bf >> 8) & 128).astype(np.uint8)
    absolute = (mag.astype(np.uint32) << 16).view(np.float32)
    i = np.arange(127)
    levels = np.where(i < 8, i/512., (1+(i%8)/8.)*np.exp2(i//8-7)).astype(np.float32)
    assert levels[-1] == 448 and levels[56] == 1.
    lut = np.empty((12, 65536), dtype=np.uint8)
    for e in range(114,126):
        scaled = np.minimum(448., absolute * np.float32(2.**(127-e)))
        hi = np.maximum(1,np.searchsorted(levels, scaled))
        lo = hi - 1
        a, b = scaled - levels[lo], levels[hi] - scaled
        code = np.where((a < b) | ((a == b) & ((lo&1)==0)), lo, hi)
        lut[e-114] = code.astype(np.uint8) | sign
    # q_pack/qpack.hip scale_of uses exponent rounded up when mantissa >= 1.75.
    exponent = ((mag + 32) >> 7).astype(np.int16) - 8
    return exponent, lut


def records(n, seed, replay, kv):
    assert 0 < n <= 7680*96
    out = np.zeros((n,640), dtype=np.uint8)
    if replay:
        out[:,576:594] = 127
        out[-1 if kv else 0:,:576] = 56  # one matching key at the last valid slot
        return out
    rng = np.random.RandomState(seed)
    exp, lut = gaussian_tables(seed+1024)
    for i in range(0,n,4096):
        dst = out[i:i+4096]
        picks = rng.randint(0,65536,size=(len(dst),9,64),dtype=np.uint16)
        e = exp[picks].max(axis=2)
        assert e.min() >= 114 and e.max() < 126
        dst[:,:576] = lut[e[:,:,None]-114, picks].reshape(-1,576)
        dst[:,576:594] = e.repeat(2,axis=1)
        assert np.all((dst[:,:576] & 127) <= 126)
    return out


if __name__ == '__main__':
    a = records(12288,1228,False,False)
    assert (a[:,576:594:2] == a[:,577:594:2]).all() and not a[:,594:].any()
    assert (records(6,12,True,False)[:,:576] == 56).all()
    b=records(6,12,True,True)
    assert (b[-1,:576] == 56).all() and not b[:-1,:576].any()
    print('CPU shapes and finite E4M3 data checked', a.shape)
