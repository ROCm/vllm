"""Pinned R4, IL1, 2560-slot physical pages. No in-place arguments."""
import ctypes as c
from pathlib import Path
from layout import P
from plan import PAGE,M,K,SLOTS
class A(c.Structure):
    _fields_=[(n,P) for n in 'keys ids out req bt counts'.split()]+[
      (n,c.c_int64) for n in 'rank_stride row_stride ids_stride out_stride bt_stride'.split()]+[
      (n,c.c_int) for n in 'rows me ranks margin max_blocks il page page_stride write_tail'.split()]
assert c.sizeof(A)==128 and A.rows.offset==88 and A.write_tail.offset==120

def get():
    ans={}
    for key,filename in [('u','libown_select_remap_v2_lds1.so'),('d','libown_select_remap_v2_lds0.so'),('v','libown_select_remap_lds1.so')]:
        f=c.CDLL(str(Path('libs',filename).resolve()),mode=c.RTLD_LOCAL).launch_own_remap_part
        f.argtypes=[c.POINTER(A),c.c_int,P]
        f.restype=c.c_int
        ans[key]=f
    return ans

def args(s,keys,v,rank):
    assert keys.shape==(4,M,K) and s.ids[v].shape==s.idx.shape==(M,K)
    assert s.req.shape==s.cnt.shape==(M,) and s.bt.shape==(1,32)
    assert rank in range(4) and SLOTS==81920 and PAGE==2560
    tensors=keys,s.ids[v],s.idx,s.req,s.bt,s.cnt
    assert all(t.element_size()==4 and t.is_contiguous() and t.data_ptr()%16==0 for t in tensors)
    return A(*(t.data_ptr() for t in tensors),M*K*4,K*4,K*4,K*4,32,M,rank,4,140,32,1,PAGE,PAGE,1)
