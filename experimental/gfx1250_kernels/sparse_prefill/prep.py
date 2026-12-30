"""The installed kernels before the Q transfer. Shapes of one 7,680-row prefill layer on one of four ranks."""
import importlib.util
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__import__("os").environ["VLLM_SOURCE_ROOT"])  # folder with vllm/ and aiter/
HIP=ROOT/"vllm/vllm/models/kimi_k3/amd/hip_kernels"
M,HEADS,NOPE,ROPE,RANK,K=7680,24,128,64,512,2048
RING=(192,256,4,2)      # c48 trace: hgemm_tdmring_bf16_n4608_k1536_t192x256x128x2_c4x2
# groups of the score push -> tile and groups of the Q GEMM, groups of the up-projection
PARTS={64:((192,256,4,2),192,192),96:((192,256,2,2),160,144),128:((192,256,4,2),128,120),256:(RING,256,256)}
BMM=(32,512,1,7)        # c48 trace: batched_gemm_bf16_tdm_n512_k128_t32x512_w1x4_s7


def module(path,name=None):
    spec=importlib.util.spec_from_file_location(name or "qflow_"+path.stem,path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod


def kernels():
    from aiter.ops.flydsl.gemm_a16w16_tdm import gemm_a16w16_tdm_ring
    from aiter.ops.flydsl.batched_gemm_bf16_tdm import batched_gemm_bf16_tdm
    pack=module(HIP/"q_pack/qpack.py").k3_mla_640_q_pack
    select=module(HIP/"own_select/own_select.py").own_select
    def qgemm(x,w,y):
        assert gemm_a16w16_tdm_ring(x,w,y,None,*RING) is y
    def qpack(y,w_uk_t,nope,out):
        q=y.view(M,HEADS,NOPE+ROPE)
        # As MLAAttention._prepare_mqa_query: (N, B, P) @ (N, P, L) into a token-major result.
        assert batched_gemm_bf16_tdm(q[...,:NOPE].transpose(0,1),w_uk_t,nope.transpose(0,1),*BMM) is not None
        assert pack(nope,q[...,NOPE:],out) is out
    # The same two GEMMs on a part of the compute units.
    import torch
    import flydsl.compiler as fc
    import flydsl.expr as fx
    from aiter.ops.flydsl.batched_gemm_bf16_tdm import _launcher
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled,current_stream_arg
    launch,up=part_launchers(torch.cuda.current_device()),_launcher.lazy(torch.device("cuda",torch.cuda.current_device()),512,128,*BMM,False)
    ptr=lambda t: fc.from_c_void_p(fx.BFloat16,t.data_ptr())
    def part_qgemm(g,x,w,y):
        assert x.shape==(M,1536) and w.shape==(4608,1536) and y.shape==(M,4608)
        assert all(t.is_contiguous() and t.data_ptr()%16==0 for t in (x,w,y))
        _run_compiled(launch[g],ptr(x),ptr(w),ptr(y),M,PARTS[g][1],current_stream_arg(x.device))
    def part_qpack(g,y,w_uk_t,nope,out):
        q=y.view(M,HEADS,NOPE+ROPE)
        assert w_uk_t.shape==(HEADS,NOPE,RANK) and nope.shape==(M,HEADS,RANK) and nope.data_ptr()%128==0
        assert all(t.is_contiguous() and t.data_ptr()%16==0 for t in (y,w_uk_t,nope))
        _run_compiled(up,ptr(y),ptr(w_uk_t),ptr(nope),M,HEADS,PARTS[g][2],*UP_STRIDES,current_stream_arg(y.device))
        assert pack(nope,q[...,NOPE:],out) is out
    return qgemm,qpack,select,part_qgemm,part_qpack


UP_STRIDES=[2*v for v in (4608,192,512,128*512,24*512,512)]      # rows, batches of X, W and Y in bytes


def part_launchers(device):
    ring=module(Path(__file__).resolve().parent/"ring_part.py","aiter.ops.flydsl.kernels.dsa_ring_part")
    return {g:ring.build_gemm_tdm_ring_gfx1250(4608,1536,*tile,False,False,4608,device_id=device,cus=cus)
            for g,(tile,cus,_) in PARTS.items() if g!=256}


def scores(seed,rank,variant):
    """int32 keys of 2,048 candidates per row, some rows short or with many equal scores."""
    rng=np.random.RandomState(seed+7919*(rank+1)+104729*variant)
    keys=rng.standard_normal((M,K)).astype(np.float32)*2+np.float32(9)
    keys=np.maximum(keys,np.float32(.01)).view(np.int32).copy()
    keys[5::97]&=-(1<<20)                                    # many ties at the cut
    keys[11::131,300+100*rank:]=-2**31                       # fewer than 2,048 valid keys on all ranks
    ids=~(np.arange(K,dtype=np.int32)[None]*4+rank+np.arange(M,dtype=np.int32)[:,None]*8)
    return keys,ids


def winners(keys,ids,rank):
    """Rule of own_select.hip, computed with numpy: keys is a list over ranks."""
    all_=np.concatenate(keys,axis=1)
    cut=np.partition(all_,all_.shape[1]-K,axis=1)[:,-K][:,None]
    low=np.int32(-2**31)
    more=(all_>cut).sum(1)
    below=sum(((k==cut).sum(1) for k in keys[:rank]),np.zeros(M,dtype=np.int64))
    quota=np.maximum(0,K-more-below)[:,None]
    own=keys[rank]
    tie=own==cut
    win=(own>cut)|(tie&(np.cumsum(tie,axis=1)<=quota))
    win=np.where(cut==low,own!=low,win)
    return np.where(win,~ids,-1).astype(np.int32)
