"""Sparse attention prefill block: the Q preparation, the score/window exchange, fused selection+remap, and attention on two streams (three for wa160_ovl)."""
import argparse
from ctypes import byref
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
from types import SimpleNamespace

import meet
from chain import ARMS, BARRIERS, site
import prep
from layout import Args, P, M, H, C, K, SLOT, PAYLOAD, OFFSETS, GUARD, GUARDS, SIZE, routes, whole, separate, get_kernels, score_kernel, score_routes, OWN_CU, SCORE_SIZE, SCORES, WINDOW_SIZE, Decide, RestRemap, window_routes, window_kernels
from packed import records
from plan import SLOTS, PAGE, TOTAL_PAGES, make, validate, fixture, table

# Also retain allocations on exceptional exits while Meet propagates an error.
KEEP=[]


def remap_cpu(req_cpu, bt_cpu, tok_cpu, rank):
    import numpy as np
    assert req_cpu.shape==(M,) and bt_cpu.shape==(1,TOTAL_PAGES) and tok_cpu.shape==(M,K)
    assert (req_cpu>=0).all() and (req_cpu<bt_cpu.shape[0]).all()
    idx=np.full((M,K),-1,dtype=np.int32)
    cnt=np.zeros(M,dtype=np.int32)
    for r in range(M):
        row=tok_cpu[r]
        v=row[(row>=0)&((row&3)==rank)]
        loc=v>>2
        bid,inb=np.divmod(loc,PAGE)
        assert (bid<bt_cpu.shape[1]).all(),f"row {r} block_id OOB: max={bid.max() if bid.size else -1}"
        mapped=bt_cpu[req_cpu[r],bid]*PAGE+inb
        cnt[r]=len(mapped)
        idx[r,:len(mapped)]=mapped
    ips=[np.r_[np.int32(0),np.cumsum(x,dtype=np.int32)] for x in (cnt,cnt[:H],cnt[H:])]
    validate(idx,ips)
    return idx,ips,cnt


def run(rank,a,box):
    import numpy as np
    import torch
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm
    plans=json.loads(Path(a.plan).read_text())
    cfg=plans[rank]
    assert cfg["rank"]==rank and len(plans)==4
    seed=cfg["seed"]
    nvariants=4 if a.stage=="race" else 2
    meta=make(cfg["kind"],seed,rank,cfg["il"],nvariants)
    assert meta==cfg
    assert torch.cuda.device_count()==4
    dev=torch.device("cuda",rank)
    torch.cuda.set_device(dev)
    dist.init_process_group("nccl",init_method=f"file://{a.store}",world_size=4,rank=rank,
                            device_id=dev,timeout=datetime.timedelta(seconds=60))
    m=box[0]=meet.Meet(4,rank)
    sync=lambda: torch.cuda.synchronize(dev)
    say=lambda *x:print(*x,flush=True) if rank==0 else None
    assert m((rank,dist.get_rank(),torch.cuda.current_device()))==[(i,i,i) for i in range(4)]
    assert len(set(m((a.stage,seed,cfg["il"],cfg["kind"],a.rounds))))==1
    s=SimpleNamespace()
    KEEP.append(s)
    s.ref,push,mix=get_kernels()
    s.mix,=mix.values()
    s.rank=rank
    f_gemm,f_pack,f_select,part_gemm,part_pack=prep.kernels()
    f_scores,f_q=score_kernel()
    f_window,f_decide,f_rest=window_kernels()
    s.main=torch.cuda.Stream(dev)                # the server runs the model on an own stream too
    torch.cuda.set_stream(s.main)
    s.side=torch.cuda.Stream(dev,priority=-1)    # high: the push gets free CUs before the selection
    s.aux=torch.cuda.Stream(dev)                 # default priority: window starts after qgemm(128) on main claims 128 CUs
    s.stream=P(s.main.cuda_stream)
    assert len({s.main.cuda_stream,s.side.cuda_stream,s.aux.cuda_stream})==3
    s.second=lambda: torch.cuda.stream(s.side)
    s.third=lambda: torch.cuda.stream(s.aux)
    s.events=[]                              # every event kept until the device sync and rank meet
    def mark():
        e=torch.cuda.Event()
        e.record(torch.cuda.current_stream(dev))
        s.events.append(e)
        return e
    s.mark=mark
    s.after=lambda e: torch.cuda.current_stream(dev).wait_event(e)
    def send(part):
        if push(byref(part),P(torch.cuda.current_stream(dev).cuda_stream)): raise RuntimeError("push launch failed")
    s.send=send

    # A fresh allocation on every process. Never reuse exchange or collective workspaces.
    s.buf=symm.empty((SIZE//4,),dtype=torch.int32,device=dev)
    assert s.buf.is_contiguous() and s.buf.storage_offset()==0 and s.buf.numel()*4==SIZE
    sync()
    m()
    s.handle=symm.rendezvous(s.buf,dist.group.WORLD.group_name)
    addresses=tuple(s.handle.buffer_ptrs)
    assert len(addresses)==4 and addresses[rank]==s.buf.data_ptr()
    s.raw=s.buf.view(torch.uint8)
    s.sbuf=symm.empty((SCORE_SIZE//4,),dtype=torch.int32,device=dev)
    assert s.sbuf.is_contiguous() and s.sbuf.storage_offset()==0 and s.sbuf.numel()*4==SCORE_SIZE
    sync()
    m()
    s.shandle=symm.rendezvous(s.sbuf,dist.group.WORLD.group_name)
    saddresses=tuple(s.shandle.buffer_ptrs)
    assert len(saddresses)==4 and saddresses[rank]==s.sbuf.data_ptr()
    s.shared=s.sbuf[GUARD//4:-GUARD//4].view(4,M,K)
    s.wbuf=symm.empty((WINDOW_SIZE//4,),dtype=torch.int32,device=dev)
    assert s.wbuf.is_contiguous() and s.wbuf.storage_offset()==0 and s.wbuf.numel()*4==WINDOW_SIZE
    sync()
    m()
    s.whandle=symm.rendezvous(s.wbuf,dist.group.WORLD.group_name)
    waddresses=tuple(s.whandle.buffer_ptrs)
    assert len(waddresses)==4 and waddresses[rank]==s.wbuf.data_ptr()
    s.windows=s.wbuf[GUARD//4:-GUARD//4].view(4,M,256)
    s.todo=torch.full((M+3,),77,dtype=torch.int32,device=dev)       # guard, count, rows, guard
    views=[s.raw[o:o+PAYLOAD].view(4,H,24,C) for o in OFFSETS]
    assert all(v.data_ptr()==s.raw.data_ptr()+o and v.is_contiguous() for v,o in zip(views,OFFSETS))
    def barrier():
        s.handle.barrier(channel=0,timeout_ms=15000)
        s.calls+=1
    s.barrier=barrier
    s.calls=0
    sync()
    m()

    def upload(x):
        return torch.from_numpy(x).to(device=dev,non_blocking=False)
    from remap import apply
    req_cpu=np.zeros(M,dtype=np.int32)
    bt_cpu=table(seed,rank)
    assert bt_cpu.shape==(1,TOTAL_PAGES) and np.array_equal(np.sort(bt_cpu[0]),np.arange(TOTAL_PAGES))
    assert (req_cpu>=0).all() and (req_cpu<bt_cpu.shape[0]).all()
    s.req=torch.zeros(M,dtype=torch.int32,device=dev)
    s.bt=upload(bt_cpu)
    s.borders=[]
    def guarded_int(n):
        b=torch.full((n+2048,),-77,device=dev,dtype=torch.int32)
        s.borders.append(b)
        return b[1024:-1024]
    s.idx=guarded_int(M*K).view(M,K)
    s.cnt=guarded_int(M)
    pointer=guarded_int(M+1)
    s.ip=[pointer,pointer[:H+1],guarded_int(H+1)]
    def verify_masks():
        assert (s.req==0).all().item()
        assert torch.equal(s.bt.cpu(),torch.from_numpy(bt_cpu))
        assert all((b[:1024]==-77).all() and (b[-1024:]==-77).all() for b in s.borders)
    verify_masks()
    assert cfg["kind"]!="replay"
    # Distinct hidden states per rank and site. The packed Q of every site has its own buffer.
    BF=torch.bfloat16
    gen=torch.Generator(device=dev)
    gen.manual_seed(seed%10000+31*rank)
    def normal(*shape,std=1.): return torch.empty(shape,dtype=BF,device=dev).normal_(0.,std,generator=gen)
    s.x=[normal(M,1536) for _ in range(nvariants)]
    s.wq=normal(4608,1536,std=1536**-.5)
    s.wuk=normal(24,128,512,std=128**-.5)
    s.y=torch.empty((M,4608),dtype=BF,device=dev)
    s.nope=torch.empty((M,24,512),dtype=BF,device=dev)
    s.inputs=[torch.empty((M,24,C),dtype=torch.uint8,device=dev) for _ in range(nvariants)]
    s.keys,s.ids,s.want,s.expect=[],[],[],[]
    for v in range(nvariants):
        # Match the input plan on all kinds, including long-context paged.
        keys_np,ids_np,winning,idx_np,ips_np,cnt_np=fixture(cfg["kind"],seed,rank,v,True)
        assert cfg["variants"][v]["sha256"]==[hashlib.sha256(z).hexdigest() for z in (ids_np,winning,bt_cpu,idx_np,*ips_np,cnt_np)]
        s.keys.append(upload(keys_np))
        s.ids.append(upload(ids_np))
        s.want.append(upload(winning))
        s.expect.append([upload(t) for t in (idx_np,*ips_np,cnt_np)])
        del keys_np,ids_np,winning,idx_np,ips_np,cnt_np
    s.allkeys=torch.empty((4,M,K),dtype=torch.int32,device=dev)
    s.sel=guarded_int(M*K).view(M,K)
    def prefix(split):
        s.ip[0][:1].zero_()
        torch.cumsum(s.cnt,dim=0,out=s.ip[0][1:])
        if split:
            torch.sub(s.ip[0][H:],s.ip[0][H:H+1],out=s.ip[2])
    def remap(v,split,isolated):
        # A deliberately missing score fence must not control addresses.
        apply(s.req,s.bt,s.want[v] if isolated else s.sel,s.idx,s.cnt,rank)
        prefix(split)
    def mapping(v,split):
        want=s.expect[v]
        live=[s.idx,*s.ip,s.cnt]
        return all(torch.equal(g,w) for i,(g,w) in enumerate(zip(live,want,strict=True)) if i!=3 or split)
    s.remap=remap
    s.prefix=prefix
    s.qgemm=lambda g,v: f_gemm(s.x[v],s.wq,s.y) if g==256 else part_gemm(g,s.x[v],s.wq,s.y)
    s.qpack=lambda g,v: f_pack(s.y,s.wuk,s.nope,s.inputs[v]) if g==256 else part_pack(g,s.y,s.wuk,s.nope,s.inputs[v])
    s.scores=lambda v: dist.all_gather_into_tensor(s.allkeys.view(4*M,K),s.keys[v])
    s.select=lambda v,keys: f_select(keys,s.ids[v],s.sel,rank)
    s.score_sends=[score_routes(saddresses,rank,s.sbuf.data_ptr(),k.data_ptr()) for k in s.keys]
    def send_part(part,g):
        if f_q(byref(part),g,OWN_CU,P(torch.cuda.current_stream(dev).cuda_stream)): raise RuntimeError("Q push failed")
    s.send_part=send_part
    def push_scores(g,v,own):
        if f_scores(byref(s.score_sends[v]),g,OWN_CU if own else 0,P(torch.cuda.current_stream(dev).cuda_stream)): raise RuntimeError("score push failed")
    s.push_scores=push_scores
    def launched(f,*args):
        if f(*args,P(torch.cuda.current_stream(dev).cuda_stream)): raise RuntimeError(f"{f.__name__} failed")
    todo=s.todo[1:].data_ptr()
    s.wargs=[window_routes(waddresses,rank,s.wbuf.data_ptr(),k.data_ptr(),todo) for k in s.keys]
    s.dargs=[Decide(s.windows.data_ptr(),k.data_ptr(),i.data_ptr(),s.idx.data_ptr(),todo,q.slot,
                    s.req.data_ptr(),s.bt.data_ptr(),s.cnt.data_ptr(),TOTAL_PAGES,M,rank,TOTAL_PAGES,PAGE)
             for k,i,q in zip(s.keys,s.ids,s.score_sends)]
    s.last=[RestRemap(s.shared.data_ptr(),i.data_ptr(),s.idx.data_ptr(),
                      s.req.data_ptr(),s.bt.data_ptr(),s.cnt.data_ptr(),
                      SCORES,4*K,4*K,4*K,TOTAL_PAGES,M,rank,4,0,TOTAL_PAGES,1,PAGE,PAGE,1)
            for i in s.ids]
    s.window=lambda v,g,cu: launched(f_window,byref(s.wargs[v]),g,cu)
    s.decide=lambda v,g,cu: launched(f_decide,byref(s.dargs[v]),g,cu)
    s.rest=lambda v,groups: launched(f_rest,byref(s.last[v]),P(todo),groups)
    # The reference Q of this rank: the same kernels alone on one stream.
    hashes=[]
    for v in range(nvariants):
        s.qgemm(256,v)
        s.qpack(256,v)
        sync()
        hashes.append(hashlib.sha256(memoryview(s.inputs[v].cpu().numpy())).hexdigest())
        scale=s.inputs[v][...,576:594]
        assert (s.inputs[v][...,594:]==0).all() and scale.min()>90 and scale.max()<150
    assert len(set(hashes))==nvariants
    expected_q=m(hashes)
    s.kv=upload(records(SLOTS,seed%10000+151+rank,False,True)).view(SLOTS//PAGE,PAGE,C)
    s.sends=[routes(addresses,rank,s.raw.data_ptr(),(x.data_ptr(),x[H:].data_ptr())) for x in s.inputs]
    s.full_sends=[whole(addresses,rank,s.raw.data_ptr(),(x.data_ptr(),x[H:].data_ptr())) for x in s.inputs]
    # Distinct private buffers and end guards for the full gather, attention and LSE.
    s.original=torch.empty(2*PAYLOAD+2*GUARD,dtype=torch.uint8,device=dev)
    s.q=s.original[GUARD:-GUARD].view(4,M,24,C)
    s.outer=torch.empty((M+4,96,512),dtype=torch.bfloat16,device=dev)
    s.stats=torch.empty((M+4,96),dtype=torch.float32,device=dev)
    s.out,s.lse=s.outer[2:-2],s.stats[2:-2]
    s.scrub=torch.ones(1<<29,dtype=torch.uint8,device=dev)
    s.temp=torch.empty_like(s.scrub)
    s.temp2=torch.empty_like(s.scrub)
    s.busy=lambda:s.temp.copy_(s.scrub)
    s.busy2=lambda:[s.temp2.copy_(s.scrub) for _ in range(6)]
    roots=(*s.borders,s.req,s.bt,s.kv,*s.inputs,s.original,s.outer,s.stats,s.scrub,s.temp,s.temp2,
           *s.x,s.wq,s.wuk,s.y,s.nope,*s.keys,*s.ids,*s.want,s.allkeys,s.todo,*(t for values in s.expect for t in values))
    assert all(t.device==dev and t.is_contiguous() and t.storage_offset()==0 for t in roots)
    separate([(p,SIZE) for p in addresses]+[(p,SCORE_SIZE) for p in saddresses]+[(p,WINDOW_SIZE) for p in waddresses]+[(t.data_ptr(),t.numel()*t.element_size()) for t in roots])
    assert all(x.dtype==torch.uint8 and x.shape==(M,24,C) and x.numel()==2*SLOT for x in s.inputs)
    assert s.kv.dtype==torch.uint8 and s.kv.shape==(TOTAL_PAGES,PAGE,C) and s.kv.stride()==(PAGE*C,C,1)
    def arguments(query,begin,n,offset):
        assert query.dtype==torch.uint8 and query.shape==(4,n,24,C)
        assert n in (M,H) and 0<=begin<=M-n and len(s.ip[offset])==n+1
        tensors=(query,s.kv,s.idx[begin:begin+n],s.ip[offset],s.out[begin:begin+n],s.lse[begin:begin+n])
        assert all(t.is_contiguous() and t.data_ptr()%16==0 for t in tensors)
        assert tensors[2].numel()==n*K and tensors[4].numel()==n*96*512 and tensors[5].numel()==n*96
        return Args(*(t.data_ptr() for t in tensors),n,SLOTS,0,PAGE,SLOTS,(1/24)*math.log2(math.e))
    import osr
    fused=osr.get()
    # Resolve all pointers on the host before timing. Only the main stream calls combined.
    osargs=[osr.args(s,s.shared,v,rank) for v in range(nvariants)]
    local_args=[osr.args(s,s.allkeys,v,rank) for v in range(nvariants)]
    def combined(v,arm,local=False):
        assert arm=="v160"
        arg=local_args[v] if local else osargs[v]
        if fused[arm[0]](byref(arg),M,s.stream): raise RuntimeError("fused selector failed")
        prefix(True)
    s.combined=combined
    # Verify actual selection + remap + prefix against CPU ground truth before the first attention call.
    for v in range(nvariants):
        s.scores(v)
        s.select(v,s.allkeys)
        remap(v,True,False)
        ok=torch.equal(s.sel,s.want[v]) and mapping(v,True)
        if not all(m(bool(ok))): raise ValueError("selector or physical mapping failed preflight")
        verify_masks()
        for t in (s.idx,s.cnt,s.ip[0],s.ip[2]): t.fill_(-9)
        s.combined(v,"v160",True)
        if not all(m(bool(mapping(v,True)))): raise ValueError("v160 failed preflight")
        verify_masks()
    s.full,s.front,s.back=arguments(s.q,0,M,0),arguments(views[0],0,H,1),arguments(views[1],H,H,2)
    s.view=s.raw[GUARD:GUARD+2*PAYLOAD].view(4,M,24,C)
    s.one=arguments(s.view,0,M,0)
    assert s.back.idx-s.front.idx==H*K*4 and s.back.out-s.front.out==H*96*1024 and s.back.lse-s.front.lse==H*96*4
    assert s.back.q-s.front.q==PAYLOAD+GUARD
    def gather(variant):
        dist.all_gather_into_tensor(s.q.view(torch.int64).view(-1),s.inputs[variant].view(torch.int64).view(-1))
    s.gather=gather
    sync()
    assert all(m(True))
    say("PLAN",json.dumps(plans))

    # With s.trace set, every step gets a start and an end event on the stream it is launched on.
    s.trace=None
    def traced(name):
        call=getattr(s,name)
        def f(*args):
            if s.trace is None: return call(*args)
            start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record(torch.cuda.current_stream(dev))
            out=call(*args)
            end.record(torch.cuda.current_stream(dev))
            cur=torch.cuda.current_stream(dev)
            s.trace.append((name,"side" if cur==s.side else ("aux" if cur==s.aux else "main"),start,end))
            return out
        setattr(s,name,f)
    for name in ("qgemm","qpack","scores","push_scores","window","decide","rest","select","combined","remap","prefix","send","send_part","gather","barrier","ref","mix"): traced(name)

    def checked(ok,what):
        answers=m(bool(ok))
        if not all(answers): raise ValueError(f"{what} mismatch on ranks {[i for i,x in enumerate(answers) if not x]}")
    def guards(arm):
        if not all((b[:1024]==-77).all().item() and (b[-1024:]==-77).all().item() for b in s.borders): return False
        edges=GUARDS
        return all((v==n).all().item() for v,n in [
            *[(s.raw[l:h],0xBC) for l,h in edges],
            (s.sbuf[:GUARD//4],9),(s.sbuf[-GUARD//4:],9),(s.wbuf[:GUARD//4],9),(s.wbuf[-GUARD//4:],9),(s.todo[:1],77),(s.todo[-1:],77),
            (s.original[:GUARD],0xD3),(s.original[-GUARD:],0xD3),
            (s.outer[:2],7.),(s.outer[-2:],7.),(s.stats[:2],7.),(s.stats[-2:],7.)])
    def poison():
        sync()
        m()                                  # all previous GPU work, including remote writes, completed
        s.raw.fill_(0xBC)
        s.original.fill_(0xD3)
        s.outer.fill_(7.)
        s.stats.fill_(7.)
        s.out.fill_(math.nan)
        s.lse.fill_(math.nan)
        for t in (s.y,s.nope): t.fill_(math.nan)
        for t in s.inputs: t.fill_(0xBC)
        s.allkeys.fill_(5)
        s.sbuf.fill_(9)
        s.wbuf.fill_(9)
        s.todo.fill_(77)
        s.sel.fill_(-7)
        for t in (s.idx,s.ip[0],s.ip[2],s.cnt): t.fill_(-9)
        sync()
        m()                                  # all poison fills completed before the first writer
    def exact(x,y):
        return torch.equal(x.view(torch.uint8),y.view(torch.uint8))
    def result(arm):
        qa,qb=(s.q[:,:H],s.q[:,H:]) if arm in ("full","control") else views
        return qa,qb,s.out,s.lse,s.idx,s.cnt,s.ip[0],s.ip[2],s.sel
    def keys_ok(arm,v):
        """The pushed scores are the gathered ones. With windows: exactly those of the listed rows, and the list is the same on all ranks.
        Every rank must call this: the ranks meet in here."""
        if arm[0]!="w": return torch.equal(s.shared,gold_keys[v]) if arm in ("x160","v160") else (s.sbuf==9).all().item()
        n=int(s.todo[1])
        good=0<=n<=M
        n=n if good else 0
        rows=s.todo[2:2+n].long().sort().values
        assert (rows >= 0).all() and (rows < M).all()
        listed=torch.zeros(M,dtype=torch.bool,device=dev)
        listed[rows.clamp(0,M-1)]=True
        s.listed=n
        alike=len(set(m(tuple(rows.tolist()))))==1
        return (good and alike and int(listed.sum())==n and torch.equal(s.shared[:,listed],gold_keys[v][:,listed])
                and (s.shared[:,~listed]==9).all().item() and (s.todo[2+n:]==77).all().item())
    def snapshot(arm):
        return tuple(t.clone() for t in result(arm))
    def same(left,right,arm=None):
        if arm is None:
            return all(exact(x,y) for x,y in zip(left,right,strict=True))
        assert len(left)==len(right)==9
        if arm[0] in "wv":
            # Fused wa160 never materializes s.sel; compare Q halves, out, lse, idx (incl. -1 tail), cnt, ip[0].
            left,right=left[:-2],right[:-2]
        else:
            left,right=(*left[:-2],left[-1]),(*right[:-2],right[-1])
        return all(exact(x,y) for x,y in zip(left,right,strict=True))
    def reference(v):
        poison()
        site(s,"full",v)
        sync()
        # Verify independently against sender CPU hashes and the same ownership masks.
        got=[hashlib.sha256(memoryview(row.cpu().numpy())).hexdigest() for row in s.q]
        zero=s.ip[0].diff()==0
        ok=(got==[x[v] for x in expected_q] and guards("full") and mapping(v,False) and torch.equal(s.sel,s.want[v]) and torch.isfinite(s.out).all().item()
            and torch.equal(torch.isneginf(s.lse),zero[:,None].expand(-1,96))
            and (zero[:,None]|torch.isfinite(s.lse)).all().item())
        checked(ok,"RCCL Q bytes / selection / reference")
        old=snapshot("full")
        sync()
        m()
        return old
    gold,gold_keys=[],[]
    for i in range(nvariants):
        gold.append(reference(i))
        gold_keys.append(s.allkeys.clone())
    def bits(phase):
        verify_masks()
        for arm in ARMS:
            for v,want in enumerate(gold):
                poison()
                count=s.calls
                site(s,arm,v)
                sync()
                via_rccl=arm in ("full","control")
                untouched=(s.raw==0xBC).all().item() if via_rccl else (s.original==0xD3).all().item()
                if arm[0] in "wv": untouched=untouched and bool((s.sel==-7).all())
                keys=keys_ok(arm,v)
                ok=(s.calls-count==BARRIERS[arm] and same(result(arm),want,arm) and mapping(v,not via_rccl)
                    and guards(arm) and untouched and keys)
                checked(ok,f"{arm} variant {v}")
                say("EXACT",phase,arm,v,"Q out LSE selection guards")
                if arm[0]=="w": say("LISTED",phase,arm,v,s.listed,"of",M,"rows with the full exchange")
        verify_masks()
    def race():
        for arm in ARMS[2:]:
            for shift in range(4):
                poison()
                count=s.calls
                snapshots=[]
                for i in range(4):
                    site(s,arm,i,(rank+i+shift)%4)
                    snapshots.append(snapshot(arm))    # still on the same stream, before next pre-barrier
                sync()
                ok=(s.calls-count==4*BARRIERS[arm] and guards(arm)
                    and all(same(x,y,arm) and exact(x[7],s.expect[i][3]) for i,(x,y) in enumerate(zip(snapshots,gold,strict=True))))
                checked(ok,f"race {arm} shift {shift}")
                say("RACE",arm,shift,"all four sites exact")
                del snapshots
    def plant():
        """A missing wait must be seen by the check: for the Q push on every rank, for the scores/windows on ranks 1 to 3 (rank 0 pushes late)."""
        for arm in ARMS[2:]:
            if arm=="v160":continue # v160 uses exactly the x160 peer sends, the planted scores must never feed the fused mapper
            for v in range(2):
                poison()
                site(s,arm,v,plant="sent")
                sync()
                m()
                sel_ok=torch.equal(s.sel,s.want[v]) if arm=="x160" else bool((s.sel==-7).all())
                checked(guards(arm) and not same(result(arm)[2:4],gold[v][2:4]) and mapping(v,True) and sel_ok,f"plant sent {arm} not caught")
                poison()
                site(s,arm,v,plant="scores")
                sync()
                m()
                if arm=="x160":
                    wrong=m(not torch.equal(s.sel,s.want[v]))
                    checked(guards(arm) and keys_ok(arm,v) and mapping(v,True) and any(wrong[1:]) and not wrong[0],f"plant scores {arm} not caught")
                else:
                    wrong=m(not mapping(v,True))
                    checked(guards(arm) and any(wrong[1:]) and bool((s.sel==-7).all()),f"plant scores {arm} not caught")
                if arm[0]=="w":
                    poison()
                    site(s,arm,v,plant="rest")
                    sync()
                    m()
                    wrong=m(not mapping(v,True))
                    keys=keys_ok(arm,v)
                    checked(guards(arm) and keys and any(wrong[1:]) and not wrong[0] and bool((s.sel==-7).all()),f"plant rest {arm} not caught")
                say("PLANT",arm,v,"caught")
    def timeline():
        for arm in ARMS:
            for i in range(3):                        # the last of three sites is printed
                sync()
                m()
                s.trace=[]
                zero=torch.cuda.Event(enable_timing=True)
                for _ in range(4): s.busy()
                zero.record(s.main)
                site(s,arm,i%2)
                sync()
                rows,s.trace=s.trace,None
            at=lambda e: round(zero.elapsed_time(e)*1000,1)
            rows=[(n,w,at(x),at(y)) for n,w,x,y in rows]
            for k,row in enumerate(m(rows)): say("LINE",json.dumps([arm,k,row]))
    def timed():
        from bundle import Panel,BUNDLES,N_BLOCKS
        assert all(v[1] in ARMS for v in BUNDLES.values())
        panel=Panel(s,rank,seed)
        sync()
        m()
        say("PANEL",json.dumps(BUNDLES))
        rng=random.Random(seed)
        s.qgemm=panel.project_q
        for rep in range(-2,a.rounds):
            order=list(BUNDLES)
            rng.shuffle(order)
            assert all(row==order for row in m(order))
            for label in order:
                arm=BUNDLES[label][1]
                sync()
                m()
                s.events.clear()  # prior device sync and four-rank meet have retired all uses
                # Passive timestamps on main. No added stream waits or host waits.
                marks=[torch.cuda.Event(enable_timing=True) for _ in range(N_BLOCKS+1)]
                start,end=marks[0],marks[-1]
                # The previous layout may have legitimately used the next guard.
                # All ranks have completed it at the meet above. Rearm before timing.
                for lo,hi in (*GUARDS,(GUARD+2*PAYLOAD,SIZE)):
                    s.raw[lo:hi].fill_(0xBC)
                panel.reset()
                for _ in range(a.lead): s.busy()
                count=s.calls
                start.record()
                host=time.perf_counter()
                for i in range(N_BLOCKS):
                    panel.step(label,i,site)
                    marks[i+1].record()
                host=(time.perf_counter()-host)*1e6/N_BLOCKS
                ahead=not start.query()               # every call was launched before the GPU began with the first site
                end.synchronize()
                us=start.elapsed_time(end)*1000./N_BLOCKS
                blocks=[marks[j].elapsed_time(marks[j+1])*1000. for j in range(N_BLOCKS)]
                samples=m((us,blocks))
                times=[t[0] for t in samples]
                ip2_ok=True if arm in ("full","control") else exact(s.ip[2],s.expect[(N_BLOCKS-1)%2][3])
                ok=(all(0<t<1e6 for t in times) and s.calls-count==N_BLOCKS*BARRIERS[arm]
                    and guards(arm) and same(result(arm),gold[(N_BLOCKS-1)%2],arm) and ip2_ok)
                checked(ok and panel.check(),f"all 30 GEMMs and DSA {label} rep {rep}")
                hosts=m((host,ahead))
                if rep>=0:
                    say("RAW",json.dumps([rep,label,times]))
                    say("BLOCKS",json.dumps([rep,label,a.lead,[t[1] for t in samples]]))
                    say("HOST",json.dumps([rep,label,[round(x) for x,_ in hosts],[y for _,y in hosts]]))
        s.qgemm=panel.saved_qgemm
        say("PANEL EXACT",a.rounds,len(BUNDLES),N_BLOCKS,30,"including 4 guarded residuals and router")
    bits("pre")
    if a.stage=="race":
        race()
        plant()
    if a.stage=="time":
        timeline()
        timed()
    if a.stage!="bits": bits("post")
    sync()
    m()
    say("SPUSH",a.stage,"PASS")
    m()
    return True


if __name__=="__main__":
    assert __debug__ and os.environ["ROCR_VISIBLE_DEVICES"]==os.environ["BIGC_GPU"]=="0,1,2,3"
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("bits","race","time"))
    parser.add_argument("plan")
    parser.add_argument("--rounds",type=int,default=21)
    parser.add_argument("--lead",type=int,default=int(os.environ.get("LEAD","240")))
    args=parser.parse_args()
    assert 1<=args.rounds<=31 and args.lead in (16,240)
    args.world=4
    if args.stage!="bits": assert all(x["kind"]=="paged" for x in json.loads(Path(args.plan).read_text()))
    # A new file for every run: no TCP port that another process can take in between.
    args.store=str(Path(tempfile.mkdtemp(prefix="qflow_",dir="/tmp"))/"store")
    meet.parent(args,run,"SPUSH",time.time())
