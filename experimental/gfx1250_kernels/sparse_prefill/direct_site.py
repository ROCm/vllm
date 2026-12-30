"""One site: Q preparation, score exchange, selection, Q transfer, attention. Two streams per rank.

Barriers only on the main stream, on channel 0, in the same order on all ranks. No kernel waits for a peer except the
RCCL gathers and the barriers themselves, and none of those is ordered behind work that waits for it.
"""
from ctypes import byref

Q_GROUPS=(96,120,160)
FUSED=("u160","v160","d160","u120","v120")
ARMS=("full","control","x160","x120",*FUSED)
BARRIERS={a:{"full":0,"control":0,"prep":4}.get(a,5) for a in ARMS}
#   full, control   order of today, RCCL for scores and Q, one stream
#   prep   best arm of qflow: Q preparation on the second stream beside the RCCL score gather, then two Q halves (96 senders)
#   s128   best arm of spush: own push of the scores with 128 groups, Q preparation beside it on 128 groups, first Q half
#          pushed by 240 groups after the selection
#   c128   as s128, but every group of the score push has a compute unit of its own (LDS reservation)
#   xG     as c128, and the first Q half is pushed beside the selection by G groups that also have CUs of their own.
#          The selection starts when Q is packed, so that the push finds empty CUs
#   fG     as xG, but the Q GEMM runs first, alone on all CUs, and only the up-projection and pack beside the score push


def site(s,arm,v,late=-1,plant=None):
    """late: 0 whole rank, 1 second stream before the Q push, 2 main after the selection, 3 before the last attention launch.
    plant: "sent" leaves out the wait for the Q push, "scores" the barrier behind the score push (rank 0 pushes late)."""
    assert arm in ARMS and v in range(len(s.inputs))
    front,back=s.sends[v]
    if late==0: s.busy()
    if arm in ("full","control"):
        s.qgemm(256,v); s.scores(v); s.select(v,s.allkeys); s.remap(v,False,False); s.qpack(256,v)
        s.gather(v)
        s.ref(byref(s.full),s.stream)
        return
    if arm=="prep":
        begin=s.mark()
        with s.second():
            s.after(begin); s.qgemm(256,v); s.qpack(256,v); ready=s.mark()
        s.scores(v); s.select(v,s.allkeys); s.remap(v,True,False); s.after(ready)
        s.barrier()                                   # earlier readers of both Q buffers are done
        if late==1: s.busy()
        s.send(front)
        if late==2: s.busy()
        s.barrier()                                   # first Q half ready
    else:
        kind,g=arm[0],int(arm[1:])
        s.barrier()                                   # earlier readers of the score buffer and both Q buffers are done
        if kind=="f": s.qgemm(256,v)
        begin=s.mark()
        with s.second():                              # first in host order, so that the GEMM finds free compute units
            s.after(begin)
            if kind!="f": s.qgemm(128,v)
            s.qpack(128,v)
            packed=s.mark()
            if late==1 or plant=="sent": s.busy2()
            if kind in "xfuvd": s.send_part(front,g)
            sent=s.mark()
        if plant=="scores" and s.rank==0: s.busy2()
        s.push_scores(128,v,kind!="s")
        if plant!="scores": s.barrier()               # scores ready
        if kind in "xfuvd": s.after(packed)
        if arm in FUSED:
            assert plant is None
            s.combined(v,arm)
        else:
            s.select(v,s.shared)
            s.remap(v,True,plant=="scores")
        if late==2: s.busy()
        if plant!="sent": s.after(sent)               # s128 and c128: Q packed
        if kind in "sc": s.send(front)
        s.barrier()                                   # pushed Q ready
    s.barrier()                                       # before writes into the back buffer
    if s.mix(byref(s.front),byref(back),s.stream): raise RuntimeError("second launch failed")
    s.barrier()                                       # second Q half ready
    if late==3: s.busy()
    s.ref(byref(s.back),s.stream)
