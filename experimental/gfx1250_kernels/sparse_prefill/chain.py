"""One site: Q preparation, score exchange, selection, Q transfer, attention. Two streams per rank (three for wa160_ovl).

Barriers only on the main stream, on channel 0, in the same order on all ranks. No kernel waits for a peer except the
RCCL gathers and the barriers themselves, and none of those is ordered behind work that waits for it.
"""
from ctypes import byref
import direct_site

RESTS={"wa160":128,"wa160_ovl":128,"wa160_512":512,"wa160_2048":2048,"wa160_4096":4096}
ARMS=("full","control","x160","v160",*RESTS)
BARRIERS={"full":0,"control":0,"x160":5,"v160":5,**{name:6 for name in RESTS}}
WINDOW_GROUPS=(2048,0)              # 2048x128 (8 WGs/CU on 256 CUs, 1 row/WG, dyn LDS bank-shift, no dummy reservation)
OVL_WINDOW_GROUPS=(1024,40000)      # 1024x128, 40000 B dyn LDS (<=40960): 8 WGs/CU x 128 CUs, 60.0 rows/CU
DECIDE_GROUPS=(96,320000)           # compute units of their own beside the 160 of the Q push, 10 turns
#   full, control   order of today, RCCL for scores and Q, one stream
#   x160   best arm of xpush: score push with 128 own CUs beside the Q preparation, then the selection from all keys beside
#          the push of the first Q half with 160 own CUs
#   wa160  no key exchange: every rank sends a window of its keys per row (k_window, first and alone on all CUs), then the Q
#          preparation on all CUs beside the barrier. k_decide_remap takes the cut from the four windows beside the push of the first
#          Q half (and pushes all keys of the few listed rows directly to all 4 peers); k_rest_remap resolves those listed rows
#   wa160_ovl  same kernels as wa160, overlapping k_window(1024,40000) on aux with qgemm(128) (first on main, claiming 128 CUs
#          before window starts) and qpack(128) on side, then k_decide_remap(96,320000) immediately after barrier[1] beside
#          qpack(128) and send_part(160), followed by k_rest_remap and prefix(True). Barriers remain strictly on main, channel 0.


def site(s,arm,v,late=-1,plant=None):
    """late: 0 whole rank, 1 second stream before the Q push, 2 main after the selection, 3 before the last attention launch.
    plant: "sent" leaves out the wait for the Q push, "scores" the barrier behind the score push or the windows (rank 0 late),
    "rest" the barrier behind the keys of the listed rows (rank 0 late)."""
    assert arm in ARMS and v in range(len(s.inputs))
    if arm=="v160":
        assert plant is None
        return direct_site.site(s,arm,v,late)
    front,back=s.sends[v]
    if late==0: s.busy()
    if arm in ("full","control"):
        s.qgemm(256,v); s.scores(v); s.select(v,s.allkeys); s.remap(v,False,False); s.qpack(256,v)
        s.gather(v)
        s.ref(byref(s.full),s.stream)
        return
    g=int(arm.split("_")[0].lstrip("xwa"))
    if arm.startswith("wa160_"):
        s.barrier()                                   # earlier readers of the exchange buffers are done
        begin=s.mark()
        s.qgemm(128,v)                                # first on main with no event wait: claims 128 CUs (16x8 clusters)
        qgemm_done=s.mark()
        with s.third():                               # default priority: waits on begin so window sees the free 128 CUs
            s.after(begin)
            if plant=="scores" and s.rank==0: s.busy2()
            s.window(v,*OVL_WINDOW_GROUPS)
            win_done=s.mark()
        with s.second():                              # high priority: qpack(128) after qgemm(128), then Q push(160)
            s.after(qgemm_done); s.qpack(128,v)
            if late==1 or plant=="sent": s.busy2()
            s.send_part(front,g)
            sent=s.mark()
        s.after(win_done)
        if plant!="scores": s.barrier()               # windows ready
        if plant=="rest" and s.rank==0: s.busy2()
        s.decide(v,*DECIDE_GROUPS)                    # 96 own CUs: fits beside qpack(128) and send_part(160)
        if plant!="rest": s.barrier()                 # all keys of the listed rows ready
        s.rest(v,RESTS[arm])
        s.prefix(True)
        if late==2: s.busy()
        if plant!="sent": s.after(sent)
        s.barrier()                                   # pushed Q ready
        s.barrier()                                   # before writes into the back buffer
        if s.mix(byref(s.front),byref(back),s.stream): raise RuntimeError("second launch failed")
        s.barrier()                                   # second Q half ready
        if late==3: s.busy()
        s.ref(byref(s.back),s.stream)
        return
    s.barrier()                                       # earlier readers of the exchange buffers are done
    if arm[0]=="w":
        if plant=="scores" and s.rank==0: s.busy2()
        s.window(v,*WINDOW_GROUPS)
    begin=s.mark()
    part=256 if arm[0]=="w" else 128
    with s.second():                                  # first in host order, so that the GEMM finds free compute units
        s.after(begin); s.qgemm(part,v); s.qpack(part,v)
        packed=s.mark()
        if late==1 or plant=="sent": s.busy2()
        s.send_part(front,g)
        sent=s.mark()
    if arm[0]=="w":
        if plant!="scores": s.barrier()               # windows ready
        s.after(packed)                               # the push finds empty compute units
        if plant=="rest" and s.rank==0: s.busy2()
        s.decide(v,*DECIDE_GROUPS)
        if plant!="rest": s.barrier()                 # all keys of the listed rows ready
        s.rest(v,RESTS[arm])
        s.prefix(True)
    else:
        if plant=="scores" and s.rank==0: s.busy2()
        s.push_scores(128,v,True)
        if plant!="scores": s.barrier()               # scores ready
        s.after(packed)
        s.select(v,s.shared)
        s.remap(v,True,plant=="scores")
    if late==2: s.busy()
    if plant!="sent": s.after(sent)
    s.barrier()                                       # pushed Q ready
    s.barrier()                                       # before writes into the back buffer
    if s.mix(byref(s.front),byref(back),s.stream): raise RuntimeError("second launch failed")
    s.barrier()                                       # second Q half ready
    if late==3: s.busy()
    s.ref(byref(s.back),s.stream)
