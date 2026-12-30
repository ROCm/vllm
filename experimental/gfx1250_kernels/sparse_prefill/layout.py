"""The addresses are per-process mappings of dedicated symmetric allocations."""
import ctypes as ct
import hashlib
from pathlib import Path

P = ct.c_void_p
M, H, C, K = 7680, 3840, 640, 2048
SLOT = H * 24 * C
PAYLOAD = 4 * SLOT
GUARD = 4096
OFFSETS = (GUARD, 2*GUARD+PAYLOAD)
SIZE = 2*PAYLOAD + 3*GUARD
GUARDS = ((0,GUARD), (GUARD+PAYLOAD,2*GUARD+PAYLOAD), (SIZE-GUARD,SIZE))
assert __debug__ and SLOT==58982400 and SIZE==471871488


# sending groups of the overlapped launch -> binary; attention has the other groups of 256
MIX = {96: '1669d69dfc5a4ffb759953b88fe78d20969df0edd283d05a6ee2b45096c3d3c0'}


class Args(ct.Structure):
    _fields_ = [(n,P) for n in ("q","kv","idx","indptr","out","lse")] + [
        (n,ct.c_int) for n in ("rows","slots","lbs","blk_rows","tot_rows")] + [("scale",ct.c_float)]


class Push(ct.Structure):
    _fields_ = [("source", P), ("slot",P*4)]


assert ct.sizeof(Args)==72 and Args.scale.offset==68
assert ct.sizeof(Push)==40 and Push.slot.offset==8


def separate(spans):
    ends=sorted((base,base+size) for base,size in spans)
    assert all(0<lo<hi<2**56 and lo%16==0 for lo,hi in ends)
    assert all(a[1]<=b[0] for a,b in zip(ends,ends[1:]))


def routes(addresses, rank, local, sources):
    assert len(addresses)==4 and rank in range(4) and addresses[rank]==local
    assert len(sources)==2 and sources[1]==sources[0]+SLOT
    assert all(p%256==0 for p in addresses)
    separate([(p,SIZE) for p in addresses]+[(sources[0],SLOT*2)])
    result=[]
    for half,off in enumerate(OFFSETS):
        dest=[]
        for step in range(1,5):
            peer=(rank+step)%4
            region=addresses[peer]+off
            ptr=region+rank*SLOT
            assert region<=ptr<ptr+SLOT<=region+PAYLOAD and ptr%256==0
            assert addresses[peer]+GUARD<=ptr and ptr+SLOT<=addresses[peer]+SIZE-GUARD
            dest.append(ptr)
        assert len(set(dest))==4 and dest[-1]==local+off+rank*SLOT
        result.append(Push(sources[half], (P*4)(*dest)))
    return tuple(result)


def whole(addresses, rank, local, sources):
    """Both halves into one rank-major array [4, M, 24, C] at GUARD, for one attention launch over all rows."""
    routes(addresses, rank, local, sources)          # all checks of the bases and the sources
    result=[]
    for half in range(2):
        dest=[]
        for step in range(1,5):
            peer=(rank+step)%4
            ptr=addresses[peer]+GUARD+(2*rank+half)*SLOT
            assert ptr%256==0 and addresses[peer]+GUARD<=ptr and ptr+SLOT<=addresses[peer]+GUARD+2*PAYLOAD<=addresses[peer]+SIZE-GUARD
            dest.append(ptr)
        result.append(Push(sources[half],(P*4)(*dest)))
    return tuple(result)


SCORES = M * K * 4
SCORE_SIZE = 4*SCORES + 2*GUARD
SCORE_SHA = '5238c5b2bc939938dda88081703162b8623ea2de8705f9d31551bda7472b1a40'


def score_routes(addresses, rank, local, source):
    """This rank's scores into slot `rank` of the score buffer of every rank."""
    assert len(addresses)==4 and rank in range(4) and addresses[rank]==local and source%16==0
    assert all(p%256==0 for p in addresses)
    separate([(p,SCORE_SIZE) for p in addresses]+[(source,SCORES)])
    dest=[]
    for step in range(1,5):
        p=addresses[(rank+step)%4]
        ptr=p+GUARD+rank*SCORES
        assert p+GUARD<=ptr and ptr+SCORES<=p+SCORE_SIZE-GUARD and ptr%256==0
        dest.append(ptr)
    return Push(source,(P*4)(*dest))


OWN_CU = 320000        # LDS bytes, of 327,680

WINDOWS = M * 1024
WINDOW_SIZE = 4*WINDOWS + 2*GUARD


class Window(ct.Structure):
    _fields_ = [("keys",P), ("slot",P*4), ("list",P), ("rows",ct.c_int)]


class Decide(ct.Structure):
    _fields_ = [(n,P) for n in ("window","keys","ids","out","list")] + [("slot",P*4)] + [
        (n,P) for n in ("req","bt","counts")] + [("bt_stride",ct.c_int64)] + [
        (n,ct.c_int) for n in ("rows","me","max_blocks","page_stride")]


class RestRemap(ct.Structure):
    _fields_ = [(n,P) for n in ("keys","ids","out","req_id","block_table","counts")] + [
        (n,ct.c_int64) for n in ("k_rank_stride","k_row_stride","id_row_stride","out_row_stride","bt_row_stride")] + [
        (n,ct.c_int) for n in ("rows","me","ranks","margin","max_num_blocks_per_req","il","block_size","block_stride_rows","write_tail")]


assert ct.sizeof(Window)==56 and ct.sizeof(Decide)==120 and ct.sizeof(RestRemap)==128
assert RestRemap.rows.offset==88 and RestRemap.write_tail.offset==120


def window_routes(addresses, rank, local, keys, todo):
    """This rank's windows into slot `rank` of the window buffer of every rank."""
    assert len(addresses)==4 and rank in range(4) and addresses[rank]==local and keys%16==0 and todo%4==0
    assert all(p%256==0 for p in addresses)
    separate([(p,WINDOW_SIZE) for p in addresses]+[(keys,SCORES)])
    dest=[]
    for step in range(1,5):
        p=addresses[(rank+step)%4]
        ptr=p+GUARD+rank*WINDOWS
        assert p+GUARD<=ptr and ptr+WINDOWS<=p+WINDOW_SIZE-GUARD and ptr%256==0
        dest.append(ptr)
    return Window(keys,(P*4)(*dest),todo,M)


def window_kernels():
    out=[]
    for name,digest,entries in (("win",WIN_SHA,(("launch_window",[ct.POINTER(Window),ct.c_int,ct.c_int,P]),("launch_decide",[ct.POINTER(Decide),ct.c_int,ct.c_int,P]))),
                               ("rest_remap",REST_REMAP_SHA,(("launch_rest_remap",[ct.POINTER(RestRemap),P,ct.c_int,P]),))):
        p=Path(f"lib{name}.so")
        assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
        lib=ct.CDLL(str(p.resolve()))
        for entry,args in entries:
            f=getattr(lib,entry)
            f.argtypes,f.restype=args,ct.c_int
            out.append(f)
    return out


WIN_SHA = 'a6bc11c6b2fa286b582061bf3bb4380dd6fc128d215d0e005141649c80eb239e'
REST_REMAP_SHA = 'b8167aa48fdcebd33421853e2cde4b7305e95cce115820827c088ccdf21f04a5'


def score_kernel():
    p=Path('score','libsm97.so')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==SCORE_SHA
    lib=ct.CDLL(str(p.resolve()))
    for f in (lib.launch_scores,lib.launch_q):
        f.argtypes=[ct.POINTER(Push),ct.c_int,ct.c_int,P]
        f.restype=ct.c_int
    return lib.launch_scores,lib.launch_q


def get_kernels():
    def load(sub,digest,entry,args):
        p=Path(sub,'libsm97.so')
        assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
        f=getattr(ct.CDLL(str(p.resolve())),entry)
        f.argtypes=args
        f.restype=None if sub=='ref' else ct.c_int
        return f
    a,p=ct.POINTER(Args),ct.POINTER(Push)
    return (
        load('ref','cdae7fe257fb09ed349fe209a4a0d0486d172293f1c387409dcaaac63969ddbd','launch_sm97_rankfix',[a,P]),
        load('push','3ffd9029a7ec850dd61144bdf9987868b1cd2b465884413d4c615dde83844765','launch_push',[p,P]),
        {g:load(f'm{g}',d,'launch_peerq',[a,p,P]) for g,d in MIX.items()})
