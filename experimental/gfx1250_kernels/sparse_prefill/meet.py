"""meet.py: the ranks of a four-GPU test meet at fixed points and stop together.
meet(x) gathers x from all ranks over an own gloo group (60 s limit). If a rank had an error, every rank raises Together at its next meeting: nobody leaves while the others
are still at work, and nobody is killed. The parent only waits; the time limit of the guard is the last resort."""
import datetime, os, sys, time, traceback


class Together(RuntimeError): pass


class Meet:
    def __init__(s, world, rank):
        s.world, s.rank, s.group, s.over = world, rank, None, False
        if world > 1:
            import torch.distributed as dist
            s.dist, s.group = dist, dist.new_group(list(range(world)), backend="gloo", timeout=datetime.timedelta(seconds=60))

    def __call__(s, x=None, error=None):
        out = [(error, x)] * s.world
        if s.world > 1: s.dist.all_gather_object(out, (error, x), group=s.group)
        if any(e for e, _ in out):
            s.over = True; raise Together("; ".join(f"rank {r}: {e}" for r, (e, _) in enumerate(out) if e))
        return [v for _, v in out]


def worker(rank, a, run, name):
    """run(rank, a, box) puts its Meet into box[0] right after the groups exist"""
    ok, box = False, [None]
    try: ok = run(rank, a, box)
    except BaseException as ex:
        print(f"{name} ERROR rank {rank}: {ex if isinstance(ex, Together) else traceback.format_exc()}", flush=True)
        import torch
        m = box[0]
        if m is not None and not m.over:
            try: m(error=f"{type(ex).__name__}: {str(ex)[:200]}")                    # tell the others at their next meeting
            except BaseException as e2: print(f"{name} rank {rank}: {str(e2)[:300]}", flush=True)
        if torch.cuda.is_available(): torch.cuda.synchronize()                       # launched work ends before the process goes away
        ok = False
    sys.stdout.flush(); os._exit(0 if ok else 1)


def parent(a, run, name, t0):
    import multiprocessing as mp
    c = mp.get_context("spawn"); ps = [c.Process(target=worker, args=(r, a, run, name), name=f"rank{r}") for r in range(a.world)]
    [p.start() for p in ps]; [p.join() for p in ps]; r = [p.exitcode for p in ps]
    print(f"{name} EXIT {r} after {time.time() - t0:.1f} s", flush=True); sys.exit(0 if not any(r) else 1)
