"""relax.py IN.s OUT.s     recomputes the waits of memory instructions for the vector pipeline (s_wait_alu va_vdst) in the assembly of clang (expert scheduling mode).
LLVM uses va_vdst(0), a full drain with all queued products, as soon as two pipes have results in flight, because the pipes finish out of order against each other. Inside one pipe the order is kept, so the exact rule is:
a result is there when at most n instructions are in flight and n or more younger instructions OF ITS OWN PIPE follow it. This pass removes the va_vdst waits in front of ds_ instructions and puts the largest safe count back.
ONLY ds_: a wrong LDS address gives wrong values, a wrong address of global_, buffer_, flat_ or tensor_ gives a page fault. In front of those the waits of the compiler stay, and where a removed ds_ wait was the one that covered them,
a full drain (va_vdst 0) is put in front: every register they use that a vector instruction wrote after the last full drain counts as not ready, whatever the counts say. That is never weaker than the compiler.
Counted are only instructions that write a VGPR, a scaled product counts once. Covered: the memory instruction reads a register (RAW), writes it (WAW), or overwrites one that a vector instruction still has to read (WAR).
WAR is weaker: vector instructions start in order, and an instruction reads its registers at its start. So one finished younger instruction of any pipe is enough, all younger ones count.
Data flow over the whole function with loops, joins take the worst case. Waits in front of empty asm statements go too, waits in front of other instructions stay as they are. hazard.py checks the final binary again."""
import re, sys, collections
from hazard import regs, fine as cls
MAX = 14                                                                                    # 4 bits, LLVM never waits for more than 14


def parse(line):
    t = line.split(";")[0].strip()
    if not t or t.startswith(".") or t.endswith(":"): return None
    op, _, arg = t.partition(" "); op = op.strip(); d = dict(op=op, arg=arg.strip(), kind="s", df=[], us=[], cls="")
    if op.startswith("v_"):
        d["kind"] = "v"; d["cls"] = cls(op)
        for part in t.split("::"):
            o, _, r = part.strip().partition(" "); T = re.split(r",\s*(?![^\[]*\])", r); first = regs(T[0]) if T and T[0] else []
            if o.startswith("v_cmp") or "readlane" in o or "readfirstlane" in o: d["us"] += sum((regs(x) for x in T), [])
            else:
                d["df"] += first; d["us"] += sum((regs(x) for x in T[1:]), [])
                if re.search(r"fmac|mac_|writelane|\.l$|\.h$", o) or re.search(r"\.[lh]\b", T[0] if T else ""): d["us"] += first
    elif re.match(r"(ds_|global_|buffer_|flat_|scratch_|tensor_|image_)", op):
        d["kind"] = "m"; T = re.split(r",\s*(?![^\[]*\])", arg); ld = ("load" in op or "_rtn" in op) and "tensor" not in op
        d["df"] = regs(T[0]) if ld and T else []; d["us"] = sum((regs(x) for x in (T[1:] if ld else T)), [])
    return d


class S:
    __slots__ = ("w", "r", "p")                                                             # {register: (age, pipe)}: vector writes and reads in flight, age: younger instructions of the same pipe that write a VGPR. p: registers written since the last full drain
    def __init__(s, w=None, r=None, p=None): s.w, s.r, s.p = dict(w or {}), dict(r or {}), set(p or ())
    def join(s, o):
        ch = not o.p <= s.p; s.p |= o.p
        for a, b in ((s.w, o.w), (s.r, o.r)):
            for k, v in b.items():
                if k not in a or v[0] < a[k][0]: a[k] = v; ch = True
        return ch


def wait(s, n):
    s.w = {k: v for k, v in s.w.items() if v[0] < n}; s.r = {k: v for k, v in s.r.items() if v[0] < n}
    if n == 0: s.p = set()


def main(fi, fo):
    L = open(fi).read().split("\n"); a = next(i for i, l in enumerate(L) if l.startswith("_Z") and l.rstrip().split(";")[0].strip().endswith(":")); e = next(i for i in range(a, len(L)) if L[i].strip().startswith(".Lfunc_end"))
    out = L[:a + 1]; stay = []; removed = collections.Counter()
    body = L[a + 1:e]; P = [parse(l) for l in body]
    for i, d in enumerate(P):                                                                # take the old waits out
        if d and d["op"] == "s_wait_alu" and "va_vdst" in d["arg"]:
            j = i + 1; pin = False                                                                   # an empty asm statement (PIN, KEEP in the source) is no instruction, but the compiler waits for its operands
            while j < len(P) and (P[j] is None and not body[j].strip().endswith(":") or P[j] is not None and P[j]["op"] in ("s_set_vgpr_msb", "s_delay_alu", "s_clause", "s_wait_alu", "s_wait_dscnt", "s_wait_loadcnt", "s_wait_storecnt")): pin = pin or "#ASMSTART" in body[j] and "#ASMEND" in body[j + 1]; j += 1
            if pin or j < len(P) and P[j] is not None and P[j]["op"].startswith("ds_"):
                n = int(re.search(r"va_vdst\((\d+)\)", d["arg"])[1]); removed[n] += 1; rest = re.sub(r"depctr_va_vdst\(\d+\)\s*", "", d["arg"]).strip()
                body[i] = "\ts_wait_alu " + rest if rest else ""; P[i] = parse(body[i])
            else: stay.append((i, body[i].strip(), body[j].strip() if j < len(P) else ""))
    lab = {}                                                                                 # blocks
    for i, l in enumerate(body):
        m = re.match(r"(\.L\w+):", l)
        if m: lab[m[1]] = i
    lead = sorted({0} | set(lab.values()) | {i + 1 for i, d in enumerate(P) if d and (d["op"].startswith("s_cbranch") or d["op"] in ("s_branch", "s_endpgm"))}); lead = [x for x in lead if x < len(P)]; end = dict(zip(lead, lead[1:] + [len(P)])); st = {0: S()}; todo = [0]; need = {}; why = {}
    clause = {}                                                                              # memory instruction inside a clause -> line of the s_clause
    for i, d in enumerate(P):
        if d and d["op"] == "s_clause":
            n = int(d["arg"].split()[0], 0) & 63; j = i + 1; c = 0
            while c <= n and j < len(P):
                if P[j] is not None and P[j]["op"] not in ("s_set_vgpr_msb", "s_nop", "s_delay_alu"): clause[j] = i; c += 1
                j += 1

    def run(b, rec):
        s = S(st[b].w, st[b].r, st[b].p); last = None
        for i in range(b, end[b]):
            d = P[i]
            if d is None: continue
            if d["op"] == "s_wait_alu":
                m = re.search(r"va_vdst\((\d+)\)", d["arg"])
                if m: wait(s, int(m[1]))
            elif d["kind"] == "m":
                w0 = min([(s.w[x][0], "RAW", x, s.w[x][2]) for x in d["us"] if x in s.w] + [(s.w[x][0], "WAW", x, s.w[x][2]) for x in d["df"] if x in s.w] + [(s.r[x][0], "WAR", x, s.r[x][2]) for x in d["df"] if x in s.r], default=None)
                n = min([s.w[x][0] for x in d["us"] if x in s.w] + [s.w[x][0] for x in d["df"] if x in s.w] + [s.r[x][0] for x in d["df"] if x in s.r] + [99])
                if not d["op"].startswith("ds_"):
                    bad = [x for x in d["us"] + d["df"] if x in s.p]
                    if bad: n = 0; w0 = (0, "STRICT", bad[0], s.w.get(bad[0], (0, "", 0))[2])
                if n < 99:
                    n = min(n, MAX); wait(s, n)
                    if rec: need[i] = n; why[i] = w0
            elif d["kind"] == "v":
                if d["df"]:
                    for t in (s.w, s.r):
                        for k in list(t):
                            if t is s.r or t[k][1] == d["cls"]: t[k] = (min(t[k][0] + 1, 98), d["cls"], t[k][2])
                    for x in d["us"]: s.r[x] = (0, d["cls"], i)
                    for x in d["df"]: s.w[x] = (0, d["cls"], i); s.p.add(x)
            last = d
        nx = []
        if last is not None and last["op"] == "s_branch": nx = [lab[last["arg"]]]
        elif last is not None and last["op"].startswith("s_cbranch"): nx = [lab[last["arg"]], end[b]]
        elif last is None or last["op"] != "s_endpgm": nx = [end[b]]
        return s, [x for x in nx if x in st or x in end]

    k = 0
    while todo:
        b = todo.pop(); s, nx = run(b, False); k += 1; assert k < 50000, "no fixpoint"
        for x in nx:
            if x not in st: st[x] = S(s.w, s.r, s.p); todo.append(x)
            elif st[x].join(s): todo.append(x)
    for b in lead:
        if b in st: run(b, True)
    put = collections.defaultdict(lambda: 99)
    for i, n in need.items(): j = clause.get(i, i); put[j] = min(put[j], n)
    for i, l in enumerate(body):
        if i in put: out.append("\ts_wait_alu depctr_va_vdst(%d)" % put[i])
        if l != "" or P[i] is not None: out.append(l)
    open(fo, "w").write("\n".join(out + L[e:]))
    far = {i for i in need if not P[i]["op"].startswith("ds_")}
    print("full drains put in front of global_, buffer_, flat_, tensor_ on top of the compiler's: %d; compiler waits in front of them that stay: %d" % (len(far), sum(re.match(r"(global_|buffer_|flat_|tensor_|scratch_)", x[2].strip()) is not None for x in stay)))
    print("%s: waits taken out %d (%d of them full drains), put back %d (%d full drains): %s; other waits that stay: %d %s" % (fo, sum(removed.values()), removed[0], len(put), sum(v == 0 for v in put.values()), dict(sorted(collections.Counter(put.values()).items())), len(stay), stay[:3]))


    if len(sys.argv) > 3:                                                                   # report: every wait of the blocks that hold line numbers A..B of the function, with its reason
        A, B = int(sys.argv[3]), int(sys.argv[4])
        for i in sorted(why):
            if A <= i <= B: n, k, x, j = why[i]; print("  line %5d wait %2d  %s v%d  %-62s <- line %5d %s" % (i, min(n, MAX), k, x, body[i].strip()[:62], j, body[j].strip().split(";")[0][:90]))


if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
