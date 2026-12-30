"""hazard.py DIR ...   static check of the register waits in expert scheduling mode, after LLVM's SIInsertWaitcnts rules. Data flow over the disassembly, joins take the worst case.
RAW  memory instruction reads a VGPR that a vector instruction in flight still has to write      needs va_vdst
WAW  memory instruction writes a VGPR that a vector instruction in flight still has to write     needs va_vdst
WAR  memory instruction writes a VGPR that a vector instruction in flight still has to read      needs va_vdst (missing in compilers without -amdgpu-va-vdst-war-hazard)
SRC  any instruction writes a VGPR that a memory instruction in flight still has to read         needs vm_vsrc or the counter wait of that instruction
FAR  a global_, buffer_, flat_ or tensor_ instruction uses a VGPR that a vector instruction wrote after the last full drain, va_vdst(0), whatever the counts say (only with FINE=1: a wrong address there is a page fault)
LD   any instruction reads or writes a VGPR of a load that is not back                           needs the counter wait
age: vector instructions between the first one and the reader, the smaller the more dangerous"""
import re, sys, collections
CAP = 24
STRICT = int(__import__("os").environ.get("STRICT", 1))                    # 1: only instructions that write a VGPR count, a scaled product counts once. 0: the looser count of the first version
def regs(tok):
    """VGPR numbers of an operand; the disassembler prints the resolved register as a comment"""
    m = re.search(r"/\*v\[(\d+):(\d+)\]\*/", tok) or re.search(r"/\*v(\d+)(?:\.[lh])?\*/", tok)
    if not m: t = tok.strip().strip("|-"); m = re.match(r"-?\|?v\[(\d+):(\d+)\]", t) or re.match(r"-?\|?v(\d+)(?:\.[lh])?\b", t)
    if not m: return []
    g = m.groups(); a = int(g[0]); b = int(g[1]) if len(g) > 1 and g[1] else a
    return list(range(a, b + 1))
TRANS = re.compile(r"v_(exp|log|rcp|rsq|sqrt|sin|cos|sigmoid|tanh|gelu)")
DP = re.compile(r"v_(mul_hi|mul_lo_u32|mad_n?c?_?[iu]64|mad_co|mul_[a-z_]*64|add_f64|fma_f64|mul_f64|ldexp_f64|lshrrev_b64|lshlrev_b64|ashrrev_i64|cmp_\w+_f64)")
FINE = int(__import__("os").environ.get("FINE", 0))                      # 1, for builds that went through relax.py: its pipe classes (doubtful instructions count only among themselves) and the check FAR. 0: the four classes of LLVM
def fine(op):
    """pipe of an instruction. Doubtful ones (packed FP32, 64-bit moves, FP8 conversion, 32-bit multiply-add) get a class of their own: they then count only among themselves, which can only make a wait stricter"""
    if "wmma" in op: return "xdl"
    if TRANS.match(op): return "tr"
    if "cvt_scale_pk8" in op: return "c8"
    if DP.match(op) or re.match(r"v_(mad_u32$|mad_u32_e|mad_i32$|mul_lo|mul_hi|mad_n?c?_?[iu]64)", op): return "dp"
    if re.match(r"v_(pk_(fma|add|mul|mov)_[fb]32|mov_b64|lshl_add_u64|\w+_[bfiu]64)", op): return "pk"
    return "cs"
def parse(f):
    ins = []
    for l in open(f):
        m = re.match(r"\s+(\S+)\s*(.*?)\s*// ([0-9A-F]+): (.*)$", l)
        if not m: continue
        op, arg, a, enc = m[1], m[2], int(m[3], 16), m[4]; d = dict(a=a, op=op, arg=arg, kind="s", df=[], us=[], tgt=None, n=1, cls="cs")
        t = re.search(r"<\S+\+0x([0-9a-f]+)>", enc); d["tgt"] = int(t[1], 16) if t and (op.startswith("s_cbranch") or op == "s_branch") else None
        if op.startswith("v_"):
            d["kind"] = "v"; d["cls"] = fine(op) if FINE else "xdl" if "wmma" in op else "tr" if TRANS.match(op) else "dp" if DP.match(op) else "cs"
            if STRICT == 0 and "wmma_scale" in op: d["n"] = 2
            for part in (op + " " + arg).split("::"):
                o, _, r = part.strip().partition(" "); T = re.split(r",\s*(?![^\[]*\])", r); first = regs(T[0]) if T else []
                if o.startswith("v_cmp") or "readlane" in o or "readfirstlane" in o: d["us"] += sum((regs(x) for x in T), [])
                else:
                    d["df"] += first; d["us"] += sum((regs(x) for x in T[1:]), [])
                    if re.search(r"fmac|mac_|writelane|cndmask_b16|\.l$|\.h$", o) or re.search(r"\.[lh]\b", T[0]): d["us"] += first
            if STRICT and not d["df"]: d["n"] = 0                         # compares, readlane and v_nop write no VGPR and do not count
        elif re.match(r"(ds_|global_|buffer_|flat_|scratch_|tensor_|image_)", op):
            d["kind"] = "m"; T = re.split(r",\s*(?![^\[]*\])", arg); ld = ("load" in op or "bpermute" in op or "_rtn" in op) and "tensor" not in op
            d["df"] = regs(T[0]) if ld and T else []; d["us"] = sum((regs(x) for x in (T[1:] if ld else T)), []); d["cnt"] = "ds" if op.startswith("ds_") else "st" if "store" in op else "ld"
        ins.append(d)
    b = ins[0]["a"]
    for d in ins: d["a"] -= b
    return ins
class S:
    """pending vector writes and reads {reg: age}, pending memory reads {reg: age}, pending load targets {reg: counter}"""
    __slots__ = ("w", "r", "m", "l", "p")
    def __init__(s): s.w, s.r, s.m, s.l, s.p = {}, {}, {}, {}, set()
    def copy(s): t = S(); t.w, t.r, t.m, t.l, t.p = dict(s.w), dict(s.r), dict(s.m), dict(s.l), set(s.p); return t
    def join(s, o):
        ch = not o.p <= s.p; s.p |= o.p
        for a, b in ((s.w, o.w), (s.r, o.r), (s.m, o.m)):
            for k, v in b.items():
                if k not in a or v < a[k]: a[k] = v; ch = True
        for k, v in o.l.items():
            if k not in s.l or v[1] < s.l[k][1]: s.l[k] = v; ch = True
        return ch
def step(s, d, out):
    op, arg = d["op"], d["arg"]
    if d["kind"] == "s":
        if op == "s_wait_alu":
            m = re.search(r"va_vdst\((\d+)\)", arg)
            if m:
                n = int(m[1])                                                # still in flight: at most n instructions. A result is there if n or more younger ones of its own pipe follow it, pipes finish in order
                s.w = {k: v for k, v in s.w.items() if v[0] < n}; s.r = {k: v for k, v in s.r.items() if v[0] < n}
                if n == 0: s.p = set()
            m = re.search(r"vm_vsrc\((\d+)\)", arg)
            if m: n = int(m[1]); s.m = {k: v for k, v in s.m.items() if v[0] < n}
        m = re.match(r"s_wait_(\w+)$", op)
        if m and op != "s_wait_alu" and re.match(r"(0x[0-9a-f]+|\d+)$", arg.strip()):
            v = int(arg.strip(), 0); w = m[1]; lim = {}
            if w == "loadcnt_dscnt": lim = dict(ld=v >> 8 & 63, ds=v & 63)
            elif w == "storecnt_dscnt": lim = dict(st=v >> 8 & 63, ds=v & 63)
            elif w in ("loadcnt", "dscnt", "storecnt"): lim = {dict(loadcnt="ld", dscnt="ds", storecnt="st")[w]: v}
            s.l = {k: x for k, x in s.l.items() if x[0] not in lim or x[1] < lim[x[0]]}; s.m = {k: x for k, x in s.m.items() if x[1] not in lim or x[2] < lim[x[1]]}
        return
    if d["kind"] == "m":
        if FINE and out is not None and not op.startswith("ds_"): out += [("FAR", d, x, 0) for x in d["us"] + d["df"] if x in s.p]
        for x in d["us"]:
            if x in s.w and out is not None: out.append(("RAW", d, x, s.w[x]))
        for x in d["df"]:
            if out is not None:
                if x in s.w: out.append(("WAW", d, x, s.w[x]))
                if x in s.r: out.append(("WAR", d, x, s.r[x]))
    if out is not None:
        for x in d["df"]:
            if x in s.m and not (d["kind"] == "m" and x in d["us"]): out.append(("SRC", d, x, s.m[x]))
        for x in d["df"] + d["us"]:
            if x in s.l: out.append(("LD", d, x, s.l[x]))
    if d["kind"] == "v":
        for t in (s.w, s.r):
            for k in list(t):
                if t[k][1] == d["cls"] or STRICT and t is s.r: t[k] = (t[k][0] + d["n"], t[k][1])      # WAR: vector instructions start in order and read at their start, so every younger one counts
                if t[k][0] > CAP: del t[k]                                # older than any queue of the hardware (guess), not reported
        for x in d["us"]:
            if d["df"] or not STRICT: s.r[x] = (0, d["cls"])                  # an instruction without a VGPR result (readlane, compare) reads at its issue, a load needs more than 60 clocks
        for x in d["df"]: s.w[x] = (0, d["cls"]); s.l.pop(x, None); s.p.add(x)
    else:
        s.m = {k: (v[0] + 1, v[1], v[2] + (v[1] == d["cnt"])) for k, v in s.m.items() if v[0] < 64}
        s.l = {k: (v[0], v[1] + (v[0] == d["cnt"])) for k, v in s.l.items()}
        for x in d["us"]: s.m[x] = (0, d["cnt"], 0)
        for x in d["df"]: s.l[x] = (d["cnt"], 0)
def check(f, I=None):
    I = I or parse(f); at = {d["a"]: i for i, d in enumerate(I)}; lead = {0} | {at[d["tgt"]] for d in I if d["tgt"] in at} | {i + 1 for i, d in enumerate(I) if d["op"].startswith("s_cbranch") or d["op"] in ("s_branch", "s_endpgm")}; lead = sorted(x for x in lead if x < len(I)); end = dict(zip(lead, lead[1:] + [len(I)])); st = {0: S()}; todo = [0]
    def run(b, out):
        s = st[b].copy()
        for i in range(b, end[b]): step(s, I[i], out)
        l = I[end[b] - 1]; nx = []
        if l["op"] == "s_branch": nx = [at.get(l["tgt"])]
        elif l["op"].startswith("s_cbranch"): nx = [at.get(l["tgt"]), end[b]]
        elif l["op"] != "s_endpgm": nx = [end[b]]
        return s, [x for x in nx if x is not None and x < len(I)]
    n = 0
    while todo:
        b = todo.pop(); s, nx = run(b, None); n += 1; assert n < 20000, "no fixpoint"
        for x in nx:
            if x not in st: st[x] = s.copy(); todo.append(x)
            elif st[x].join(s): todo.append(x)
    out = []
    for b in lead:
        if b in st: run(b, out)
    return I, out
if __name__ == "__main__":
    for d in sys.argv[1:]:
        I, out = check(d + "/asm.dis"); c = collections.Counter(o[0] for o in out); print("== %s: %d instructions, %s" % (d, len(I), dict(c) or "clean"))
        seen = set()
        for k, x, r, age in sorted(out, key=lambda o: (o[0], o[1]["a"])):
            if (k, x["a"]) in seen: continue
            seen.add((k, x["a"]))
            if sum(1 for q in seen if q[0] == k) <= int(__import__("os").environ.get("N", 12)): print("   %-3s %05x v%d age %s  %s %s" % (k, x["a"], r, age, x["op"], x["arg"][:70]))
