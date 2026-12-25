# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""mk7.py > sched7.h: order of the vector instructions of one half block (4 rows, 16 values per lane), for qconv7.hip. Results go back to LDS.
Slot k runs the convolution of half block k and the SiLU of half block k - 1, so exp and rcp (one per 1.7 clk) overlap with the other vector instructions (one per 0.8 clk).
The order is fixed with a scheduling barrier after every instruction. python3 mk7.py [valu_latency trans_latency trans_spacing first_W]"""

import sys

LV, LT, SP, FW = [int(v) for v in sys.argv[1:5]] if len(sys.argv) > 4 else (6, 9, 3, 24)


def slot(name, cur, old, yn, yo, z, raw, first_w, act=True, conv=True, base=0, late=0):
    """Emit the schedule. cur / old: wide rows of this and the last half block, yn / yo: their results, z: packed output, raw: first raw row, base: row offset of the stores"""
    ops = {}  # name -> (kind, text, predecessors)
    X = lambda i, s: (
        ("%s[%d]" % (old, 2 * (i + 1) + s), None)
        if i < 3
        else ("%s[%d]" % (cur, 2 * (i - 3) + s), "W%d" % (2 * (i - 3) + s))
    )
    if act:
        for j in range(8):
            ops["S%d" % j] = ("v", "Q[%d] = %s[%d] * 1.44269504089f;" % (j, yo, j), [])
            for c in "xy":
                ops["E%d%s" % (j, c)] = (
                    "t",
                    "Q[%d].%s = __builtin_amdgcn_exp2f(-Q[%d].%s);" % (j, c, j, c),
                    ["S%d" % j],
                )
                ops["R%d%s" % (j, c)] = (
                    "t",
                    "Q[%d].%s = __builtin_amdgcn_rcpf(Q[%d].%s);" % (j, c, j, c),
                    ["A%d" % j],
                )
            ops["A%d" % j] = ("v", "Q[%d] += 1.0f;" % j, ["E%dx" % j, "E%dy" % j])
            ops["U%d" % j] = (
                "v",
                "%s[%d] = %s[%d] * Q[%d];" % (yo, j, yo, j, j),
                ["R%dx" % j, "R%dy" % j],
            )
            ops["C%d" % j] = (
                "v",
                "Z[%d].%s = pk(%s[%d]);" % (j >> 1, "xy"[j & 1], yo, j),
                ["U%d" % j],
            )
        for r in (0, 2):
            ops["T%d" % r] = (
                "m",
                "PUT(%s, %d, Z[%d], Z[%d]);" % (z, r, r, r + 1),
                ["C%d" % (2 * r + i) for i in range(4)],
            )
    if conv:
        for j in range(8):
            i, s = j >> 1, j & 1
            ws = "ab"[s]
            ops["W%d" % j] = (
                "v",
                "%s[%d] = wide2(r[%d].%s, hm);" % (cur, j, raw + i, "xy"[s]),
                [],
            )
            x, d = X(i, s)
            ops["M%d" % j] = (
                "v",
                "%s[%d] = w0%s * %s;" % (yn, j, ws, x),
                [d] if d else [],
            )
            last = "M%d" % j
            for k in (1, 2, 3):
                x, d = X(i + k, s)
                n = "F%d_%d" % (k, j)
                ops[n] = (
                    "v",
                    "%s[%d] = fma2(w%d%s, %s, %s[%d]);" % (yn, j, k, ws, x, yn, j),
                    [last] + ([d] if d else []),
                )
                last = n
    lat = lambda n: LT if ops[n][0] == "t" else LV
    succ = {n: [] for n in ops}
    for n, o in ops.items():
        for p in o[2]:
            succ[p].append(n)
    pr = {}

    def prio(n):
        if n not in pr:
            pr[n] = lat(n) + max([prio(q) for q in succ[n]], default=0)
        return pr[n]

    for n in ops:
        prio(n)
    pos, order, last_t, todo = {}, [], -99, dict(ops)
    while todo:
        p = len(order)

        def ready(n):
            t = max(
                [pos[q] + lat(q) for q in todo[n][2]]
                if all(q in pos for q in todo[n][2])
                else [10**9],
                default=0,
            )
            return max(t, first_w if n[0] == "W" else 0)

        rd = {n: ready(n) for n in todo}
        now = [n for n in todo if rd[n] <= p]
        tr = [n for n in now if todo[n][0] == "t"]
        va = [n for n in now if todo[n][0] != "t"]
        # keep trans instructions apart as long as others are ready
        if tr and (p - last_t >= SP or not va):
            n = max(tr, key=lambda n: (pr[n], -list(ops).index(n)))
        elif va:
            n = max(va, key=lambda n: (pr[n], -list(ops).index(n)))
        else:
            n = min(todo, key=lambda n: (rd[n], -pr[n]))
        if ops[n][0] == "t":
            last_t = p
        pos[n] = p
        order.append(n)
        del todo[n]
    # report
    st = sum(
        max(0, max([pos[q] + lat(q) for q in ops[n][2]], default=0) - pos[n])
        for n in ops
    )
    sys.stderr.write(
        "%s: %d instructions, %d trans, sum of latency violations %d\n   %s\n"
        % (name, len(order), sum(ops[n][0] == "t" for n in order), st, " ".join(order))
    )
    if late:
        order.insert(late, "L")
        ops["L"] = (
            "m",
            "UNROLL for (int i = 4; i < 8; ++i) r[i] = ldl(a + i * P);",
            [],
        )  # raw rows of the next half block
    print("#define %s \\" % name)
    print(" \\\n".join("    %s sb();" % ops[n][1] for n in order))
    print()


print("// generated by mk7.py %d %d %d %d" % (LV, LT, SP, FW))
slot("SLOT_A", "NA", "NB", "YA", "YB", "ao", 0, FW, late=62)
slot("SLOT_B", "NB", "NA", "YB", "YA", "an", 4, 0)
slot("ACT_A", "NB", "NA", "YB", "YA", "an", 4, 0, conv=False)
slot("ACT_B", "NA", "NB", "YA", "YB", "ao", 4, 0, conv=False)
