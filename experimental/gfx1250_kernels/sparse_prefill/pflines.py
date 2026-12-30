"""pflines.py LIB.so: for every kernel: code bytes, place of the first code prefetch, lines (128 B) prefetched, lines that fit before the end of the kernel."""
import os, re, shutil, subprocess, sys, tempfile, glob
B = "/opt/rocm/llvm/bin/"; S = os.environ["TMPDIR"]; bad = 0
d = tempfile.mkdtemp(dir=S); shutil.copy(sys.argv[1], d + "/x.so"); subprocess.run([B + "llvm-objdump", "--offloading", "x.so"], cwd=d, capture_output=True)
for b in glob.glob(d + "/*gfx1250*"):
    size = {}
    for l in subprocess.run([B + "llvm-readelf", "-sW", b], capture_output=True, text=True).stdout.splitlines():
        w = l.split()
        if len(w) >= 8 and w[3] == "FUNC": size[w[7]] = (int(w[1], 16), int(w[2], 0))
    name, start, first, end = None, 0, None, 0
    def flush():
        global bad
        if name is None: return
        sz = size[name][1]; fit = (sz - first) // 128 if first is not None else 0; over = end > sz; bad += over
        print("%-7d B first prefetch at %-5s covers to %-6d lines %-4d fit %-4d %s %s" % (sz, first, end, (end - first) // 128 if first is not None else 0, fit, "PAST THE END" if over else "ok", name[:70]))
    for l in subprocess.run([B + "llvm-objdump", "-d", "--mcpu=gfx1250", b], capture_output=True, text=True).stdout.splitlines():
        m = re.match(r"([0-9a-f]+) <(\S+)>:", l)
        if m:
            if m[2] in size: flush(); name, start, first, end = m[2], int(m[1], 16), None, 0
            continue
        if "s_prefetch_inst_pc_rel" in l:
            a = int(re.search(r"// ([0-9A-Fa-f]+):", l)[1], 16) - start + 8; o, _, n = [x.strip() for x in l.split("//")[0].split("s_prefetch_inst_pc_rel")[1].split(",")]
            a += int(o, 0); first = a if first is None else min(first, a); end = max(end, a + (int(n, 0) + 1) * 128)
    flush()
sys.exit(1 if bad else 0)
