#!/bin/bash
# CPU only. Two passes: the second one prefetches exactly the code of each kernel in libwin.so.
# librest_remap.so (b8167aa48fdc) is pinned read-only and verified without rebuilding.
set -euo pipefail
cd "$(dirname "$0")"
F=(-x hip --offload-arch=gfx1250 -std=c++20 -O3 -fPIC -shared -mllvm -amdgpu-kernarg-preload-count=20)
CC=/opt/rocm/llvm/bin/clang++
REST_SHA=b8167aa48fdcebd33421853e2cde4b7305e95cce115820827c088ccdf21f04a5
echo "$REST_SHA  librest_remap.so" | sha256sum -c --status
size() { bash -c 'd=$(mktemp -d); cp '"$1"' $d/x.so; cd $d; /opt/rocm/llvm/bin/llvm-objdump --offloading x.so >/dev/null; /opt/rocm/llvm/bin/llvm-readelf -sW *gfx1250*' | awk '$4=="FUNC"{print $8,$3}'; }
echo 'constexpr int window_lines=1, decide_lines=1;' >lines.h
$CC "${F[@]}" ${EXTRA_FLAGS:-} win.hip -o libwin.so
sizes=$(size libwin.so)
w=$(echo "$sizes" | awk '/k_window/{print int(($2+300)/128);exit}')
d=$(echo "$sizes" | awk '/k_decide_remap/{print int(($2+300)/128);exit}')
for try in 1 2 3 4 5 6; do
  echo "constexpr int window_lines=$w, decide_lines=$d;" >lines.h
  $CC "${F[@]}" ${EXTRA_FLAGS:-} win.hip -o libwin.so
  bad=0
  python3 -B pflines.py $PWD/libwin.so >win.pf || true
  grep -q 'PAST THE END.*k_window' win.pf && { w=$((w-1)); bad=1; }
  grep -q 'PAST THE END.*k_decide_remap' win.pf && { d=$((d-1)); bad=1; }
  [ $bad = 0 ] && break
done
[ $bad = 0 ]; cat lines.h win.pf
python3 -B pflines.py $PWD/librest_remap.so >rest_remap.pf
cat rest_remap.pf
bash -c "d=\$(mktemp -d); cp libwin.so \$d/x.so; cd \$d; /opt/rocm/llvm/bin/llvm-objdump --offloading x.so >/dev/null; f=\$(ls *gfx1250*); /opt/rocm/llvm/bin/llvm-objdump -d --mcpu=gfx1250 \$f >$PWD/win.s; /opt/rocm/llvm/bin/llvm-readelf -n \$f >$PWD/win.notes"
grep -hE '\.name: +_Z|vgpr_count|sgpr_count|spill|group_segment|private_segment_fixed|kernarg_segment_size|wavefront_size|max_flat' win.notes rest_remap.notes
