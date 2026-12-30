#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
d=$1; shift
test -f "$d/sm97.hip" && test -f "$d/tdm.h"
F=(-std=c++20 -O3 --offload-arch=gfx1250 -Wno-deprecated-declarations -Wno-int-to-pointer-cast -Wno-unused-value -fPIC)
(cd "$d"; hipcc "${F[@]}" -mllvm -amdgpu-expert-scheduling-mode -mllvm -amdgpu-anti-hints-for-va-vdst "$@" --cuda-device-only -S sm97.hip -o sm97.s)
python3 -B relax.py "$d/sm97.s" "$d/sm97r.s"
(cd "$d"; bash -ec '
export PATH=/opt/rocm/llvm/bin:$PATH
clang -target amdgcn-amd-amdhsa -mcpu=gfx1250 -x assembler -c sm97r.s -o sm97r.o
ld.lld -shared sm97r.o -o sm97r.co
clang-offload-bundler -type=o -bundle-align=4096 -targets=host-x86_64-unknown-linux-gnu-,hipv4-amdgcn-amd-amdhsa--gfx1250 -input=/dev/null -input=sm97r.co -output=sm97r.hipfb
hipcc "$@" --cuda-host-only -Xclang -fcuda-include-gpubinary -Xclang sm97r.hipfb -shared sm97.hip -o libsm97.so
llvm-objdump --offloading libsm97.so >off.log
cmp libsm97.so.0.hipv4-amdgcn-amd-amdhsa--gfx1250 sm97r.co
llvm-objdump -d --mcpu=gfx1250 sm97r.co > asm.dis
llvm-readelf -n sm97r.co > asm.notes
llvm-objcopy --dump-section .text=code.bin sm97r.co
' bash "${F[@]}" "$@")
