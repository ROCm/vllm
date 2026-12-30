#!/usr/bin/env bash
# prepare-host.sh check | set     on the host (not in a container), with sudo, while nothing runs on the GPUs
#   check   says what is not ready, changes nothing; exit code 1 if something is missing
#   set     sets two memory settings of Linux; run it after every restart. The GPU-to-GPU links are set by the operator of the rack: `check` says whether they are
set -u; F=ffffffffffffffffff; w=0; G(){ ls -d /sys/bus/pci/devices/*/ualink 2>/dev/null | xargs -rn1 dirname; }
case ${1:-} in check|set) ;; *) sed -n '2,/^set -u/p' "$0" | grep '^#' | cut -c3-; exit 2;; esac
[ -e /sys/module/amdgpu ] || { echo "FAIL the GPU driver is not loaded: sudo modprobe amdgpu"; exit 1; }
[ "$(G | wc -l)" = 4 ] || { echo "FAIL $(G | wc -l) GPUs found, 4 are needed"; w=1; }
if [ "$1" = set ]; then
  for d in $(G); do [ "$(awk '{print int($1/2^30)}' "$d/mem_info_vram_used")" -lt 4 ] || { echo "FAIL $(basename "$d") is in use: nothing changed"; exit 2; }; done
  sudo sysctl -q vm.compaction_proactiveness=0 kernel.numa_balancing=0; sleep 2
fi
for d in $(G); do m=$(cat "$d/ualink/station_lane_en_bitmap"); [ "$m" = $F ] && echo "ok   $(basename "$d") links" || { echo "FAIL $(basename "$d") links are not set up: all GPU links must be switched on (lane mask $F, now '${m:-empty}'): the operator of the rack does that"; w=1; }; done
for k in vm.compaction_proactiveness kernel.numa_balancing; do v=$(sysctl -n $k); [ "$v" = 0 ] && echo "ok   $k = 0" || echo "warn $k = $v (0 is recommended)"; done
echo "     driver $(cat /sys/module/amdgpu/version 2>/dev/null || echo '(kernel)'), $(awk '/MemTotal/{printf "%d GB", $2/1e6}' /proc/meminfo) of memory"; exit $w
