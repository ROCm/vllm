// K3.1 MQA prefill logits, MXFP4 q x k. 8 query rows per group, 2 per wave, one 256-key tile shared by the 4 waves.
// The tile loop is assembler with fixed registers (loop.inc, written by gen_pf.py): its instruction order decides the speed. Step (g, t): keys 64 g + 4 n + t. Two FP4 32x16x128 products,
// 16 cvt_pk (relu = clamp, |s| <= 1), one sparse f16 product over both rows.
#include <hip/hip_runtime.h>
#include <stdint.h>
typedef int   v4i  __attribute__((ext_vector_type(4)));
typedef int   v8i  __attribute__((ext_vector_type(8)));
typedef int   v16i __attribute__((ext_vector_type(16)));
typedef float v2f  __attribute__((ext_vector_type(2)));
typedef float v8f  __attribute__((ext_vector_type(8)));
typedef float v16f __attribute__((ext_vector_type(16)));
#define DI __device__ __forceinline__
#define AS3 __attribute__((address_space(3)))
#define RFL(x) __builtin_amdgcn_readfirstlane(x)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wundefined-inline"
__device__ void ll_wait_tensor(short) __asm("llvm.amdgcn.s.wait.tensorcnt");
__device__ void ll_wait_ds(short) __asm("llvm.amdgcn.s.wait.dscnt");
#pragma clang diagnostic pop
template <int PI> DI int g1w0() { return PI ? (int)((1u << 20) | ((unsigned)PI << 22) | (3u << 25)) : 0; }
#include <utility>
typedef int v2i __attribute__((ext_vector_type(2))); typedef unsigned v16u __attribute__((ext_vector_type(16))); typedef float v4f __attribute__((ext_vector_type(4)));
typedef int v8iu __attribute__((ext_vector_type(8), aligned(4))); typedef __fp16 v2h __attribute__((ext_vector_type(2))); typedef __fp16 v16h __attribute__((ext_vector_type(16))); typedef __fp16 v32h __attribute__((ext_vector_type(32)));
#define G1 __attribute__((address_space(1)))
#define AS4 __attribute__((address_space(4)))
#define SB() __builtin_amdgcn_sched_barrier(0)
#define CB() asm volatile("" ::: "memory")
DI void bsig()  { CB(); __builtin_amdgcn_s_barrier_signal(-1); CB(); }
DI void bwait() { CB(); __builtin_amdgcn_s_barrier_wait(-1); CB(); }
enum { KROW = 272, KSZ = 64 * KROW, SOFF = KSZ, FOFF = KSZ + 1024, STG = KSZ + 2048, WOFF = 2 * STG, LDSZ = WOFF + 1024 };
struct Args {
    const char *q, *qs, *kv, *kvs, *w; const int *cs, *ce; char* out;
    int64_t sq_s, sq_h, sw_s, sw_h, so_s;   // bytes
    int nq, nk, nblk, groups, launch, size, splits;   // groups: for equal shares. launch, size, splits: see k_pf
};
// like tdm2d, but only nrow rows / ncol bytes exist: the rest of the tile is zero
template <int PI> DI void tdm2c(uint32_t lds, uint64_t ga, uint32_t rowb, uint32_t rows, uint32_t stride, uint32_t ncol, uint32_t nrow) {
    v4i g0 = {1, (int)lds, (int)(uint32_t)ga, (int)(((uint32_t)(ga >> 32) & 0x01FFFFFFu) | (2u << 30))};
    v8i g1 = {g1w0<PI>(), (int)(ncol << 16), (int)((ncol >> 16) | (nrow << 16)), (int)((nrow >> 16) | (rowb << 16)), (int)rows, (int)stride, 1 << 16, 0};
    v4i z = {0, 0, 0, 0}; v8i z8 = {0, 0, 0, 0, 0, 0, 0, 0};
    __builtin_amdgcn_tensor_load_to_lds(g0, g1, z, z, z8, 0);
}
DI int max4(uint32_t x) { return max(max(x & 255u, (x >> 8) & 255u), max((x >> 16) & 255u, x >> 24)); }

#define CLOBBERS "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v48", "v49", "v50", "v51", "v52", "v53", "v54", "v55", "v56", "v57", "v58", "v59", "v60", "v61", "v62", "v63", "v64", "v65", "v66", "v67", "v68", "v69", "v70", "v71", "v72", "v73", "v74", "v75", "v76", "v77", "v78", "v79", "v80", "v81", "v82", "v83", "v84", "v85", "v86", "v87", "v88", "v89", "v90", "v91", "v92", "v93", "v94", "v95", "v96", "v97", "v98", "v99", "v100", "v101", "v102", "v103", "v104", "v105", "v106", "v107", "v108", "v109", "v110", "v111", "v112", "v113", "v114", "v115", "v116", "v117", "v118", "v119", "v120", "v121", "v122", "v123", "v124", "v125", "v126", "v127", "v128", "v129", "v130", "v131", "v132", "v133", "v134", "v135", "v136", "v137", "v138", "v139", "v140", "v141", "v142", "v143", "v144", "v145", "v146", "v147", "v148", "v149", "v150", "v151", "v152", "v153", "v154", "v155", "v156", "v157", "v158", "v159", "v160", "v161", "v162", "v163", "v164", "v165", "v166", "v167", "v200", "v201", "v202", "v203", "v204", "v205", "v206", "v207", "v208", "v209", "v210", "v211", "v222", "v223", "v224", "v225", "v226", "v227", "v228", "v229", "v231", "v232", "v233", "v234", "v235"
// Code prefetch, PFL lines of 128 B from the start of the kernel: after other kernels have replaced the instruction cache a launch costs 3 us more.
// The number must not reach past the end of the kernel (kda_decode/core/pflines.py checks it). MODE bit 24 allows prefetches.
enum { PFL = 149 };
template <int CL> DI void code_prefetch() {
    if constexpr (CL > 0) {
    asm volatile("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 24, 1), 1"); asm volatile("s_prefetch_inst_pc_rel 0, null, %0" :: "n"(CL > 32 ? 31 : CL - 1));
    if constexpr (CL > 32) asm volatile("s_prefetch_inst_pc_rel 0x1000, null, %0" :: "n"(CL > 64 ? 31 : CL - 33));
    if constexpr (CL > 64) asm volatile("s_prefetch_inst_pc_rel 0x2000, null, %0" :: "n"(CL > 96 ? 31 : CL - 65));
    if constexpr (CL > 96) asm volatile("s_prefetch_inst_pc_rel 0x3000, null, %0" :: "n"(CL > 128 ? 31 : CL - 97));
    if constexpr (CL > 128) asm volatile("s_prefetch_inst_pc_rel 0x4000, null, %0" :: "n"(CL - 129));
    }
}
template <int N> DI int right(int x) { return __builtin_amdgcn_update_dpp(0, x, 0x110 + N, 0xf, 0xf, true); }   // from N lanes before, 0 in front of the first of 16
DI int sum_to(int x) {   // sum over the lanes up to this one
    x += right<1>(x); x += right<2>(x); x += right<4>(x); x += right<8>(x);
    const int lower = __builtin_amdgcn_permlanex16(0, x, 0xffffffff, 0xffffffff, true, false); return (threadIdx.x & 16) ? x + lower : x;
}
// Windows of different length (several prompts): a block with x tiles beyond its first gets 1 + floor(x r) pieces, r the same for all blocks, so no piece is much longer than 1 / r tiles. The pieces must fit into the groups of the
// round: four values of r are laid out side by side and the largest that fits is taken. The last one always fits, sum floor(x E / X) <= E. Every group makes the same tables with the same arithmetic, so each piece is taken once.
// False: no piece for this group. All waves of a group get the same answer. Model of it: cover.py
DI bool cut(const Args& a, int groups, int places, int g, int lane, int wv, AS3 int* tab, int& block, int& y, int& pieces) {   // tab: 4 tables for 1,024 blocks, pieces summed from the start of each 32 blocks, and 128 sums behind them
    const G1 int *cs = (const G1 int*)a.cs, *ce = (const G1 int*)a.ce; const int V = (a.nblk + 31) >> 5; int lo[8], hi[8], x[8], own = 0;   // wave w has the vectors w, w + 4, ... of 32 blocks
    AS3 int* const part = tab + 4096;
    _Pragma("clang loop unroll(full)") for (int j = 0; j < 8; ++j) if (wv + 4 * j < V) { const int i = min((wv + 4 * j) * 32 + lane, a.nblk - 1) * 8; lo[j] = cs[i]; hi[j] = ce[min(i + 7, a.nq - 1)]; }
    _Pragma("clang loop unroll(full)") for (int j = 0; j < 8; ++j) if (wv + 4 * j < V) { x[j] = (wv + 4 * j) * 32 + lane < a.nblk ? max((hi[j] - (lo[j] & ~63) + 255) >> 8, 1) - 1 : 0; own += x[j]; }
    part[wv * 32 + lane] = own;
    CB(); ll_wait_ds(0); bsig(); bwait();
    const int X = __builtin_amdgcn_readlane(sum_to(part[lane] + part[32 + lane] + part[64 + lane] + part[96 + lane]), 31);
    groups = min(groups, X + a.nblk < 24 * places ? places : 2 * places);   // one round of groups, two from 24 tiles per place (measured). The host only knows a bound of the work
    const int extra = min(groups - a.nblk, X);
    float r[4]; _Pragma("clang loop unroll(full)") for (int q = 0; q < 4; ++q) r[q] = X ? min(1.f, ((float)extra + (float)a.nblk * (q == 0 ? .6f : q == 1 ? .45f : q == 2 ? .25f : 0.f)) / (float)X) * (q == 3 ? 0.999999f : 1.f) : 0.f;
    _Pragma("clang loop unroll(full)") for (int j = 0; j < 8; ++j) if (wv + 4 * j < V) { const int i = (wv + 4 * j) * 32 + lane; _Pragma("clang loop unroll(full)") for (int q = 0; q < 4; ++q) tab[q * 1024 + i] = sum_to(i < a.nblk ? 1 + (int)((float)x[j] * r[q]) : 0); }
    CB(); ll_wait_ds(0); bsig(); bwait();
    int all, upto, n;
    for (int q = 0;; ++q, tab += 1024) { all = lane < V ? tab[lane * 32 + 31] : 0; upto = sum_to(all); n = __builtin_amdgcn_readlane(upto, 31); if (n <= groups || q == 3) break; }
    if (g >= n) return false;
    const int v = __builtin_popcount(__builtin_amdgcn_ballot_w32(lane < V && upto - all <= g)) - 1, base = __builtin_amdgcn_readlane(upto - all, v), i = v * 32 + lane, p1 = tab[i], p0 = lane ? tab[max(i - 1, 0)] : 0;
    const int l = __builtin_popcount(__builtin_amdgcn_ballot_w32(i < a.nblk && base + p0 <= g)) - 1, f = __builtin_amdgcn_readlane(p0, l);
    block = v * 32 + l; y = g - base - f; pieces = __builtin_amdgcn_readlane(p1, l) - f; return true;
}
__global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(4, 4))) void k_pf(
    const char* q, const char* qs, const char* kv, const char* kvs, const char* w, const int* cs, const int* ce, char* out, int sq_s, int sq_h, int sw_s, int sw_h, int so_s, int nq, int nk, int splits, int few, int more, unsigned inv, int size) {
    const Args a = {q, qs, kv, kvs, w, cs, ce, out, sq_s, sq_h, sw_s, sw_h, so_s, nq, nk, (nq + 7) >> 3, 0, 0, size, splits};   // 112 bytes, all preloaded into SGPRs: no read in front of the row windows
    code_prefetch<PFL>();
    // The start of a group is few clocks of work, but every instruction waits behind the products of the other waves of the SIMD: it goes first. In the loop the priority falls with the tiles left
    // (n / 2, n / 4, n / 8): the hardware prefers the oldest wave, so the waves of a SIMD would end one after the other. No wave polls, so none can wait for one that does not run
    __builtin_amdgcn_s_setprio(3);
    __shared__ __align__(16) char lds[LDSZ];
    AS3 char* const L = (AS3 char*)lds;
    const uint32_t L0 = (uint32_t)(uintptr_t)L;
    const int lane = threadIdx.x & 31, wv = RFL(threadIdx.x >> 5);
    // Group g is piece y of a block. Windows of about the same length: every block has `few` pieces, the first `more` blocks (from the last rows, the longest windows) one more. inv = 2^32 / nblk + 1: exact while groups * blocks < 2^32
    const int g = blockIdx.x; int y = (int)(((uint64_t)(unsigned)g * inv) >> 32), x = g - y * a.nblk, pieces = few + (x < more), row0 = (a.nblk - 1 - x) * 8, us, ue;
    const AS4 int *starts = (const AS4 int*)a.cs, *ends = (const AS4 int*)a.ce;
    const auto window = [&]() {   // all keys that a row of this block sees
        us = a.nk; ue = 0; v8i s, e; const int nr = min(8, a.nq - row0);
        if (nr == 8) { s = *(const AS4 v8iu*)(starts + row0); e = *(const AS4 v8iu*)(ends + row0); }
        else for (int r = 0; r < 8; ++r) { const int rr = min(row0 + r, a.nq - 1); s[r] = starts[rr]; e[r] = r < nr ? ends[rr] : 0; }   // rows past the end: empty
        for (int r = 0; r < 8; ++r) { const int s0 = max(s[r], 0), e0 = min(e[r], a.nk); if (e0 > s0) { us = min(us, s0); ue = max(ue, e0); } }
        us = min(us, ue) & ~63;
    };
    const bool uneven = starts[0] != starts[a.nq - 1];   // the rows belong to several prompts. Rows of one prompt: equal shares are best, also while its window grows
    window();
    // Several prompts: size < 0 shares the groups out by the work, `splits` is then the number of groups that run at once (the table is in slot 1 of the tiles, free until the loop, and has room for 1,024 blocks), size > 0 cuts pieces of `size` tiles.
    // The launch then has `splits` groups per block, enough for the longest window of a row and more than equal shares need. A block with rows of two prompts can be longer: it gets longer pieces. 0: equal shares
    const bool fixed = uneven && size > 0;
    if (__builtin_expect(uneven && size < 0, 0)) {
        int block; if (!cut(a, few * a.nblk + more, splits, g, lane, wv, (AS3 int*)(L + STG), block, y, pieces)) return;
        row0 = block * 8; window();
    } else if (y >= pieces && !fixed) return;
    const int r0 = row0 + 2 * wv;
    // Equal shares cover the window of this block, the longer ones first
    const int nt = (ue - us + 255) >> 8, q_ = RFL((int)((unsigned)(nt & 0x1FFFFF) / (unsigned)(pieces & 0x1FFFFF))), rest = nt - q_ * pieces, each = !fixed || nt <= size * splits ? size : (int)((unsigned)(nt + splits - 1) / (unsigned)splits),
        t0 = fixed ? y * each : y * q_ + min(y, rest), n = fixed ? min(each, nt - t0) : q_ + (y < rest);
    if (n <= 0) return;
    const int k0 = us + t0 * 256;
    const auto load_tile = [&](int st, int T) -> int {   // this wave's quarter of a tile, 64 keys
        const int key = k0 + T * 256 + wv * 64, left = a.nk - key;
        if (left <= 0) return 0;
        const uint32_t base = L0 + st * STG;
        tdm2c<5>(base + wv * 16 * KROW, (uint64_t)a.kv + (uint64_t)key * 64, 256, 16, 256, 256, min((left + 3) >> 2, 16));
        tdm2c<0>(base + SOFF + wv * 256, (uint64_t)a.kvs + (uint64_t)key * 4, 256, 1, 256, min(left * 4, 256), 1);
        return 2;
    };
    load_tile(0, 0);
    // query side: scales relative to the largest of a head, |s| <= 128 * 36 * 2^-13 < 1; weights by row normalized, split into hi + lo f16
    v16i aq[2]; int sa[2]; float osc[2];
    AS3 char* const scr = L + WOFF + wv * 256;
    _Pragma("clang loop unroll(full)") for (int r = 0; r < 2; ++r) {
        const int64_t rc = min(r0 + r, a.nq - 1);
        const G1 char* qp = (const G1 char*)a.q + rc * a.sq_s;
        v4i x[4];
        _Pragma("clang loop unroll(full)") for (int v = 0; v < 4; ++v) x[v] = *(const G1 v4i*)(qp + ((lane & 15) + (v >= 2 ? 16 : 0)) * a.sq_h + ((lane >> 4) + (v & 1) * 2) * 16);
        _Pragma("clang loop unroll(full)") for (int v = 0; v < 4; ++v) _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) aq[r][v * 4 + j] = x[v][j];
        const uint32_t s = *(const G1 uint32_t*)((const G1 char*)a.qs + (rc * 32 + lane) * 4);
        const int mx = max4(s);
        uint32_t q = 0; for (int j = 0; j < 4; ++j) q |= (uint32_t)max((int)((s >> (8 * j)) & 255) - mx + 114, 0) << (8 * j);
        sa[r] = q;
        float w = *(const G1 float*)((const G1 char*)a.w + rc * a.sw_s + lane * a.sw_h) * __builtin_bit_cast(float, min(mx + 13, 254) << 23);
        const uint32_t wb = __builtin_bit_cast(uint32_t, w) & 0x7fffffffu;
        uint32_t mb = wb;
        mb = max(mb, (uint32_t)__builtin_amdgcn_update_dpp((int)mb, (int)mb, 0x128, 0xf, 0xf, true)); mb = max(mb, (uint32_t)__builtin_amdgcn_update_dpp((int)mb, (int)mb, 0x124, 0xf, 0xf, true));
        mb = max(mb, (uint32_t)__builtin_amdgcn_update_dpp((int)mb, (int)mb, 0x122, 0xf, 0xf, true)); mb = max(mb, (uint32_t)__builtin_amdgcn_update_dpp((int)mb, (int)mb, 0x121, 0xf, 0xf, true));
        mb = max(mb, (uint32_t)__builtin_amdgcn_permlanex16((int)mb, (int)mb, 0x76543210, 0xfedcba98, false, false));
        const int rexp = max((int)(mb >> 23), 1);
        osc[r] = __builtin_bit_cast(float, rexp << 23);
        w *= __builtin_bit_cast(float, (254 - rexp) << 23);
        const __fp16 hi = (__fp16)w, lo = (__fp16)(w - (float)hi);
        *(AS3 __fp16*)(scr + r * 128 + lane * 2) = hi; *(AS3 __fp16*)(scr + r * 128 + 64 + lane * 2) = lo;
    }
    ll_wait_ds(0); CB();
    // sparse A: rows m % 8 = hi t0, hi t1, lo t0, lo t1, hi t2, hi t3, lo t2, lo t3; m < 8 is row r0, else r0 + 1
    v8i aw[4]; for (int t = 0; t < 4; ++t) aw[t] = (v8i)(0);
    const int m = lane & 15, ha = lane >> 4, slot = m & 7, ts = (slot & 1) + ((slot & 4) >> 1);
    _Pragma("clang loop unroll(full)") for (int u = 0; u < 8; ++u) {
        const int h = (u < 4 ? 0 : 16) + ha * 8 + ((2 * u) & 7), v = *(AS3 const int*)(scr + (m >> 3) * 128 + ((slot >> 1) & 1) * 64 + h * 2);
        _Pragma("clang loop unroll(full)") for (int t = 0; t < 4; ++t) aw[t][u] = t == ts ? v : 0;
    }
    const int ix = m < 8 ? 0x88888888 : 0xDDDDDDDD;
    const float oscl = lane < 16 ? osc[0] : osc[1];
    const uint32_t kb = m * KROW + ha * 16, fb = m * 16, sb_ = m * 16 + ha * 8, nb = lane * 8;
    // A row past the end is the last row once more, as rc above: same bits, written to the same place. So every wave stores whole pages in one go
    const uint32_t vo = (uint32_t)ha * (uint32_t)(r0 + 1 < a.nq ? a.so_s : 0) + m * 16;
    G1 char* const obase = (G1 char*)a.out + (int64_t)min(r0, a.nq - 1) * a.so_s + (int64_t)k0 * 4;

    const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((void*)obase, 0, 0xffffffffu, 0);
    ll_wait_tensor(0);
    {   // scales of the first tile: e8m0 of a key relative to its largest, 2^(m - 127) beside it. The loop does the same for the others
        const uint32_t p = nb + SOFF + wv * 256; const v2i rx = *(AS3 const v2i*)(L + p); const int m0 = max4(rx.x), m1 = max4(rx.y);
        *(AS3 v2i*)(L + p) = (v2i){(int)((uint32_t)rx.x - (uint32_t)(m0 - 127) * 0x01010101u), (int)((uint32_t)rx.y - (uint32_t)(m1 - 127) * 0x01010101u)};
        *(AS3 v2i*)(L + p + FOFF - SOFF) = (v2i){m0 << 23, m1 << 23};
    }
    CB(); ll_wait_ds(0); bsig(); bwait();
    // Barriers of the loop, the same number in every wave: (1) signal in step 0: this wave has read all of the tile before; wait in step 2, then its slot takes the tile behind this one.
    // (2) signal in step 13: this wave's keys (tensorcnt) and scales (dscnt) of the next tile are in LDS; wait in step 14, then its keys are read.
    const int left = a.nk - k0; const int64_t next = (int64_t)k0 + 256 + wv * 64;
    const uint64_t ka = (uint64_t)a.kv + next * 64, sa_ = (uint64_t)a.kvs + next * 4;
    const v8i g1k = {g1w0<5>(), 256 << 16, 16 << 16, 256 << 16, 16, 256, 1 << 16, 0}, g1s = {g1w0<0>(), 256 << 16, 1 << 16, 256 << 16, 1, 256, 1 << 16, 0};
    asm volatile(
#include "loop.inc"
        :: "{v[0:15]}"(aq[0]), "{v[16:31]}"(aq[1]), "{v[168:175]}"(aw[0]), "{v[176:183]}"(aw[1]), "{v[184:191]}"(aw[2]), "{v[192:199]}"(aw[3]), "{v212}"(ix), "{v213}"(sa[0]), "{v214}"(sa[1]),
           "{v215}"(L0 + kb), "{v216}"(L0 + sb_), "{v217}"(L0 + fb), "{v218}"(vo), "{v219}"(L0 + nb + wv * 256), "{v[220:221]}"((v2f){oscl, oscl}), "{v230}"(4 * m), "{s[40:43]}"(rs), "{s44}"(0), "{s45}"(n - 1),
           "{s48}"(1), "{s[52:59]}"(g1k), "{s60}"(1), "{s[64:71]}"(g1s), "{s72}"(L0 + wv * 16 * KROW), "{s73}"(L0 + SOFF + wv * 256), "{s[74:75]}"(ka), "{s[76:77]}"(sa_), "{s79}"(left),
           "{s82}"(0), "{s83}"((int)(a.nk - next)), "{s84}"(0x7f7f7f7f), "{s85}"(0x7f800000), "{s86}"(n / 2), "{s87}"(n / 4), "{s46}"(n / 8)
        : CLOBBERS, "s49", "s50", "s51", "s61", "s62", "s63", "s78", "scc", "vcc", "memory");
}
// Strides are below 2^31, blocks are 2 or more, groups are blocks or more (the wrapper sees to it)
extern "C" void launch_pf(const Args* a, hipStream_t s) {
    k_pf<<<dim3(a->launch), 128, 0, s>>>(a->q, a->qs, a->kv, a->kvs, a->w, a->cs, a->ce, a->out, (int)a->sq_s, (int)a->sq_h, (int)a->sw_s, (int)a->sw_h, (int)a->so_s, a->nq, a->nk, a->splits,
        a->groups / a->nblk, a->groups % a->nblk, (unsigned)(0x100000000ull / (unsigned)a->nblk + 1), a->size);
}
