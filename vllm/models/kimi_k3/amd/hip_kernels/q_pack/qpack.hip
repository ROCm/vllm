// k3_mla_640_q_pack for gfx1250: BF16 NoPE [n, 512] and RoPE [n, 64] -> records of 640 bytes: 512 + 64 FP8 (E4M3), a scale (UE8M0) per 64 values, each written twice, zeros.
// Every workgroup is one wave with its own range of records: no LDS, no barriers, nothing shared between waves, no loops.
// A batch has 4 records: 8 loads of 512 B (NoPE, 8 lanes = one group of 64 values) and one load of the 4 RoPE parts (8 lanes per record). A wave has N batches, all loads first.
// Stores are whole 128-byte lines with the non-temporal hint.
// Scale of a group: exponent of the largest |x|, rounded up from 1.75 on, minus 8. The conversion instruction gives the bytes of the Triton kernel for every finite value and scale (all 2^16 values checked).
// If a value of the batch is NaN, inf or at least 1.75 * 2^127, `odd` follows the Triton kernel: NaN does not count for the scale, scale 254 gives signed zeros, inf and NaN give ff.
#include "sk.h"
struct Args { const char* nope; const char* rope; char* out; int64_t rope_stride; int records; };       // rope_stride in bytes
typedef int v2i __attribute__((ext_vector_type(2)));
typedef __bf16 v8b __attribute__((ext_vector_type(8)));
typedef __amdgpu_buffer_rsrc_t R;
constexpr int B = 4;                                                                                       // records per batch
DI R mk(const char* p) { return __builtin_amdgcn_make_buffer_rsrc((void*)p, 0, 0xffffffffu, 0); }
DI v4u ld(R r, uint32_t v, int s) { return __builtin_bit_cast(v4u, __builtin_amdgcn_raw_buffer_load_b128(r, v, s, 1)); }
DI uint32_t pmax(uint32_t a, uint32_t b) { uint32_t r; asm("v_pk_max_u16 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b)); return r; }
template <int C> DI uint32_t dppx(uint32_t v) { return (uint32_t)__builtin_amdgcn_mov_dpp((int)v, C, 0xf, 0xf, true); }
template <uint32_t S> DI uint32_t dpp8(uint32_t v) { return __builtin_amdgcn_mov_dpp8(v, S); }
constexpr uint32_t sel8(int a, int b, int c, int d, int e, int f, int g, int h) { return a | b << 3 | c << 6 | d << 9 | e << 12 | f << 15 | g << 18 | (uint32_t)h << 21; }
DI uint32_t max8(uint32_t m) { m = umax(m, dppx<0x161>(m)); m = umax(m, dppx<0x162>(m)); return umax(m, dppx<0x164>(m)); }        // over the 8 lanes: xor 1, 2, 4
// largest |x| of the 64 values of 8 lanes, as BF16 bits. NaN counts as the largest.
DI uint32_t top(v4u x) { const uint32_t m = pmax(pmax(x[0] & 0x7fff7fffu, x[1] & 0x7fff7fffu), pmax(x[2] & 0x7fff7fffu, x[3] & 0x7fff7fffu)); return max8(umax(m & 0xffffu, m >> 16)); }
DI uint32_t scale_of(uint32_t m) { const uint32_t e = (m + 0x20) >> 7; return e > 8 ? e - 8 : 0; }        // UE8M0
DI v2u fp8(v4u x, uint32_t e) { return __builtin_bit_cast(v2u, __builtin_amdgcn_cvt_scalef32_pk8_fp8_bf16(__builtin_bit_cast(v8b, x), u2f(e << 23))); }
DI void odd(v4u x, uint32_t& e, v2u& f) {
    uint32_t m = 0, some = 0; v2u z = {0, 0};
    UNROLL for (int i = 0; i < 8; ++i) {
        const uint32_t v = x[i >> 1] >> (16 * (i & 1)), a = v & 0x7fffu; const bool nan = a > 0x7f80u;
        m = umax(m, nan ? 0u : a); some = nan ? some : 1u; z[i >> 2] |= (a >= 0x7f80u ? 0xffu : (v >> 8) & 0x80u) << (8 * (i & 3));
    }
    m = max8(m); some = max8(some); const bool big = some == 0 || m >= 0x7f60u; e = big ? 254u : scale_of(m); const v2u n = fp8(x, e); f[0] = big ? z[0] : n[0]; f[1] = big ? z[1] : n[1];
}
template <int N> KERNEL void k_qpack(Args a) {
    const int l = LANE, r0 = GROUP * (N * B), left = a.records - r0; const uint32_t v16 = l * 16, v8 = l * 8, rec = l >> 3, in8 = l & 7;       // left > 0
    // the last wave may have fewer records: the missing ones are read from its last record and not written
    v4u x[N][2 * B], p[N]; const R n = mk(a.nope + (int64_t)r0 * 1024), o = mk(a.out + (int64_t)r0 * 640); const char* const rope = a.rope + (int64_t)r0 * a.rope_stride + in8 * 16;
    UNROLL for (int b = 0; b < N; ++b) {
        UNROLL for (int r = 0; r < B; ++r) { const int q = imin(b * B + r, left - 1); x[b][2 * r] = ld(n, v16, q * 1024); x[b][2 * r + 1] = ld(n, v16, q * 1024 + 512); }
        p[b] = gld4(rope + (int64_t)imin(b * B + (int)rec, left - 1) * a.rope_stride, 0, 0);
    }
    UNROLL for (int b = 0; b < N; ++b) if (b * B < left) {
        SB();
        uint32_t e[2 * B], ep, m = 0; v2u f[2 * B], fp;
        UNROLL for (int i = 0; i < 2 * B; ++i) { const uint32_t t = top(x[b][i]); m = umax(m, t); e[i] = scale_of(t); f[i] = fp8(x[b][i], e[i]); }
        { const uint32_t t = top(p[b]); m = umax(m, t); ep = scale_of(t); fp = fp8(p[b], ep); }
        if (__builtin_expect(ballot(m >= 0x7f60u) != 0, 0)) { UNROLL for (int i = 0; i < 2 * B; ++i) odd(x[b][i], e[i], f[i]); odd(p[b], ep, fp); }
        // last line of the records: RoPE in lanes 0 to 3, the NoPE scales in lane 4, the RoPE scale in lane 5, zeros in lanes 6 and 7
        v4u t; constexpr uint32_t EVEN = sel8(0, 2, 4, 6, 0, 2, 4, 6), ODD = sel8(1, 3, 5, 7, 1, 3, 5, 7);
        t[0] = dpp8<EVEN>(fp[0]); t[1] = dpp8<EVEN>(fp[1]); t[2] = dpp8<ODD>(fp[0]); t[3] = dpp8<ODD>(fp[1]);
        const uint32_t twice = (l & 8) ? 0x01010000u : 0x0101u;
        UNROLL for (int c = 0; c < 4; ++c) t[c] = in8 < 4 ? t[c] : 0u;
        t[0] = in8 == 5 ? ep * 0x0101u : t[0];
        UNROLL for (int r = 0; r < B; ++r) UNROLL for (int h = 0; h < 2; ++h) {                               // groups 4 h to 4 h + 3 of record r: one group per 8 lanes
            uint32_t s = e[2 * r + h] * twice; s |= dppx<0x168>(s);                                          // lanes 0 to 15: groups 0 and 1, lanes 16 to 31: groups 2 and 3
            const uint32_t w = (uint32_t)xrow((int)s), lo = r < 2 ? s : w, hi = r < 2 ? w : s; const bool me = l == r * 8 + 4;
            t[2 * h] = me ? lo : t[2 * h]; t[2 * h + 1] = me ? hi : t[2 * h + 1];
        }
        const int have = left - b * B;
        UNROLL for (int r = 0; r < B; ++r) if (r < have) UNROLL for (int h = 0; h < 2; ++h) __builtin_amdgcn_raw_buffer_store_b64(__builtin_bit_cast(v2i, f[2 * r + h]), o, v8, (b * B + r) * 640 + h * 256, 1);
        if ((int)rec < have) __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(v4i, t), o, rec * 640 + in8 * 16, (b * B) * 640 + 512, 1);
    }
}
// batches: 4-record batches per wave. lds: bytes per group, only to limit the groups per CU (0: no limit)
extern "C" void launch_qpack(const Args* a, int batches, int lds, hipStream_t st) {
    const int g = (a->records + batches * B - 1) / (batches * B);
    if (batches == 1) k_qpack<1><<<g, 32, lds, st>>>(*a); else if (batches == 2) k_qpack<2><<<g, 32, lds, st>>>(*a); else k_qpack<3><<<g, 32, lds, st>>>(*a);
}
