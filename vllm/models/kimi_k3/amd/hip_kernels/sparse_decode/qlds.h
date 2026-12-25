// BF16 queries [R, rows, 96 / R, 576] packed inside the kernel: the same bytes as k3_mla_640_q_pack (arithmetic of hip_kernels/q_pack), written to the LDS records that the packed queries are fetched to.
// A record in LDS: 5 parts of 128 bytes, 144 bytes apart, PITCH bytes per head: 512 + 64 FP8, then a scale per 64 values, each written twice.
// A wave packs 8 heads per slot of 32 heads. A batch has 4 heads: 8 loads of 512 bytes (8 lanes = 64 values) and one load of the 4 RoPE parts.
DI uint32_t qmax(uint32_t a, uint32_t b) { return a > b ? a : b; }
DI uint32_t pmax(uint32_t a, uint32_t b) { uint32_t r; asm("v_pk_max_u16 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b)); return r; }
template <int C> DI uint32_t dppx(uint32_t v) { return (uint32_t)__builtin_amdgcn_mov_dpp((int)v, C, 0xf, 0xf, true); }
DI uint32_t max8(uint32_t m) { m = qmax(m, dppx<0x161>(m)); m = qmax(m, dppx<0x162>(m)); return qmax(m, dppx<0x164>(m)); }        // over the 8 lanes: xor 1, 2, 4
DI uint32_t both(uint32_t a) { uint32_t r; asm("v_pk_max_u16 %0, %1, %1 op_sel:[0,1] op_sel_hi:[1,0]" : "=v"(r) : "v"(a)); return r; }      // the larger half, in both halves
DI uint32_t top(v4u x) { return max8(both(pmax(pmax(x[0] & 0x7fff7fffu, x[1] & 0x7fff7fffu), pmax(x[2] & 0x7fff7fffu, x[3] & 0x7fff7fffu)))) & 0xffffu; }      // largest |x| of the 64 values of 8 lanes. NaN counts as the largest
DI uint32_t scale_of(uint32_t m) { return __builtin_elementwise_sub_sat((m + 0x20) >> 7, 8u); }        // UE8M0
DI v2u fp8(v4u x, uint32_t e) { return __builtin_bit_cast(v2u, __builtin_amdgcn_cvt_scalef32_pk8_fp8_bf16(__builtin_bit_cast(v8b, x), __builtin_bit_cast(float, e << 23))); }
DI void odd(v4u x, uint32_t& e, v2u& f) {                                                                 // groups with NaN, inf or values from 1.75 * 2^127 on: NaN does not count for the scale, scale 254 gives signed zeros, inf and NaN give ff
    uint32_t m = 0, some = 0; v2u z = {0, 0};
    UNROLL for (int i = 0; i < 8; ++i) {
        const uint32_t v = x[i >> 1] >> (16 * (i & 1)), a = v & 0x7fffu; const bool nan = a > 0x7f80u;
        m = qmax(m, nan ? 0u : a); some = nan ? some : 1u; z[i >> 2] |= (a >= 0x7f80u ? 0xffu : (v >> 8) & 0x80u) << (8 * (i & 3));
    }
    m = max8(m); some = max8(some); const bool big = some == 0 || m >= 0x7f60u; e = big ? 254u : scale_of(m); const v2u n = fp8(x, e); f[0] = big ? z[0] : n[0]; f[1] = big ? z[1] : n[1];
}
struct QBatch { v4u x[8], p; };
// q: first of 4 heads of 1,152 bytes
DI void q_load(QBatch& b, const char* q, int lane) {
    UNROLL for (int i = 0; i < 8; ++i) b.x[i] = *(const AS1 v4u*)((const AS1 char*)q + (uint32_t)(lane * 16) + (i >> 1) * 1152 + (i & 1) * 512);
    b.p = *(const AS1 v4u*)((const AS1 char*)q + (uint32_t)((lane >> 3) * 1152 + (lane & 7) * 16) + 1024);
}
// d: first of the 4 records in LDS
template <bool ODD> DI uint32_t q_pack(const QBatch& b, uint32_t d, int lane, int pitch) {
    uint32_t e[9], m = 0; v2u f[9]; const int in8 = lane & 7;
    UNROLL for (int i = 0; i < 9; ++i) { const v4u x = i < 8 ? b.x[i] : b.p; if constexpr (ODD) odd(x, e[i], f[i]); else { const uint32_t t = top(x); m = qmax(m, t); e[i] = scale_of(t); f[i] = fp8(x, e[i]); } }
    // The 8 lanes of a group have the same scale and write it to the same place.
    const uint32_t a = d + lane * 8 + (lane >> 4) * 16, c = d + (lane >> 3) * pitch + 576, g = d + (lane >> 3) * 2 + 640;      // data of the four groups of a load, RoPE part of a record, scales of the four groups
    UNROLL for (int i = 0; i < 8; ++i) { *(AS3 v2u*)(a + (i >> 1) * pitch + (i & 1) * 288) = f[i]; *(AS3 uint16_t*)(g + (i >> 1) * pitch + (i & 1) * 8) = (uint16_t)(e[i] | e[i] << 8); }
    *(AS3 v2u*)(c + in8 * 8) = f[8]; *(AS3 v2u*)(c + 80) = (v2u){e[8] | e[8] << 8, 0u}; return m;           // RoPE has 64 values: the scale of the other half is 0
}
// 2 N batches: N slots of 32 heads from slot address d on, heads 32 s + 8 w to 32 s + 8 w + 7 of the row, s = s0, ... The queries come from the R ranks with 96 / R heads each, E = 24 / R batches of 4 heads
template <int N, int R> struct QPack {
    QBatch b[2 * N];
    DI const char* at(const char* q, int rows, int row, int s, int w, int i) { constexpr int E = 24 / R; const int c = (s * 4 + w) * 2 + i; return q + ((uint64_t)(c / E) * rows + row) * (4 * E * 1152) + (c % E) * 4 * 1152; }
    DI void load(const char* q, int rows, int row, int s0, int w, int lane) { uint64_t base[2 * N]; UNROLL for (int i = 0; i < 2 * N; ++i) base[i] = rfl64((uint64_t)at(q, rows, row, s0 + (i >> 1), w, i & 1));
        UNROLL for (int i = 0; i < 2 * N; ++i) q_load(b[i], (const char*)base[i], lane); UNROLL for (int i = 0; i < 2 * N; ++i) asm volatile("" :: "s"(base[i])); }      // six pairs of registers: no wait for the address translation between the batches
    template <class T> DI void store(const char* q, int rows, int row, int s0, int w, int lane, uint32_t d, int pitch, T&& between) {      // between(i): runs behind batch i
        uint32_t m = 0; UNROLL for (int i = 0; i < 2 * N; ++i) { m = qmax(m, q_pack<false>(b[i], d + (i >> 1) * 32 * pitch + (w * 8 + (i & 1) * 4) * pitch, lane, pitch)); SB(); between(i); }
        if (__builtin_expect(__builtin_amdgcn_ballot_w32(m >= 0x7f60u) != 0, 0))                          // all batches again, loaded one by one, so that this code exists once
            _Pragma("clang loop unroll(disable)") for (int i = 0; i < 2 * N; ++i) { QBatch y; q_load(y, (const char*)rfl64((uint64_t)at(q, rows, row, s0 + (i >> 1), w, i & 1)), lane); q_pack<true>(y, d + (i >> 1) * 32 * pitch + (w * 8 + (i & 1) * 4) * pitch, lane, pitch); }
    }
};
