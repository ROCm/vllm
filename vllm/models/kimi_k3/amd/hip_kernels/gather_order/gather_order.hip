// Order of an all-gather over an inner dimension: in [ranks, rows, piece] -> out [rows, ranks, piece], piece in bytes.
// One workgroup = one wave = one piece. Only loads and stores: no LDS, no barrier, nothing shared between waves.
// A lane moves 16 bytes per access, a wave 512. BATCH loads go out before their stores. The last access of a piece may be partial: lanes past its end do nothing.
#include <hip/hip_runtime.h>
#include <stdint.h>
typedef unsigned u4 __attribute__((ext_vector_type(4)));
struct Args { const char* in; char* out; int64_t rows; int ranks, piece; };      // rows * ranks < 2^27, piece: multiple of 16
constexpr int WAVE = 32, WIDTH = WAVE * 16, BATCH = 15;
__global__ __launch_bounds__(WAVE) void k_gather_order(Args a) {
    const unsigned id = blockIdx.x, row = id / (unsigned)a.ranks, rank = id - row * a.ranks;
    const u4* const in = (const u4*)(a.in + ((int64_t)rank * a.rows + row) * a.piece) + threadIdx.x;
    u4* const out = (u4*)(a.out + (int64_t)id * a.piece) + threadIdx.x;
    const int mine = a.piece / 16 - (int)threadIdx.x;                              // elements of the piece from this lane on
    int i = 0;
    for (; (i + BATCH) * WIDTH <= a.piece; i += BATCH) {
        u4 x[BATCH];
        _Pragma("unroll") for (int b = 0; b < BATCH; ++b) x[b] = in[(i + b) * WAVE];
        __builtin_amdgcn_sched_barrier(0);
        _Pragma("unroll") for (int b = 0; b < BATCH; ++b) out[(i + b) * WAVE] = x[b];
    }
    for (; i * WAVE < mine; ++i) out[i * WAVE] = in[i * WAVE];
}
// returns the HIP error code
extern "C" int launch_gather_order(const Args* a, hipStream_t st) {
    (void)hipGetLastError();                                                          // forget older errors
    k_gather_order<<<(unsigned)(a->rows * a->ranks), WAVE, 0, st>>>(*a);
    return (int)hipGetLastError();
}
