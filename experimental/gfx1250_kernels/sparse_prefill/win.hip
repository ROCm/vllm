#include "device.h"
#include "code_pf.h"
#include "lines.h"
#include "win.h"

__global__ __launch_bounds__(128, 8) void k_window(WindowArgs p) {
    prefetch_code<window_lines>();
    extern __shared__ __align__(256) uint8_t raw[];
    AS3 WindowTeam* const s = (AS3 WindowTeam*)(raw + ((blockIdx.x & 7) << 4));
    window_body(p, s, threadIdx.x, blockIdx.x, gridDim.x);
}
__global__ __launch_bounds__(1024) void k_decide_remap(DecideArgs p) {
    prefetch_code<decide_lines>();
    __shared__ __align__(256) DecideTeam s[TEAMS];
    decide_remap_body(p, (AS3 DecideTeam*)s, threadIdx.x, blockIdx.x, gridDim.x);
}

static bool spans_overlap(const void* p0, uint64_t bytes0, const void* p1, uint64_t bytes1) {
    if (!p0 || !p1 || bytes0 == 0 || bytes1 == 0) return false;
    const uintptr_t a = (uintptr_t)p0, b = (uintptr_t)p1;
    return (a < b + bytes1) && (b < a + bytes0);
}
// cu: LDS bytes a group reserves in all. For k_decide_remap, nearly a whole CU keeps every other group that needs LDS off this CU.
static bool good_dec(int rows, int groups, int cu, size_t need) { return rows > 0 && rows <= 1 << 20 && groups > 0 && groups <= 256 && cu >= (int)need && cu <= 327680; }
extern "C" int launch_window(const WindowArgs* a, int groups, int cu, hipStream_t st) {
    constexpr size_t dyn = sizeof(WindowTeam) + 128;
    if (!a || !a->keys || !a->list || !a->slot[0] || !a->slot[1] || !a->slot[2] || !a->slot[3] ||
        a->rows <= 0 || a->rows > (1 << 20) || groups <= 0 || groups > 4096 ||
        (cu != 0 && (cu < (int)dyn || cu > 40960))) return -1;
    k_window<<<groups, 128, cu ? (size_t)cu : dyn, st>>>(*a);
    return (int)hipGetLastError();
}
extern "C" int launch_decide(const DecideArgs* a, int groups, int cu, hipStream_t st) {
    if (!a || !a->window || !a->keys || !a->ids || !a->out || !a->list ||
        !a->req || !a->bt || !a->counts ||
        !a->slot[0] || !a->slot[1] || !a->slot[2] || !a->slot[3] ||
        !good_dec(a->rows, groups, cu, sizeof(DecideTeam) * TEAMS) || a->me < 0 || a->me > 3 ||
        a->bt_stride < 0 || (a->max_blocks > 0 && a->bt_stride < (int64_t)a->max_blocks) ||
        a->page_stride < 2560 ||
        (((uintptr_t)a->window | (uintptr_t)a->keys | (uintptr_t)a->ids | (uintptr_t)a->out |
          (uintptr_t)a->slot[0] | (uintptr_t)a->slot[1] | (uintptr_t)a->slot[2] | (uintptr_t)a->slot[3]) & 15u) ||
        ((uintptr_t)a->list & 3u) || ((uintptr_t)a->req & 3u) || ((uintptr_t)a->bt & 3u) || ((uintptr_t)a->counts & 3u)) return -1;
    const uint64_t row_bytes = (uint64_t)a->rows * (uint64_t)(K * 4);
    const uint64_t cnt_bytes = (uint64_t)a->rows * 4u;
    if (spans_overlap(a->out, row_bytes, a->req, cnt_bytes) ||
        spans_overlap(a->out, row_bytes, a->counts, cnt_bytes) ||
        spans_overlap(a->counts, cnt_bytes, a->req, cnt_bytes) ||
        spans_overlap(a->counts, cnt_bytes, a->ids, row_bytes) ||
        spans_overlap(a->out, row_bytes, a->keys, row_bytes) ||
        spans_overlap(a->out, row_bytes, a->list, (uint64_t)(a->rows + 1) * 4u) ||
        spans_overlap(a->counts, cnt_bytes, a->list, (uint64_t)(a->rows + 1) * 4u) ||
        ((const void*)a->out != (const void*)a->ids && spans_overlap(a->out, row_bytes, a->ids, row_bytes))) return -1;
    k_decide_remap<<<groups, 1024, cu - sizeof(DecideTeam) * TEAMS, st>>>(*a);
    return (int)hipGetLastError();
}
