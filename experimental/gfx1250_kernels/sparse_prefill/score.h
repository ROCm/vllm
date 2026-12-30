// This rank's 7,680 x 2,048 int32 scores into its slot on each rank, including itself.
// All bases and bounds are checked by the caller. Same body and release as peer.h, more registers per turn.
struct Scores {
    const v4u* source;
    v4u* slot[4];
};
static_assert(sizeof(Scores)==40 && sizeof(v4u)==16);
constexpr unsigned score_bytes = 7680 * 2048 * 4;

template<unsigned groups>
__device__ __forceinline__ void broadcast_scores(Scores p) {
    constexpr unsigned stride = groups * 128;
    constexpr unsigned vectors = score_bytes / sizeof(v4u), unroll = 10;
    static_assert(vectors == 3932160 && vectors % (stride * unroll) == 0);
    unsigned lane = threadIdx.x;
    // Drain LLVM's entry prefetch of v0 before its first overwrite.
    asm volatile("s_wait_alu depctr_vm_vsrc(0)" : "+v"(lane) :: "memory");
    const unsigned thread = blockIdx.x * 128 + lane;
    auto src = (const AS1 v4u*)p.source;
    #pragma clang loop unroll(disable)
    for (unsigned base = 0; base < vectors; base += stride * unroll) {
        v4u payload[unroll];
        #pragma clang loop unroll(full)
        for (unsigned i = 0; i < unroll; ++i)
            payload[i] = src[base + thread + stride * i];
        __builtin_amdgcn_sched_barrier(0);
        #pragma clang loop unroll(full)
        for (unsigned i = 0; i < unroll; ++i) {
            #pragma clang loop unroll(full)
            for (unsigned peer = 0; peer < 4; ++peer) {
                auto dst = (AS1 v4u*)p.slot[peer];
                dst[base + thread + stride * i] = payload[i];
            }
        }
    }
    __atomic_thread_fence(__ATOMIC_RELEASE);
}
