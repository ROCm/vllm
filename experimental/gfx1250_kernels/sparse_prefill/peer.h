// One contiguous 3,840-row payload from this rank into its private slot on each
// rank, including itself. All bases and bounds are checked by the caller.
struct Push {
    const v4u* source;
    v4u* slot[4];
};
static_assert(sizeof(Push)==40 && sizeof(v4u)==16);
constexpr unsigned half_q_bytes = 3840 * 24 * 640;

template<unsigned groups, unsigned first>
__device__ __forceinline__ void broadcast_half(Push p) {
    constexpr unsigned stride = groups * 128;
    constexpr unsigned vectors = half_q_bytes / sizeof(v4u), unroll = 6;
    static_assert(vectors == 3686400 && vectors % (stride * unroll) == 0);
    unsigned lane = threadIdx.x;
    // Drain LLVM's entry prefetch of v0 before its first overwrite.
    asm volatile("s_wait_alu depctr_vm_vsrc(0)" : "+v"(lane) :: "memory");
    const unsigned thread = (blockIdx.x - first) * 128 + lane;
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
    // One release per lane. Cross-device ordering uses the existing stream-ordered
    // symmetric-memory barrier outside the kernel. No polling in this dispatch.
    __atomic_thread_fence(__ATOMIC_RELEASE);
}
