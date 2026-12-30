#pragma once
// N contiguous 128-byte lines from the entry. Check the linked code with
// prefetch.py on every rebuild. Emit before any device branch.
template<int Start, int N> DI void pf_more() {
    if constexpr (N > 0) {
        constexpr int n = N > 32 ? 32 : N;
        asm volatile("s_prefetch_inst_pc_rel %0, null, %1" :: "n"(Start * 128), "n"(n - 1) : "memory");
        pf_more<Start + n, N - n>();
    }
}
template<int N> DI void prefetch_code() {
    static_assert(N > 0);
    SB();
    asm volatile("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 24, 1), 1" ::: "memory");
    pf_more<0, N>();
    SB();
}
