#pragma once
// Exact 128-byte code prefetch line counts per specialization.
template <int R, int IL, int BS_MODE, bool WRITE_TAIL, bool STAGE_LDS>
constexpr int osr_lines() {
    if constexpr (R == 4 && IL == 1 && BS_MODE == 0 && WRITE_TAIL == false && STAGE_LDS == false) return 265; // 34128 B
    if constexpr (R == 4 && IL == 1 && BS_MODE == 0 && WRITE_TAIL == true && STAGE_LDS == false) return 267; // 34420 B
    if constexpr (R == 4 && IL == 1 && BS_MODE == 64 && WRITE_TAIL == false && STAGE_LDS == false) return 249; // 32060 B
    if constexpr (R == 4 && IL == 1 && BS_MODE == 64 && WRITE_TAIL == true && STAGE_LDS == false) return 251; // 32320 B
    if constexpr (R == 4 && IL == 1 && BS_MODE == 2560 && WRITE_TAIL == false && STAGE_LDS == false) return 252; // 32480 B
    if constexpr (R == 4 && IL == 1 && BS_MODE == 2560 && WRITE_TAIL == true && STAGE_LDS == false) return 254; // 32748 B
    if constexpr (R == 4 && IL == 64 && BS_MODE == 0 && WRITE_TAIL == false && STAGE_LDS == false) return 268; // 34464 B
    if constexpr (R == 4 && IL == 64 && BS_MODE == 0 && WRITE_TAIL == true && STAGE_LDS == false) return 270; // 34752 B
    if constexpr (R == 4 && IL == 64 && BS_MODE == 64 && WRITE_TAIL == false && STAGE_LDS == false) return 249; // 32016 B
    if constexpr (R == 4 && IL == 64 && BS_MODE == 64 && WRITE_TAIL == true && STAGE_LDS == false) return 251; // 32276 B
    if constexpr (R == 4 && IL == 64 && BS_MODE == 2560 && WRITE_TAIL == false && STAGE_LDS == false) return 255; // 32832 B
    if constexpr (R == 4 && IL == 64 && BS_MODE == 2560 && WRITE_TAIL == true && STAGE_LDS == false) return 257; // 33068 B
    return 32;
}
