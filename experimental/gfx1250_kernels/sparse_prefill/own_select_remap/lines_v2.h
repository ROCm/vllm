#pragma once
template <int R, int IL, int BS_MODE, bool WRITE_TAIL, bool STAGE_LDS>
constexpr int osr_v2_lines() {
    if constexpr (R == 2 && IL == 1 && BS_MODE == 0 && WRITE_TAIL == false && STAGE_LDS == true) return 174; // 22512 B
    if constexpr (R == 2 && IL == 1 && BS_MODE == 0 && WRITE_TAIL == true && STAGE_LDS == true) return 175; // 22592 B
    if constexpr (R == 2 && IL == 1 && BS_MODE == 64 && WRITE_TAIL == false && STAGE_LDS == true) return 159; // 20528 B
    if constexpr (R == 2 && IL == 1 && BS_MODE == 64 && WRITE_TAIL == true && STAGE_LDS == true) return 159; // 20516 B
    if constexpr (R == 2 && IL == 1 && BS_MODE == 2560 && WRITE_TAIL == false && STAGE_LDS == true) return 162; // 20964 B
    if constexpr (R == 2 && IL == 1 && BS_MODE == 2560 && WRITE_TAIL == true && STAGE_LDS == true) return 162; // 20964 B
    if constexpr (R == 2 && IL == 64 && BS_MODE == 0 && WRITE_TAIL == false && STAGE_LDS == true) return 177; // 22840 B
    if constexpr (R == 2 && IL == 64 && BS_MODE == 0 && WRITE_TAIL == true && STAGE_LDS == true) return 178; // 22920 B
    if constexpr (R == 2 && IL == 64 && BS_MODE == 64 && WRITE_TAIL == false && STAGE_LDS == true) return 159; // 20488 B
    if constexpr (R == 2 && IL == 64 && BS_MODE == 64 && WRITE_TAIL == true && STAGE_LDS == true) return 158; // 20472 B
    if constexpr (R == 2 && IL == 64 && BS_MODE == 2560 && WRITE_TAIL == false && STAGE_LDS == true) return 165; // 21304 B
    if constexpr (R == 2 && IL == 64 && BS_MODE == 2560 && WRITE_TAIL == true && STAGE_LDS == true) return 165; // 21296 B
    if constexpr (R == 4 && IL == 1 && BS_MODE == 0 && WRITE_TAIL == false && STAGE_LDS == true) return 260; // 33464 B
    if constexpr (R == 4 && IL == 1 && BS_MODE == 0 && WRITE_TAIL == true && STAGE_LDS == true) return 260; // 33508 B
    if constexpr (R == 4 && IL == 1 && BS_MODE == 64 && WRITE_TAIL == false && STAGE_LDS == true) return 245; // 31500 B
    if constexpr (R == 4 && IL == 1 && BS_MODE == 64 && WRITE_TAIL == true && STAGE_LDS == true) return 245; // 31492 B
    if constexpr (R == 4 && IL == 1 && BS_MODE == 2560 && WRITE_TAIL == false && STAGE_LDS == true) return 248; // 31940 B
    if constexpr (R == 4 && IL == 1 && BS_MODE == 2560 && WRITE_TAIL == true && STAGE_LDS == true) return 248; // 31932 B
    if constexpr (R == 4 && IL == 64 && BS_MODE == 0 && WRITE_TAIL == false && STAGE_LDS == true) return 263; // 33792 B
    if constexpr (R == 4 && IL == 64 && BS_MODE == 0 && WRITE_TAIL == true && STAGE_LDS == true) return 263; // 33836 B
    if constexpr (R == 4 && IL == 64 && BS_MODE == 64 && WRITE_TAIL == false && STAGE_LDS == true) return 244; // 31460 B
    if constexpr (R == 4 && IL == 64 && BS_MODE == 64 && WRITE_TAIL == true && STAGE_LDS == true) return 244; // 31448 B
    if constexpr (R == 4 && IL == 64 && BS_MODE == 2560 && WRITE_TAIL == false && STAGE_LDS == true) return 251; // 32272 B
    if constexpr (R == 4 && IL == 64 && BS_MODE == 2560 && WRITE_TAIL == true && STAGE_LDS == true) return 251; // 32264 B
    if constexpr (R == 8 && IL == 1 && BS_MODE == 0 && WRITE_TAIL == false && STAGE_LDS == true) return 300; // 38640 B
    if constexpr (R == 8 && IL == 1 && BS_MODE == 0 && WRITE_TAIL == true && STAGE_LDS == true) return 301; // 38752 B
    if constexpr (R == 8 && IL == 1 && BS_MODE == 64 && WRITE_TAIL == false && STAGE_LDS == true) return 287; // 36872 B
    if constexpr (R == 8 && IL == 1 && BS_MODE == 64 && WRITE_TAIL == true && STAGE_LDS == true) return 286; // 36756 B
    if constexpr (R == 8 && IL == 1 && BS_MODE == 2560 && WRITE_TAIL == false && STAGE_LDS == true) return 290; // 37352 B
    if constexpr (R == 8 && IL == 1 && BS_MODE == 2560 && WRITE_TAIL == true && STAGE_LDS == true) return 289; // 37168 B
    if constexpr (R == 8 && IL == 64 && BS_MODE == 0 && WRITE_TAIL == false && STAGE_LDS == true) return 303; // 38968 B
    if constexpr (R == 8 && IL == 64 && BS_MODE == 0 && WRITE_TAIL == true && STAGE_LDS == true) return 304; // 39088 B
    if constexpr (R == 8 && IL == 64 && BS_MODE == 64 && WRITE_TAIL == false && STAGE_LDS == true) return 286; // 36828 B
    if constexpr (R == 8 && IL == 64 && BS_MODE == 64 && WRITE_TAIL == true && STAGE_LDS == true) return 285; // 36712 B
    if constexpr (R == 8 && IL == 64 && BS_MODE == 2560 && WRITE_TAIL == false && STAGE_LDS == true) return 293; // 37668 B
    if constexpr (R == 8 && IL == 64 && BS_MODE == 2560 && WRITE_TAIL == true && STAGE_LDS == true) return 292; // 37528 B
    return 32;
}
