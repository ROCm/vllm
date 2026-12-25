#pragma once
// Exact 128-byte code prefetch line counts per rank specialization (R=2, 4, 8).
constexpr int own_line_counts[3] = { 161, 223, 193 };
