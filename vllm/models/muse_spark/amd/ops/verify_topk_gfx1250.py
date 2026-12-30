# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check of drafted tokens for requests with top-k up to 64 in one launch: the 64 best tokens of
each row from all shards, top-k cut, acceptance, next token."""

import functools
import struct

import numpy as np
import torch
import torch.distributed as dist

from vllm.model_executor.layers.rocm_code_fetch_gfx1250 import CODE_FETCH
from vllm.models.ergo.amd.ops.boundary_gfx1250 import _check, _hip
from vllm.models.ergo.amd.ops.markov_gfx1250 import function, launch, map_peers

from .best_tokens_gfx1250 import COMMON, SHARD, THREADS, WORLD

STEPS = 7
KEPT = 64
CANDIDATES = 16
MAX_REQS = 64
MAX_ROWS = MAX_REQS * (STEPS + 1)
BLOCK, STANDARD, SYNTHETIC = 0, 1, 2

_SOURCE = (
    f"#define CODE_WAVES {THREADS // 32}\n"
    + COMMON
    + CODE_FETCH
    + r"""
constexpr int S = STEPS, K = KEPT, D = CANDIDATES;
struct Req { int slot, row, rows, start, len, prefill, top_k, pad; float temp, draft_temp; long long seed; };
struct Next {
  int *ids; long long *pos; bool *padding; int *starts, *lens; long long *slots, *ctx_pos, *ctx_slots;
  long long *at, *sample_pos, *sample_slot; float *temp; long long *seeds; const float *from_temp; const long long *from_seeds;
  const int *table; int table_stride, block, block_stride, mask, longest, most, most_rows, pad;
};
struct Host { long long *out; int *num_sampled; long long *drafted, *verified; };
struct Args {
  const char *logits;
  const int *ids; const long long *pos;
  const int *cand; const float *scores;
  int *total, *computed, *all_ids, *bins;
  long long *last; const long long *drafts;
  const float *rates;
  long long *out; int *num_sampled, *num_rejected; long long *drafted, *verified;
  char *const *boxes;
  int all_stride, bins_stride, out_stride, rank, reqs, rows, mode; float mul, cap;
  Next next; Host host;
  Req req[64];
};
__device__ inline float uniform(u64 seed, u64 at) {
  unsigned c0 = (unsigned)at, c1 = (unsigned)(at >> 32), c2 = 0, c3 = 0, k0 = (unsigned)seed, k1 = (unsigned)(seed >> 32);
#pragma unroll
  for (int i = 0; i < 10; i++) {
    const u64 b = (u64)0xCD9E8D57u * c2, a = (u64)0xD2511F53u * c0;
    c0 = (unsigned)(b >> 32) ^ c1 ^ k0; c2 = (unsigned)(a >> 32) ^ c3 ^ k1;
    c1 = (unsigned)b; c3 = (unsigned)a;
    k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
  }
  const int x = (int)c0;
  return fmaxf((float)(x < 0 ? ~x : x) * 4.6566127342e-10f, 4.6566127342e-10f);
}
__device__ inline float lane_value(float v, int lane) { return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), lane)); }
__device__ inline void row_group(const Args &a, int row) {
  __shared__ __align__(16) Best m;
  __shared__ __align__(16) unsigned words[K];
  best_tokens<K>(a.logits + (size_t)row * V * 2, m, words);
  send_words<K>(words, a.boxes, ((size_t)row * W + a.rank) * K * 4, a.rank);
}
struct Ahead { int block[2], offset; float temp; long long seed; };
__device__ inline Ahead look_up(const Next &n, int slot, int me, long long pos0) {
  Ahead a;
  const long long at = pos0 / n.block, last = n.table_stride - 1;
  const int *const row = n.table + (size_t)me * n.table_stride;
  a.offset = (int)(pos0 - at * n.block);
  a.block[0] = row[min(at, last)], a.block[1] = row[min(at + 1, last)];
  a.temp = n.from_temp[slot], a.seed = n.from_seeds[slot];
  return a;
}
__device__ inline void draft_inputs(const Next &n, const Ahead &a, const __attribute__((address_space(4))) Req &q, int me, long long pos0, int got, int lost, int bonus) {
  constexpr int B = S + 1;
  const int l = threadIdx.x % 32;
  auto slot_of = [&](bool here, long long p) {
    const int in = a.offset + (int)(p - pos0);
    const long long id = !here ? 0 : in < n.block ? a.block[0] : a.block[1];
    return id ? id * n.block_stride + (in < n.block ? in : in - n.block) : -1ll;
  };
  if (l < q.len) {
    const bool good = l < q.len - lost;
    const long long p = pos0 + l;
    n.ctx_pos[q.start + l] = good ? p : 0;
    n.ctx_slots[q.start + l] = slot_of(good, p);
  }
  if (l >= B) return;
  const long long p = pos0 + got + l;
  const int row = me * B + l;
  n.ids[row] = l ? n.mask : bonus;
  n.pos[row] = min(p, (long long)n.longest - 1);
  n.padding[row] = false;
  n.slots[row] = slot_of(p < n.longest, p);
  if (l) {
    const int k = me * S + l - 1;
    n.at[k] = row, n.sample_pos[k] = p, n.sample_slot[k] = q.slot;
  } else {
    n.starts[me] = row;
    n.lens[me] = (int)min(p + B, (long long)n.longest);
    n.temp[q.slot] = a.temp, n.seeds[q.slot] = a.seed;
  }
}
__device__ inline void no_requests(const Next &n, int reqs) {
  constexpr int B = S + 1;
  const int R = n.most, rows = min(R * B, n.most_rows);
#pragma clang loop unroll(disable)
  for (int t = threadIdx.x; t <= R * B; t += NT) {
    if (t >= reqs && t <= R) n.starts[t] = reqs * B;
    if (t >= reqs && t < R) n.lens[t] = 0;
    if (t >= reqs * S && t < R * S) n.at[t] = 0, n.sample_pos[t] = 0, n.sample_slot[t] = -1;
    if (t >= reqs * B && t < rows) n.ids[t] = 0, n.pos[t] = 0, n.padding[t] = true, n.slots[t] = -1;
  }
}
__device__ inline void request_group(const Args &a, int me) {
  __shared__ float ratio[S + 2];
  __shared__ int taken[S + 1], drawn[S + 1];
  const int t = threadIdx.x, l = t % 32, i = uni(t / 32);
  if (i > S) return;
  const auto *const reqs = (const __attribute__((address_space(4))) Req *)((const __attribute__((address_space(4))) char *)__builtin_amdgcn_kernarg_segment_ptr() + __builtin_offsetof(Args, req));
  const auto &q = reqs[me];
  const bool mine = i < q.rows;
  const int k0 = q.start + q.len - q.rows;
  const long long pos0 = a.pos[k0], pos = pos0 + i;
  const bool held = pos0 < q.prefill;
  int id[S + 2];
#pragma unroll
  for (int j = 0; j < S + 2; j++) id[j] = j >= 1 && j < q.rows && !held ? a.ids[k0 + j] : -1;
  int valid = 0;
#pragma unroll
  for (int j = 1; j <= S; j++) valid += valid == j - 1 && id[j] >= 0;
  const bool greedy = q.temp == 0.f;
  int draft = -1;
#pragma unroll
  for (int j = 0; j < S; j++) draft = j == i && i < valid ? id[j + 1] : draft;
  const float inv = greedy ? 1.f : 1.f / q.temp, draft_inv = q.draft_temp == 0.f ? 1.f : 1.f / q.draft_temp;
  const size_t from = ((size_t)q.slot * S + min(i, S - 1)) * D + l % D;
  const bool drafted = i < valid;
  const int cand = drafted && l < D ? a.cand[from] : -1;
  float dq = drafted && l < D ? a.scores[from] * draft_inv : -HUGE_VALF;
  int have = 0, was = 0;
  long long drafts = -1;
  Ahead ahead{};
  if (!i) {
    have = a.total[q.slot], was = a.computed[q.slot];
    if (l < S) drafts = a.drafts[(size_t)q.slot * S + l];
    if (a.next.ids) ahead = look_up(a.next, q.slot, me, pos0);
  }
  v4 w[2] = {};
  const int src = l / 8;
  if (mine) {
    v4 *const box = (v4 *)(a.boxes[a.rank] + ((size_t)(q.row + i) * W + src) * K * 4) + l % 8 * 2;
    Patience patience;
#pragma clang loop unroll(disable)
    for (;;) {
      asm volatile("global_load_b128 %0, %2, off scope:SCOPE_SYS\n\tglobal_load_b128 %1, %2, off offset:16 scope:SCOPE_SYS\n\ts_wait_loadcnt 0x0" : "=&v"(w[0]), "=&v"(w[1]) : "v"(box) : "memory");
      const bool gap = w[0].x == ~0u || w[0].y == ~0u || w[0].z == ~0u || w[0].w == ~0u || w[1].x == ~0u || w[1].y == ~0u || w[1].z == ~0u || w[1].w == ~0u;
      if (!__ballot(gap)) break;
      patience.wait();
    }
    const v4 ones{~0u, ~0u, ~0u, ~0u};
    put(box, ones), put(box + 1, ones);
  }
  const unsigned word[8] = {w[0].x, w[0].y, w[0].z, w[0].w, w[1].x, w[1].y, w[1].z, w[1].w};
  int code[8], token[8];
#pragma unroll
  for (int k = 0; k < 8; k++) code[k] = (int)(word[k] >> 16), token[k] = src * V + (int)(0xffffu - (word[k] & 0xffffu));
  const int keep = min(q.top_k, K);
  auto count = [&](const auto &bound, auto &n) __attribute__((always_inline)) {
    constexpr int N = sizeof(n) / sizeof(n[0]);
    int own[N][8];
#pragma unroll
    for (int k = 0; k < 8; k++)
#pragma unroll
      for (int b = 0; b < N; b++) own[b][k] = code[k] >= bound[b];
#pragma unroll
    for (int step = 4; step; step >>= 1)
#pragma unroll
      for (int k = 0; k < step; k++)
#pragma unroll
        for (int b = 0; b < N; b++) own[b][k] += own[b][k + step];
#pragma unroll
    for (int b = 0; b < N; b++) n[b] = 0;
#pragma unroll
    for (int bit = 0; bit < 4; bit++)
#pragma unroll
      for (int b = 0; b < N; b++) n[b] += __builtin_popcount(__ballot(own[b][0] >> bit & 1)) << bit;
  };
  int low = 0, high = 0x10000;
  {
    int top = code[0], least = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) least = l % 8 * 8 + k == keep - 1 ? code[k] : least;
#pragma unroll
    for (int d = 16; d; d >>= 1) top = max(top, __shfl_xor(top, d, 32)), least = max(least, __shfl_xor(least, d, 32));
    low = uni(least), high = uni(top) + 1;
  }
#pragma clang loop unroll(disable)
  while (high - low > 1) {
    int bound[7], n[7];
#pragma unroll
    for (int i = 0; i < 7; i++) bound[i] = low + (high - low) * (i + 1) / 8;
    count(bound, n);
    int from = low, to = bound[0];
#pragma unroll
    for (int i = 0; i < 7; i++) from = n[i] >= keep ? bound[i] : from, to = n[i] >= keep ? (i < 6 ? bound[i + 1] : high) : to;
    low = from, high = to;
  }
  const int behind[1] = {low + 1};
  int more[1], equal = 0, before = 0;
  count(behind, more);
  const int over = keep - (low < 0xffff ? more[0] : 0);
#pragma unroll
  for (int k = 0; k < 8; k++) equal += code[k] == low;
#pragma unroll
  for (int b = 0; b < 4; b++) before += (int)__builtin_amdgcn_mbcnt_lo(__ballot(equal >> b & 1), 0) << b;
  float x[8];
  float best = -HUGE_VALF;
  int in[8], ties[8];
#pragma unroll
  for (int k = 0; k < 8; k++) ties[k] = code[k] == low;
#pragma unroll
  for (int k = 0; k < 8; k++) {
    in[k] = (code[k] > low) | (ties[k] & (before < over));
    before += ties[k];
  }
#pragma unroll
  for (int k = 0; k < 8; k++) in[k] &= code[k] != 0;
#pragma unroll
  for (int k = 0; k < 8; k++) x[k] = value16((unsigned)code[k]);
  capped_all(x, a.mul, a.cap);
#pragma unroll
  for (int k = 0; k < 8; k++) x[k] = in[k] ? x[k] * inv : -HUGE_VALF;
#pragma unroll
  for (int k = 0; k < 8; k++) best = fmaxf(best, x[k]);
  best = wave_max(best);
  float sum = 0;
#pragma unroll
  for (int k = 0; k < 8; k++) sum += x[k] = ex(x[k] - best);
  const float norm = 1.f / wave_sum(sum);
#pragma unroll
  for (int k = 0; k < 8; k++) x[k] *= norm;
  const float dbest = wave_max(dq);
  dq = drafted && l < D ? ex(dq - dbest) : 0.f;
  dq *= drafted ? 1.f / wave_sum(dq) : 0.f;
  float qx[8] = {};
  if (drafted)
#pragma unroll
    for (int c = 0; c < D; c++) {
      const int have = __builtin_amdgcn_readlane(cand, c);
      const float v = lane_value(dq, c);
#pragma unroll
      for (int k = 0; k < 8; k++) qx[k] = token[k] == have ? v : qx[k];
    }
  float pd = 0, qd = cand == draft && drafted ? dq : 0.f;
#pragma unroll
  for (int k = 0; k < 8; k++) pd += token[k] == draft ? x[k] : 0.f;
  pd = wave_sum(pd), qd = wave_sum(qd);
  const int arg = [&]() {
    int top = code[0];
#pragma unroll
    for (int d = 16; d; d >>= 1) top = max(top, __shfl_xor(top, d, 32));
    return __builtin_amdgcn_readlane(token[0], __builtin_ctz(__ballot(code[0] == top)));
  }();
  if (!l) ratio[i] = !drafted ? 0.f : pd > 0.f ? ln(pd) - ln(qd) : -HUGE_VALF;
  meet();
  const float r_ = l <= S ? ratio[l] : 0.f;
  float run = 0;
#pragma unroll
  for (int j = 0; j < S; j++)
    if (j < i && j < valid) run = fminf(run + lane_value(r_, j), 0.f);
  const bool block = a.mode == BLOCK_MODE;
  const float scale = block ? ex(run) : 1.f;
  float left = 0;
#pragma unroll
  for (int k = 0; k < 8; k++) left += x[k] = fmaxf(scale * x[k] - qx[k], 0.f);
  left = wave_sum(left);
  int fine = 0;
  if (greedy) {
    fine = drafted && (a.mode == SYNTHETIC_MODE ? uniform((u64)q.seed, (u64)pos) < a.rates[min(i, S - 1)] : arg == draft);
  } else if (block) {
    if (i && i <= valid) {
      const float rest = left + 1.f - scale, h = i == valid ? scale : rest > 0.f ? left / rest : 1.f;
      fine = uniform((u64)q.seed ^ ((u64)(i - 1) << 32), (u64)(pos - 1)) <= h;
    }
  } else if (drafted) {
    const float u = uniform((u64)q.seed, (u64)pos);
    fine = a.mode == SYNTHETIC_MODE ? u < a.rates[i] : ln(pd) > ln(u) + ln(qd);
  }
  int token_ = arg;
  if (!greedy) {
    const unsigned head = prefix((u64)q.seed, (u64)pos);
    float bestv = -HUGE_VALF;
    int bestt = -1;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const float v = x[k] > 0.f ? ln(x[k]) + gumbel(head, (unsigned)token[k]) : -HUGE_VALF;
      if (v > bestv) bestv = v, bestt = token[k];
    }
    const float most = wave_max(bestv);
    const unsigned at = __ballot(bestv == most && bestt >= 0);
    token_ = at ? __builtin_amdgcn_readlane(bestt, __builtin_ctz(at)) : arg;
  }
  if (!l) taken[i] = fine, drawn[i] = token_;
  meet();
  if (t >= 32) return;
  int accepted = 0;
  if (block && !greedy) {
#pragma unroll
    for (int j = 1; j <= S; j++) accepted = j <= valid && taken[j] ? j : accepted;
  } else {
#pragma unroll
    for (int j = 0; j < S; j++) accepted += accepted == j && j < valid && taken[j];
  }
  const int made = __builtin_popcount(__ballot(drafts != -1));
  const bool chunk = was + q.len < q.prefill;
  const int got = chunk ? 0 : accepted + 1, lost = chunk ? 0 : q.rows - got;
  if (a.next.ids) draft_inputs(a.next, ahead, q, me, pos0, got, lost, drawn[accepted]);
  if (t) return;
#pragma unroll
  for (int j = 0; j <= S; j++) {
    if (j > accepted) break;
    const int token = j < accepted ? id[j + 1] : drawn[accepted];
    a.out[me * a.out_stride + j] = token;
    if (a.host.out) a.host.out[me * (S + 1) + j] = token;
    if (chunk) continue;
    a.all_ids[(size_t)q.slot * a.all_stride + have + j] = token;
    if (a.bins) __hip_atomic_fetch_add(a.bins + (size_t)q.slot * a.bins_stride + token, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (j == accepted) a.last[q.slot] = token;
  }
  a.num_sampled[me] = got;
  a.num_rejected[me] = lost;
  a.computed[q.slot] = was + q.len - lost;
  a.total[q.slot] = have + got;
  a.drafted[me] = made;
  a.verified[me] = min(q.rows - 1, made);
  if (a.host.out) a.host.num_sampled[me] = got, a.host.drafted[me] = made, a.host.verified[me] = min(q.rows - 1, made);
}
extern "C" __global__ __launch_bounds__(NT) void verify_topk(Args a) {
  PREFETCH_CODE(code_end);
  const int g = blockIdx.x;
  if (g < a.rows) row_group(a, g); else if (g < a.rows + a.reqs) request_group(a, g - a.rows); else no_requests(a.next, a.reqs);
}
CODE_END
"""
)
for _name, _value in (
    ("STEPS", STEPS),
    ("KEPT", KEPT),
    ("CANDIDATES", CANDIDATES),
    ("BLOCK_MODE", BLOCK),
    ("SYNTHETIC_MODE", SYNTHETIC),
):
    _SOURCE = _SOURCE.replace(_name, str(_value))

REQUEST = np.dtype(
    [
        *((n, "<i4") for n in ("slot", "row", "rows", "start", "len", "prefill")),
        *((n, "<i4") for n in ("top_k", "pad")),
        *((n, "<f4") for n in ("temp", "draft_temp")),
        ("seed", "<i8"),
    ]
)


class Packets:
    """Every rank's mailboxes [rows][rank][words], all ones: "nothing here" (collective)."""

    def __init__(self, rows: int, words: int, cpu_group, device: torch.device) -> None:
        size = rows * WORLD * words * 4
        peers = map_peers(2 * size, cpu_group, device)
        mine = int(peers[dist.get_rank(cpu_group)])
        _check(_hip().hipMemsetD32(mine, -1, 2 * size // 4), "mailbox reset")
        torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)
        self.sets = [peers, peers + size]
        self.turn = 0

    def next(self) -> torch.Tensor:
        self.turn ^= 1
        return self.sets[self.turn]


class TopKVerify:
    """One rank's side, created collectively."""

    def __init__(self, cpu_group, device: torch.device, mul: float, cap: float) -> None:
        self.rank, self.device = dist.get_rank(cpu_group), device
        assert dist.get_world_size(cpu_group) == WORLD
        self.mul, self.cap = mul, cap
        self.boxes = Packets(MAX_ROWS, KEPT, cpu_group, device)
        self.fn = function(_SOURCE, "verify_topk", device.index)
        dist.barrier(group=cpu_group)

    def __call__(
        self,
        logits: torch.Tensor,
        candidates: torch.Tensor,
        scores: torch.Tensor,
        reqs: np.ndarray,
        state: dict[str, torch.Tensor | None],
        out: torch.Tensor,
        counts: tuple[torch.Tensor, ...],
        mode: int = BLOCK,
        next_inputs: tuple[int, ...] | None = None,
        host: tuple[int, ...] | None = None,
    ) -> None:
        n, rows = len(reqs), logits.shape[0]
        assert 0 < n <= MAX_REQS and 0 < rows <= MAX_ROWS
        assert rows == reqs["rows"].sum() and reqs["rows"].max() <= STEPS + 1
        assert reqs["rows"].min() >= 1
        assert reqs["top_k"].min() >= 1 and reqs["top_k"].max() <= KEPT
        assert logits.shape[1] == SHARD and logits.is_contiguous()
        assert logits.dtype == torch.bfloat16
        assert candidates.shape[1:] == scores.shape[1:] == (STEPS, CANDIDATES)
        assert candidates.is_contiguous() and scores.is_contiguous()
        i32, i64 = torch.int32, torch.int64
        assert candidates.dtype == i32 and scores.dtype == torch.float32
        kinds = dict(ids=i32, pos=i64, total=i32, computed=i32, all_ids=i32, bins=i32)
        kinds |= dict(last=i64, drafts=i64, rates=torch.float32)
        for name, dtype in kinds.items():
            x = state[name]
            assert x is None or x.dtype == dtype, f"{name} is {x.dtype}"
        assert mode != SYNTHETIC or state["rates"] is not None
        sampled, rejected, drafted, verified = counts
        assert sampled.dtype == rejected.dtype == i32
        assert out.dtype == drafted.dtype == verified.dtype == i64

        def ptr(x):
            return 0 if x is None else x.data_ptr()

        args = struct.pack(
            "<18Q7i2f4x",
            *(ptr(x) for x in (logits, state["ids"], state["pos"], candidates, scores)),
            *(ptr(state[k]) for k in ("total", "computed", "all_ids", "bins")),
            *(ptr(state[k]) for k in ("last", "drafts", "rates")),
            *(ptr(x) for x in (out, *counts, self.boxes.next())),
            state["all_ids"].stride(0),
            0 if state["bins"] is None else state["bins"].stride(0),
            out.stride(0),
            self.rank,
            n,
            rows,
            mode,
            self.mul,
            self.cap,
        )
        args += struct.pack("<16Q7i4x", *(next_inputs or (0,) * 23))
        args += struct.pack("<4Q", *(host or (0,) * 4))
        table = np.zeros(MAX_REQS, dtype=REQUEST)
        table[:n] = reqs
        args += table.tobytes()
        launch(self.fn, args, rows + n + (next_inputs is not None), THREADS, self.device)


def describe(**fields: np.ndarray) -> np.ndarray:
    """The host's description of a step's requests, in batch order."""
    reqs = np.zeros(len(fields["slot"]), dtype=REQUEST)
    for name, x in fields.items():
        reqs[name] = x
    reqs["row"] = np.cumsum(reqs["rows"]) - reqs["rows"]
    return reqs
