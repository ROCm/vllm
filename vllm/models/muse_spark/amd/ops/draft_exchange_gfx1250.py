# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exchange behind each half of a DFlash2 block and the block's convolutions over the rows of a
request."""

import ctypes
import functools
import struct

import torch
import torch.distributed as dist

from vllm.models.ergo.amd.ops import boundary_gfx1250 as ergo
from vllm.models.ergo.amd.ops.boundary_gfx1250 import _check, _hip, compile_hip
from vllm.models.ergo.amd.ops.markov_gfx1250 import function, launch, map_tensor

from ..stages import clear_tags, tag_set

H = 8192
WORLD = 4
BLOCK = 8
TAPS = 2
CHANNELS = 16
MAX_ROWS = 512
INBOX_ROWS = 128
_GROUPS = H // CHANNELS
_ROW_B = H * 2
_DATA_B = 2 * MAX_ROWS * WORLD * 2 * _ROW_B


def _sub(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, old
    return text.replace(old, new)


_CONV = r"""
__device__ __forceinline__ v4 convolved(const v4 *x, const v4 *s, const f4 *ss, size_t g, int o) {
#pragma clang fp contract(off)
  constexpr int L = H / 8, CO = L / 2;
  const unsigned short *co = (const unsigned short *)s + g * 4 * CO + o / 2;
  const bool first = g % 8 == 0;
  const v4 a = x[g * L + o], b = x[(first ? g : g - 1) * L + o];
  const unsigned short c0 = co[0], c1 = co[CO];
  const f4 t0 = ss[o * 2], t1 = ss[o * 2 + 1], u0 = ss[H / 4 + o * 2], u1 = ss[H / 4 + o * 2 + 1];
  const float d0 = lo(c0), d1 = lo(c1);
  const unsigned aw[4] = {a.x, a.y, a.z, a.w}, bw[4] = {b.x, b.y, b.z, b.w};
  const float t[8] = {t0.x, t0.y, t0.z, t0.w, t1.x, t1.y, t1.z, t1.w}, u[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
  unsigned r[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const float v = first ? 0.f : (u[2 * k] + d1) * lo(bw[k]), w = first ? 0.f : (u[2 * k + 1] + d1) * hi(bw[k]);
    r[k] = pack(__builtin_fmaf(t[2 * k] + d0, lo(aw[k]), v), __builtin_fmaf(t[2 * k + 1] + d0, hi(aw[k]), w));
  }
  return v4{r[0], r[1], r[2], r[3]};
}
extern "C" __global__ __launch_bounds__(NT) void convolve(const v4 *x, const v4 *s, const f4 *ss, v4 *y) {
  const int t = threadIdx.x;
  const size_t g = blockIdx.x;
#pragma unroll
  for (int p = 0; p < 2; p++) y[g * (H / 8) + t + p * NT] = convolved(x, s, ss, g, t + p * NT);
}
"""


def _source() -> str:
    text = ergo._SOURCE
    text = _sub(text, "MAXR = 448", f"MAXR = {MAX_ROWS}")
    text = _sub(
        text,
        "    for (int k = t; k < n; k += NT) {\n"
        "      const int c = q * n + k, i = RT ? 1 : c / (H / 8), o = c % (H / 8);\n"
        "      __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)&(i ? s : x)[(size_t)g * (H / 8) + o], (li4 *)&lds[k], 0, 0);\n"
        "    }\n"
        "    __builtin_amdgcn_s_wait_asynccnt(0);\n",
        "    for (int k = t; k < n; k += NT) lds[k] = sendable(convolved(x, s, ss, g, q * n + k));\n"
        ""
        '    asm volatile("s_wait_dscnt 0x0" : : : "memory");\n'
        '    if ((t & 31) < 6) asm volatile("ds_or_b32 %0, %1" : : "v"((unsigned)(unsigned long)(li4 *)&lds[t - (t & 31)]), "v"(0) : "memory");\n'
        '    asm volatile("s_wait_dscnt 0x0" : : : "memory");\n',
    )
    text = _sub(
        text,
        "own[0][p] = x[row + t + p * NT]; else",
        "own[0][p] = convolved(x, s, ss, g, t + p * NT); else",
    )
    text = _sub(
        text,
        "\n  if (!INBOX) leave(uses, g, use, others);\n",
        "\n"
        "  if (INBOX) {\n"
        "    meet();\n"
        "    if (t == 0) tag_store(gate + g * 32 + 1, (unsigned)number);\n"
        "  } else {\n"
        "    leave(uses, g, use, others);\n"
        "  }\n",
    )
    text = _sub(
        text,
        "  bool asked = !INBOX;\n",
        "  bool asked = !INBOX;\n"
        "  if (INBOX && before) {\n"
        "    residual(wait);\n"
        "    asked = true;\n"
        "  }\n",
    )
    head = text[: text.index("// Above `OWNERS_FROM` rows.")]
    head = _sub(
        head,
        "vnw[k] = nw[c];\n    if constexpr (IN == 2) vss[k] = ss[c];\n    if constexpr (!INBOX)",
        "if constexpr (!INBOX) vnw[k] = nw[c];\n"
        "    else __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)&nw[c], (li4 *)&weight[k * NT + t], 0, 0);\n"
        "    if constexpr (IN == 2) vss[k] = ss[c];\n    if constexpr (!INBOX)",
    )
    head = _sub(
        head,
        "  f4 vpw[4], vbc[4], vrc[4], vnw[4], vss[4], vres[4];\n",
        "  __shared__ __align__(16) v4 weight[INBOX ? 4 * NT : 1];\n"
        "  f4 vpw[4], vbc[4], vrc[4], vnw[4], vss[4], vres[4];\n",
    )
    head = _sub(
        head,
        "  const float rn = __builtin_amdgcn_rsqf(row_sum(q, part[2]) / H + eps);\n",
        "  const float rn = __builtin_amdgcn_rsqf(row_sum(q, part[2]) / H + eps);\n"
        "  if constexpr (INBOX) {\n"
        "    __builtin_amdgcn_s_wait_asynccnt(0);\n"
        '    asm volatile("" : : : "memory");\n'
        "#pragma unroll\n"
        "    for (int k = 0; k < 4; k++) vnw[k] = __builtin_bit_cast(f4, weight[k * NT + t]);\n"
        "  }\n",
    )
    head = _sub(
        head,
        "  auto empty = [&]() {\n",
        "  auto empty = [&]() {\n"
        "    if constexpr (INBOX && IN == 1) {\n"
        "      const v4 none{~0u, ~0u, ~0u, ~0u};\n"
        + "".join(
            f'      asm volatile("global_store_b128 %0, %1, off offset:{r * 32768 + p * 8192} scope:SCOPE_SYS" : : "v"(mine), "v"(none) : "memory");\n'
            for r in range(WORLD)
            for p in range(2)
        )
        + "      return;\n    }\n",
    )
    at = head.index("// PLAIN: a pre-norm block's")
    args = text[text.index("#define ARGS const v4 *x") :]
    args = args[: args.index('extern "C"')]
    entry = text[text.index('extern "C" __global__ __launch_bounds__(NT) void boundary_plain(ARGS)') :]
    entry = entry[: entry.index("}\n") + 2]
    inbox = _sub(entry, "boundary_plain", "boundary_plain_in")
    inbox = _sub(inbox, "boundary<1, false, true>", "boundary<1, false, true, true>")
    return head[:at] + _CONV + head[at:] + args + entry + inbox + "CODE_END\n"


_EMBED = r"""
#include <hip/hip_runtime.h>
typedef unsigned v4 __attribute__((ext_vector_type(4)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef __bf16 b2 __attribute__((vector_size(4)));
constexpr int H = 8192, NT = 512, NW = 16;
__device__ inline float lo(unsigned w) { return __builtin_bit_cast(float, w << 16); }
__device__ inline float hi(unsigned w) { return __builtin_bit_cast(float, w & 0xffff0000u); }
__device__ inline unsigned pack(float a, float b) { return __builtin_bit_cast(unsigned, b2{(__bf16)a, (__bf16)b}); }
struct Fill { char *to; long bytes; };
struct Args { const int *ids; const v4 *const *shards; const f4 *weight; f4 *residual; v4 *out; const v4 *kept; int kept_id, rows, ranks; float eps; int count, fills; Fill fill[4]; unsigned *tags; long number; };
constexpr long PIECE = 256 * 1024;
__device__ inline void clear_piece(long g) {
  const auto *const a = (const __attribute__((address_space(4))) Args *)__builtin_amdgcn_kernarg_segment_ptr();
  int i = 0;
#pragma clang loop unroll(disable)
  for (; i < a->fills; i++) {
    const long n = (a->fill[i].bytes + PIECE - 1) / PIECE;
    if (g < n) break;
    g -= n;
  }
  if (i >= a->fills) return;
  char *const to = a->fill[i].to + g * PIECE;
  const long end = min(a->fill[i].bytes - g * PIECE, PIECE);
#pragma clang loop unroll_count(4)
  for (long at = threadIdx.x * 16; at < end; at += NT * 16) *(v4 *)(to + at) = v4{0, 0, 0, 0};
}
extern "C" __global__ __launch_bounds__(NT) void embed(Args a) {
  __shared__ float part[NW];
  if ((int)blockIdx.x >= a.count) return clear_piece((int)blockIdx.x - a.count);
  const int t = threadIdx.x;
  const size_t g = blockIdx.x;
  int each = 0;
  asm volatile("" : "+v"(each));
  const v4 *const shard = a.shards[min(t % 32, a.ranks - 1)];
  const f4 w[4] = {a.weight[t * 2], a.weight[t * 2 + 1], a.weight[(NT + t) * 2], a.weight[(NT + t) * 2 + 1]};
  const int id = __builtin_amdgcn_readfirstlane(a.ids[g + each]);
  const bool known = id >= 0 && id < a.rows * a.ranks;
  const v4 *row = a.kept;
  if (known && id != a.kept_id) {
    const unsigned long to = (unsigned long)shard;
    const int rank = id / a.rows;
    row = (const v4 *)((unsigned long)(unsigned)__builtin_amdgcn_readlane((int)(to >> 32), rank) << 32 | (unsigned)__builtin_amdgcn_readlane((int)to, rank)) + (size_t)(id % a.rows) * (H / 8);
  }
  const v4 p0 = row[t], p1 = row[NT + t];
  const unsigned d[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
  float x[16], s = 0;
#pragma unroll
  for (int k = 0; k < 8; k++) x[2 * k] = known ? lo(d[k]) : 0.f, x[2 * k + 1] = known ? hi(d[k]) : 0.f;
#pragma unroll
  for (int k = 0; k < 16; k++) s += x[k] * x[k];
#pragma unroll
  for (int k = 16; k; k >>= 1) s += __shfl_xor(s, k, 32);
  if (t % 32 == 0) part[t / 32] = s;
  __syncthreads();
  s = 0;
#pragma unroll
  for (int i = 0; i < NW; i++) s += part[i];
  const float r = __builtin_amdgcn_rsqf(s / H + a.eps);
#pragma unroll
  for (int p = 0; p < 2; p++) {
    const size_t at = g * (H / 8) + p * NT + t;
    const f4 u = w[p * 2], v = w[p * 2 + 1];
    const float *y = x + p * 8;
    a.residual[at * 2] = f4{y[0], y[1], y[2], y[3]}, a.residual[at * 2 + 1] = f4{y[4], y[5], y[6], y[7]};
    a.out[at] = v4{pack(y[0] * r * u.x, y[1] * r * u.y), pack(y[2] * r * u.z, y[3] * r * u.w), pack(y[4] * r * v.x, y[5] * r * v.y), pack(y[6] * r * v.z, y[7] * r * v.w)};
  }
  if (!a.tags) return;
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  __syncthreads();
  if (t) return;
  asm volatile("global_store_b64 %0, %1, off scope:SCOPE_DEV" : : "v"(a.tags + g * 32), "v"((unsigned long long)(unsigned)a.number << 32 | (unsigned)a.number) : "memory");
}
"""


SEND_ROWS = r"""
__device__ inline void lds_to_stores(void *word) {
  asm volatile("s_wait_asynccnt 0x0\n\ts_wait_tensorcnt 0x0\n\ts_wait_dscnt 0x0" : : : "memory");
  if (threadIdx.x % 32 < 6) asm volatile("ds_or_b32 %0, %1" : : "v"(__builtin_amdgcn_readfirstlane((unsigned)(unsigned long)(__attribute__((address_space(3))) int *)word)), "v"(0) : "memory");
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
}
__device__ __forceinline__ void send16(char *const *box, int me, int row, int at, const void *from) {
  const long to = ((long)row * 4 + me) * 2 * 16384 + at;
#pragma unroll
  for (int d = 1; d <= 4; d++) __builtin_amdgcn_global_store_async_from_lds_b128((gi4 *)(box[(me + d) % 4] + to), (li4 *)from, 0, 24);
}
__device__ inline void sent_all() { __builtin_amdgcn_s_wait_asynccnt(0); }
"""


class EmbeddingRows:

    def __init__(self, shard: torch.Tensor, kept: int, cpu_group) -> None:
        assert shard.dtype == torch.bfloat16 and shard.is_contiguous()
        assert shard.shape[1] == H
        self.shard, self.rows = shard, shard.shape[0]
        self.addresses = map_tensor(shard, cpu_group, shard.device)
        self.kept_id, self.kept = -1, torch.zeros_like(shard[0])
        self.fn = function(_EMBED, "embed", shard.device.index)
        ids = torch.tensor([kept], dtype=torch.int32, device=shard.device)
        ones = torch.ones(H, dtype=torch.float32, device=shard.device)
        self.kept = self(ids, ones, 1.0)[0][0].to(torch.bfloat16)
        self.kept_id = kept
        torch.cuda.synchronize(shard.device)
        dist.barrier(group=cpu_group)

    def __call__(
        self,
        ids: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        beside: bool = False,
        clears: tuple[torch.Tensor, ...] = (),
        comm: "DraftExchange | None" = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = ids.shape[0]
        assert ids.dtype == torch.int32 and ids.is_contiguous()
        assert weight.dtype == torch.float32 and weight.numel() == H
        residual = torch.empty(n, H, dtype=torch.float32, device=ids.device)
        out = torch.empty(n, H, dtype=torch.bfloat16, device=ids.device)
        tensors = (ids, self.addresses, weight, residual, out, self.kept)
        pointers = (t.data_ptr() for t in tensors)
        numbers = (self.kept_id, self.rows, WORLD, eps)
        args = struct.pack("<6Q3if", *pointers, *numbers)
        assert len(clears) <= 4
        args += struct.pack("<2i", n, len(clears))
        groups = n
        for x in clears:
            assert x.is_contiguous() and x.nbytes % 16 == 0 and x.data_ptr() % 16 == 0
            args += struct.pack("<2q", x.data_ptr(), x.nbytes)
            groups += -(-x.nbytes // (256 * 1024))
        args += bytes(16 * (4 - len(clears)))
        if comm is None:
            args += bytes(16)
        else:
            tags, number = comm._next_tags(1, out)
            comm.keep(residual, out)
            args += struct.pack("<2q", tags, number)
        launch(self.fn, args, groups, 512, ids.device, beside)
        return residual, out


@functools.cache
def _function(name: str, device: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    code = compile_hip(_source())
    _check(hip.hipModuleLoadData(ctypes.byref(module), code), "module load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


class DraftExchange(ergo.OneHopBoundary):
    """The mailboxes of one rank, created collectively."""

    def __init__(self, rank: int, cpu_group, device: torch.device) -> None:
        assert dist.get_world_size(cpu_group) == WORLD
        self.rank, self.device = rank, device
        self.bufs = self._mailboxes(_DATA_B, cpu_group)
        self.uses = torch.zeros(2 * MAX_ROWS * 64, dtype=torch.int32, device=device)
        self.gates = [tag_set(device, 32 * MAX_ROWS) for _ in range(2)]
        self._gate = self._number = 0
        self._gated: int | None = None
        self._held: tuple = ()
        size = INBOX_ROWS * WORLD * 2 * _ROW_B
        self.inbox = self._mailboxes(2 * size, cpu_group)
        self._inboxes = (self.inbox, self.inbox + size)
        context = self._mailboxes(2 * size, cpu_group)
        self._contexts = (context, context + size)
        self._kept: list[tuple] = []
        self._begun: bool | None = None
        for name in ("boundary_plain", "boundary_plain_in", "convolve"):
            _function(name, device.index)
        torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)

    def new_step(self) -> None:
        self._gated = None
        self._kept.clear()
        self._begun = None

    def begin(self) -> None:
        self.new_step()
        clear_tags()
        self._begun = torch.cuda.is_current_stream_capturing()

    def begun(self) -> bool:
        begun, self._begun = self._begun, None
        if begun != torch.cuda.is_current_stream_capturing():
            return False
        self._gated = None
        return True

    def stock_context(self) -> None:
        self._begun = None

    def gate(self, x: torch.Tensor) -> tuple[int, int]:
        if x.data_ptr() != self._gated:
            return 0, 0
        return self.gates[self._gate].data_ptr(), self._number

    def gate_tags(self) -> torch.Tensor:
        return self.gates[self._gate]

    def outbox(self, half: int) -> int:
        return self._inboxes[half].data_ptr()

    def context_box(self, recorded: bool | None = None) -> int:
        if recorded is None:
            recorded = torch.cuda.is_current_stream_capturing()
        return self._contexts[recorded].data_ptr()

    def emptied(self) -> tuple[int, int]:
        return self.gates[self._gate].data_ptr() + 4, self._number

    def keep(self, *tensors: torch.Tensor) -> None:
        self._kept.append(tensors)

    def receive(
        self,
        residual: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float,
        edge: int,
        box: int | None = None,
        into: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = residual.shape[0]
        assert m <= INBOX_ROWS and residual.dtype == torch.float32
        if into is None:
            residual_out = torch.empty_like(residual)
            next_input = torch.empty(m, H, dtype=torch.bfloat16, device=self.device)
        else:
            residual_out, next_input = into
            assert residual_out.shape == next_input.shape == residual.shape
        before, number = 0, 0
        if self._gated is not None:
            before, number = self.gates[self._gate].data_ptr(), self._number
        self.keep(residual, residual_out, next_input)
        tags = self._next_tags(edge, next_input)
        w = next_weight.data_ptr()
        box = self.outbox(edge) if box is None else box
        pointers = (0, 0, box, 0, residual.data_ptr())
        pointers += (residual_out.data_ptr(), w, w, w, w, 0, next_input.data_ptr())
        numbers = (self.rank, eps, m, 0, *tags, number, before)
        args = struct.pack("<12QifiiQ2iQ", *pointers, *numbers)
        self._run("boundary_plain_in", args, m, beside=True)
        return residual_out, next_input

    def _run(self, name: str, args: bytes, groups: int, beside: bool = False) -> None:
        buf = ctypes.create_string_buffer(args, len(args))
        size = ctypes.c_size_t(len(args))
        extra = (ctypes.c_void_p * 5)(
            1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3
        )
        stream = torch.cuda.current_stream(self.device).cuda_stream
        grid = (groups * 512, 1, 1, 512, 1, 1)
        fn, params = _function(name, self.device.index), ctypes.addressof(extra)
        launch_ = _hip().hipExtModuleLaunchKernel
        rc = launch_(fn, *grid, 0, stream, None, params, None, None, int(beside))
        _check(rc, name)

    def convolve(
        self, x: torch.Tensor, coefs: torch.Tensor, table: torch.Tensor
    ) -> torch.Tensor:
        self._check(x, coefs, table)
        y = torch.empty_like(x)
        pointers = (t.data_ptr() for t in (x, coefs, table, y))
        self._run("convolve", struct.pack("<4Q", *pointers), x.shape[0])
        return y

    @staticmethod
    def _check(x: torch.Tensor, coefs: torch.Tensor, table: torch.Tensor) -> None:
        rows = x.shape[0]
        assert 0 < rows <= MAX_ROWS and rows % BLOCK == 0
        assert x.shape == (rows, H) and coefs.shape == (rows, 2 * TAPS * _GROUPS)
        assert table.shape == (TAPS, H) and table.dtype == torch.float32
        assert x.dtype == coefs.dtype == torch.bfloat16
        assert all(t.is_contiguous() for t in (x, coefs, table))

    def add_norm(
        self,
        branch: torch.Tensor,
        coefs: torch.Tensor,
        table: torch.Tensor,
        residual: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float,
        edge: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._check(branch, coefs, table)
        m = branch.shape[0]
        assert residual.shape == (m, H) and residual.dtype == torch.float32
        assert next_weight.dtype == torch.float32 and next_weight.numel() == H
        residual_out, next_input = torch.empty_like(residual), torch.empty_like(branch)
        self._held = (branch, coefs, residual, residual_out)
        tags = self._next_tags(edge, next_input)
        few = m <= ergo.BESIDE_ROWS
        split = min(
            ergo.BESIDE_SPLIT if few else ergo.MAX_SPLIT,
            1 << max(0, max(0, ergo.NUM_CUS // m - 1).bit_length() - 1),
        )
        w = next_weight
        tensors = (branch, coefs, self.bufs, self.uses, residual, residual_out)
        tensors += (w, w, w, w, table, next_input)
        numbers = (self.rank, eps, m, split, *tags, 0, 0)
        pointers = [t.data_ptr() for t in tensors]
        pointers[1] += TAPS * _GROUPS * 2
        args = struct.pack("<12QifiiQ2iQ", *pointers, *numbers)
        self._run("boundary_plain", args, m * (1 + split))
        return residual_out, next_input
