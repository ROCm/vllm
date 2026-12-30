# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Matrix products around the attention of a DFlash2 block, up to 32 rows, with the convolutions
of the attention half."""

import ctypes
import functools
import os
import struct

import torch

from vllm.models.ergo.amd.ops import attention_products_gfx1250 as ergo
from vllm.models.ergo.amd.ops import draft_attention_gfx1250 as attention
from vllm.models.ergo.amd.ops.boundary_gfx1250 import _check, _hip, compile_hip
from vllm.models.ergo.amd.ops.window_attention_gfx1250 import _launcher

COLUMNS = 2560
INNER = 2048
H = 8192
MAX_ROWS = ergo.MAX_ROWS_OUTPUT
_GROUPS = COLUMNS // 80 * ergo.PARTS


def _sub(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, old
    return text.replace(old, new)


def _source() -> str:
    text = ergo._SOURCE
    text = _sub(text, "    if (t < p.rows) {\n      Deadline wait;", "    if (t < 32) {\n      Deadline wait;")
    text = _sub(
        text,
        "while (tag_load(p.gate + t * 32) != (unsigned)p.need)\n",
        "while ((int)(tag_load(p.gate + (part * 32 + t) * 32) - (unsigned)p.need) < 0)\n",
    )
    text = _sub(text, "  if (l < COLS / 4) mark(0, 32);\n  if (l < COLS / 4 && p.rows > 32) mark(32, 64);\n", "")
    text = _sub(
        text,
        "  if (p.out)\n"
        "#pragma clang loop unroll(disable)\n"
        "    for (int i = *p.real * (KS * 2 / 512) + blockIdx.x * NW + wv; i < p.rows * (KS * 2 / 512); i += p.cols / COLS * PARTS * NW)\n"
        "      ((u4 *)(p.out + (size_t)i * 512))[l] = u4{0, 0, 0, 0};\n",
        "",
    )
    text = _sub(
        text,
        "  // The weights stay in registers, the rows pass through the LDS.\n",
        "  if (l < COLS / 4) mark(0, 32);\n"
        "#pragma clang loop unroll(disable)\n"
        "  for (int i = blockIdx.x * NW + wv; i < p.rows * (KS * 2 / 512); i += p.cols / COLS * PARTS * NW)\n"
        "    ((u4 *)(p.out + (size_t)i * 512))[l] = u4{MARK, MARK, MARK, MARK};\n"
        "  if (const int i = blockIdx.x * NW + wv; i < 256)\n"
        "    ((u4 *)((char *)p.real + (size_t)i * 512))[l] = u4{MARK, MARK, MARK, MARK};\n"
        "  // The weights stay in registers, the rows pass through the LDS.\n",
    )
    text = _sub(
        text,
        "    if (l < COLS / 4)\n#pragma clang loop unroll(disable)\n      for (int r = wv; r < n; r += NW) {\n",
        '    asm volatile("s_wait_storecnt 0x0" : : : "memory");\n'
        "    if (l < COLS / 4)\n#pragma clang loop unroll(disable)\n      for (int r = wv; r < n; r += NW) {\n",
    )
    text = _sub(
        text,
        "char *const *box; const unsigned *gate; int need; };",
        "char *const *box; const unsigned *gate; int need; const f4 *table; const char *coefs; };",
    )
    text = _sub(
        text,
        "  __syncthreads();\n  marked_rows(p.x, real, mine);\n",
        "  const f4 t0 = p.table[(first / 4 + l) % 2048], t1 = p.table[2048 + (first / 4 + l) % 2048];\n"
        "  __syncthreads();\n  marked_rows(p.x, real, mine);\n"
        ""
        ""
        "  constexpr int MINE = 32 / NW;\n"
        "  float c0[MINE], c1[MINE];\n"
        "#pragma unroll\n"
        "  for (int i = 0; i < MINE; i++) {\n"
        "    const int r = min(wv + i * NW, p.rows - 1), channel = first + l % (CT * 4) * 4;\n"
        "    const unsigned short *co = (const unsigned short *)(p.coefs + ((size_t)(channel / 64) * 64 + r) * 16) + channel % 64 / 16;\n"
        ""
        "    c0[i] = lo(__scoped_atomic_load_n(co, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));\n"
        "    c1[i] = lo(__scoped_atomic_load_n(co + 4, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));\n"
        "  }\n",
    )
    text = _sub(
        text,
        "      const f4 s = r < real ? total<SP>(room, SUMS_AT, r) : f4{0, 0, 0, 0};\n",
        "      const bool front = r % 8 == 0;\n"
        "      const f4 none{0, 0, 0, 0}, a = r < real ? total<SP>(room, SUMS_AT, r) : none;\n"
        "      const f4 b = r < real && !front ? total<SP>(room, SUMS_AT, r - 1) : none;\n"
        "      const float k0 = c0[r / NW], k1 = c1[r / NW];\n"
        "      const f4 s{(t0.x + k0) * a.x + (t1.x + k1) * b.x, (t0.y + k0) * a.y + (t1.y + k1) * b.y,\n"
        "                 (t0.z + k0) * a.z + (t1.z + k1) * b.z, (t0.w + k0) * a.w + (t1.w + k1) * b.w};\n",
    )
    assert text.endswith("CODE_END\n")
    return text[: -len("CODE_END\n")] + _MARK_SETS + "CODE_END\n"


_MARK_SETS = r"""
struct SetArgs { char *sums, *outs, *ends; long part, out, end; int pieces, more, launched; };
extern "C" __global__ __launch_bounds__(NT) void mark_sets(SetArgs p) {
  const int all = 2 * PARTS_ * p.pieces;
#pragma clang loop unroll(disable)
  for (int i = blockIdx.x * NW + threadIdx.x / 32; i < all + 2 * p.more + 512; i += p.launched * NW) {
    const int o = i - all, e = o - 2 * p.more;
    char *const to = o < 0 ? p.sums + i / p.pieces * p.part + (size_t)(i % p.pieces) * 512 : e < 0 ? p.outs + o / p.more * p.out + (size_t)(o % p.more) * 512 : p.ends + e / 256 * p.end + (size_t)(e % 256) * 512;
    ((u4 *)to)[threadIdx.x % 32] = u4{MARK, MARK, MARK, MARK};
  }
}
""".replace("PARTS_", str(ergo.PARTS))


@functools.cache
def _function(name: str, device: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    code = compile_hip(_source())
    _check(hip.hipModuleLoadData(ctypes.byref(module), code), "module load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


_ENDS = 64 * 2 * attention.GROUPS
assert _ENDS * 4 == 256 * 512


_BEFORE = r"""
__device__ inline void layer_begins(const unsigned *before, int need, int rows) {
  if (!before) return;
  Deadline wait;
#pragma clang loop unroll(disable)
  while (__ballot(threadIdx.x % 32 == 0 && (int)(tag_load(before + blockIdx.x % rows * 32) - (unsigned)need) < 0)) wait.check();
}
"""


_TILES = 4
_PART_WORDS = 128
_SPLIT = (
    ("template <int J, bool SUMS> __device__ inline void parts(", "template <int J, bool SUMS, int SPLIT = 1> __device__ inline void parts("),
    (
        "  const int id = p.kvh == 2 ? by_chiplet(blockIdx.x) : blockIdx.x;\n  const int kh = p.kvh == 2 ? id >> 2 & 1 : id / p.per, g",
        ""
        ""
        "  const int tile = SPLIT > 1 ? uni(blockIdx.x / 8 % SPLIT) : 0, block = SPLIT > 1 ? blockIdx.x / (8 * SPLIT) * 8 + blockIdx.x % 8 : blockIdx.x;\n"
        "  const int q0 = tile * 16 * J;\n"
        "  const int id = p.kvh == 2 ? by_chiplet(block) : block;\n  const int kh = p.kvh == 2 ? id >> 2 & 1 : id / p.per, g",
    ),
    ("  if (one.r < 0) return;\n", "  if (one.r < 0 || q0 / 8 >= one.n) return;\n"),
    ("if (const int row = mine / 8 + k; row < n) turn_q", "if (const int row = (q0 + mine) / 8 + k; row < n) turn_q"),
    ("      const int row = (mine + k) / 8;\n", "      const int row = (q0 + mine + k) / 8;\n"),
    ("      if (slot >= 0) {\n", "      if (slot >= 0 && !tile) {\n"),
    ("row = j * 2 + (int)(l % 16 / 8);", "row = q0 / 8 + j * 2 + (int)(l % 16 / 8);"),
    (
        "      if ((mine + y) / 8 < n) store_dev(p.part + ((size_t)place * 64 + mine + y) * PART",
        "      if ((q0 + mine + y) / 8 < n) store_dev((SPLIT > 1 && p.marked ? p.marked + (size_t)group * 64 * PART : p.part + (size_t)place * 64 * PART) + (size_t)(q0 + mine + y) * PART",
    ),
    (
        '    asm volatile("s_wait_storecnt 0x0" : : : "memory");\n    if (const int query',
        '    if (SPLIT == 1 || !p.marked) asm volatile("s_wait_storecnt 0x0" : : : "memory");\n    if (const int query',
    ),
    ("if (const int query = mine + l; l < 2 * J && query / 8 < n) {", "if (const int query = mine + l; l < 2 * J && (q0 + query) / 8 < n) {"),
    ("(size_t)query * PLACES + place), \"v\"(all)", "(size_t)(q0 + query) * PLACES + place), \"v\"(all)"),
    (
        "KERNEL void attention_parts1(Args p)",
        "KERNEL void attention_tiles_sums(Args p) { PREFETCH_CODE(attention_parts1); parts<1, true, 4>(p); }\nKERNEL void attention_parts1(Args p)",
    ),
)


_LAY = r"""    if (SPLIT > 1 && p.next)
#pragma unroll
      for (int y = 0; y < 2 * J; y++) {
        const u4 none{MARK, MARK, MARK, MARK};
        asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"((u4 *)(p.next + ((size_t)group * 64 + q0 + mine + y) * PART) + l), "v"(none) : "memory");
      }
"""
_LAID = r"""  if (SPLIT > 1 && p.next) asm volatile("s_wait_storecnt 0x0" : : : "memory");
"""


def _marked_merge(merge: str) -> str:
    merge = _sub(merge, "void attention_merge(Args p)", "void attention_tiles_merge(Args p)")
    merge = _sub(merge, "(const char *)(p.part + (place * 64 + query) * PART);", "(const char *)(p.marked + (place / 2 * 64 + query) * PART);")
    merge = _sub(merge, "constexpr long STEP = 2 * 64 * PART * 4;", "constexpr long STEP = 64 * PART * 4;")
    loads = merge[merge.index("#pragma unroll\n    for (int k = 0; k < M; k++)\n      v[k] = k < mine") : merge.index("#pragma unroll\n    for (int k = 0; k < M; k++) acc += v[k];")]
    again = (
        "    for (;;) {\n" + loads + "      unsigned top = 0;\n#pragma unroll\n      for (int k = 0; k < M; k++) {\n"
        "        const u4 w = __builtin_bit_cast(u4, v[k]);\n        top = max(top, max(max(w.x, w.y), max(w.z, w.w)));\n      }\n"
        "      if (!__ballot(top == MARK)) break;\n      wait.check();\n    }\n"
    )
    return _sub(merge, loads, "#pragma clang loop unroll(disable)\n" + again)


def _attention_source() -> str:
    line = "  if (t < splits) *(unsigned *)ends = MARK;\n"
    text = _sub(attention._SOURCE, line, "")
    for old, new in _SPLIT:
        text = _sub(text, old, new)
    text = _sub(text, "  Tags tags;\n};\n", "  Tags tags; const unsigned *before; int need, rows; float *marked, *next;\n};\n" + _BEFORE)
    text = _sub(text, "    if constexpr (SUMS) load_parts(", "    if (SUMS && !m) layer_begins(p.before, p.need, p.rows);\n" + _LAY + "    if constexpr (SUMS) load_parts(")
    text = _sub(text, "  // Four dimensions a lane, once for each request of the group.\n", _LAID + "  // Four dimensions a lane, once for each request of the group.\n")
    text = _sub(
        text,
        "  Deadline wait;\n  unsigned end = 0;\n#pragma clang loop unroll(disable)\n  for (;;) {\n    if (t < splits) end",
        "  layer_begins(p.before, p.need, p.rows);\n"
        "  Deadline wait;\n  unsigned end = 0;\n#pragma clang loop unroll(disable)\n  for (;;) {\n    if (t < splits) end",
    )
    start = text.index('extern "C" __global__ __launch_bounds__(128) void attention_merge(Args p)')
    merge = text[start : text.index("// For many requests, which have few parts each")]
    first = _sub(merge, "PREFETCH_CODE(attention_merge_many)", "PREFETCH_CODE(attention_tiles_merge)")
    return _sub(text, merge, first + _marked_merge(merge))


@functools.cache
def _attention(name: str, device: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    code = compile_hip(_attention_source())
    _check(hip.hipModuleLoadData(ctypes.byref(module), code), "module load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


class DraftProducts:
    """Both products and the buffers between them and attention, shared by the draft's layers."""

    MAX_ROWS = MAX_ROWS
    SPLIT_REQUESTS = 8
    MARKED_PARTS = os.environ.get("VLLM_MUSE_DRAFT_MARKED_PARTS") != "0"

    @staticmethod
    def places(requests: int) -> int:
        return min(9 * requests, attention.GROUPS // 2 // _TILES)

    def __init__(self, comm, device: torch.device) -> None:
        self.comm, self.device = comm, device

        new = functools.partial(torch.zeros, device=device)
        self.sums = new(2, ergo.PARTS, ergo.MAX_ROWS, COLUMNS, dtype=torch.int32).fill_(-1)
        self.outputs = new(2, ergo.MAX_ROWS, INNER // 2, dtype=torch.int32).fill_(-1)
        size = 64 * 2 * attention.GROUPS * attention._PART
        self.heads = new(2, size, dtype=torch.float32)
        self.ends = self.heads[:, -_ENDS:]
        self.ends.view(torch.int32).fill_(-1)
        for tiles in range(1, attention.MAX_QUERY_LEN // 2 + 1):
            _attention(f"attention_parts{tiles}_sums", device.index)
        _attention("attention_merge", device.index)
        _attention("attention_tiles_sums", device.index)
        _attention("attention_tiles_merge", device.index)
        shape = (2, 2, attention.GROUPS // 2 // _TILES, 64 * _PART_WORDS)
        self.marked_parts = new(*shape, dtype=torch.int32).fill_(-1)
        self.turn, self.rows = 0, 0
        for name in ("qkv_product", "output_product", "mark_sets"):
            _function(name, device.index)

    @staticmethod
    def takes(qkv: torch.Tensor, output: torch.Tensor) -> bool:
        return (
            qkv.shape == (COLUMNS, H)
            and output.shape == (H, INNER)
            and all(w.dtype == torch.bfloat16 for w in (qkv, output))
            and all(w.is_contiguous() for w in (qkv, output))
        )

    def _launch(self, name: str, args: bytes, groups: int, threads=ergo._THREADS) -> None:
        assert len(args) % 8 == 0
        buf = ctypes.create_string_buffer(args, len(args))
        size = ctypes.c_size_t(len(args))
        extra = (ctypes.c_void_p * 5)(
            1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3
        )
        stream = torch.cuda.current_stream(self.device).cuda_stream
        grid = (groups * threads, 1, 1, threads, 1, 1)
        function = _attention if name.startswith("attention_") else _function
        fn, params = function(name, self.device.index), ctypes.addressof(extra)
        rc = _launcher()(fn, *grid, 0, stream, None, params, None, None, 1)
        _check(rc, name)

    def used(self, rows: int) -> tuple[torch.Tensor, ...]:
        if rows > self.MAX_ROWS:
            return ()
        used = (self.sums[:, :, :rows], self.outputs[:, :rows], self.ends)
        if self.MARKED_PARTS and rows <= 8 * self.SPLIT_REQUESTS:
            used += (self.marked_parts[self.turn][:, : self.places(-(-rows // 8))],)
        return used

    def begin(self, rows: int, full: bool = False) -> None:
        assert 0 < rows <= self.MAX_ROWS
        self.turn, self.rows = 1, rows
        if full:
            return
        sets = (self.sums, self.outputs, self.ends)
        steps = (4 * self.sums.stride(1), 4 * self.outputs.stride(0), 4 * self.ends.stride(0))
        pieces = (rows * COLUMNS * 4 // 512, rows * INNER * 2 // 512)
        args = struct.pack("<3Q3q3i4x", *(t.data_ptr() for t in sets), *steps, *pieces, 128)
        self._launch("mark_sets", args, 128)
        if self.MARKED_PARTS and rows <= 8 * self.SPLIT_REQUESTS:
            size = self.marked_parts[0].nbytes
            pointers = (self.sums.data_ptr(), self.marked_parts.data_ptr(), self.ends.data_ptr())
            args = struct.pack("<3Q3q3i4x", *pointers, steps[0], size, steps[2], 0, size // 512, 128)
            self._launch("mark_sets", args, 128)

    def qkv(self, x: torch.Tensor, weight: torch.Tensor, gate: tuple) -> torch.Tensor:
        e = self.turn = 1 - self.turn
        tensors = (x, weight, self.sums[e], self.sums[1 - e], gate[0], self.outputs[1 - e])
        pointers = (*(t.data_ptr() for t in tensors), self.ends[1 - e].data_ptr())
        args = struct.pack("<7Q3i4x", *pointers, self.rows, COLUMNS, gate[1])
        self._launch("qkv_product", args, _GROUPS)
        return self.sums[e]

    @staticmethod
    def takes_requests(requests: int) -> bool:
        return requests <= attention.FEW_REQUESTS

    def attention(self, cache, table, seq_lens, starts, longest, slots, q_norm, k_norm, eps, scale, positions, turn, window, causal, before=(0, 0)) -> None:
        requests, page, out = seq_lens.shape[0], cache.shape[2], self.outputs[self.turn]
        heads, per = 16, attention.GROUPS // 2
        tiles = (longest + 1) // 2
        split = longest == 2 * _TILES and requests <= self.SPLIT_REQUESTS
        if split:
            per //= _TILES
        assert cache.shape[1] == 2 and longest <= attention.MAX_QUERY_LEN
        assert self.takes_requests(requests)
        assert starts.dtype == seq_lens.dtype == torch.int32
        assert slots.dtype == positions.dtype == torch.int64
        tensors = (self.sums[self.turn], cache, table, seq_lens, starts, slots, q_norm, k_norm)
        tensors += (self.heads[self.turn], out, positions, turn)
        args = struct.pack(
            "<12Q3q10i2f",
            *(t.data_ptr() for t in tensors),
            *(2 * n for n in cache.stride()[:3]),
            *(heads, 2, page, page.bit_length() - 1, table.stride(0)),
            *(requests, per, longest, window, int(causal), eps, scale * 1.4426950408889634),
        )
        args += struct.pack("<4Q2i", 0, 0, 0, out.data_ptr(), 0, 2 * per)
        marked = split and self.MARKED_PARTS
        assert not marked or window <= 2048
        parts = [self.marked_parts[k].data_ptr() if marked else 0 for k in (self.turn, 1 - self.turn)]
        args += struct.pack("<Q2i2Q", *before, self.rows, *parts)
        name = "attention_tiles_sums" if split else f"attention_parts{tiles}_sums"
        self._launch(name, args, 2 * per * (_TILES if split else 1))
        self._launch("attention_tiles_merge" if marked else "attention_merge", args, self.rows * heads, 128)

    def output(self, weight, table, coefs, real: torch.Tensor, emptied=(0, 0)) -> None:
        wide = H // 64 if self.rows <= ergo.FEW_ROWS else ergo._WIDE
        pointers = (self.outputs[self.turn].data_ptr(), weight.data_ptr(), 0)
        args = struct.pack("<3QQ4i", *pointers, real.data_ptr(), self.rows, H, wide, self.comm.rank)
        args += struct.pack("<2Qi4x", self.comm.outbox(0), *emptied)
        args += struct.pack("<2Q", table.data_ptr(), coefs.data_ptr())
        self._launch("output_product", args, wide + (H - wide * 64) // 32)
