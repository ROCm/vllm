# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host side of the DSpark draft monokernels (gfx1250, one TP4 rank of Kimi-K3.1).

Builds `csrc/dspark_mono_gfx1250.cu` with hipcc, refuses a build with register
spills, and launches the kernels on the current torch stream. Every device
pointer is checked non-null and every HIP return code raises before any sync.
"""

import ctypes
import hashlib
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import torch

HIDDEN, INTER, HEAD_DIM, Q_HEADS, KV_HEADS, NUM_LAYERS = 7168, 3584, 64, 24, 4, 5
Q_SIZE, KV_SIZE = Q_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
QKV_ROWS, CTX_ROWS, MARKOV_RANK = Q_SIZE + 2 * KV_SIZE, NUM_LAYERS * 2 * KV_SIZE, 512
MAX_SEGMENTS, MAX_QUERY_LEN, MAX_MARKOV_REQS = 32, 8, 16
# Largest dynamic LDS per CTA known to run 256 CTAs on gfx1250; larger is refused.
MAX_DYNAMIC_LDS = 139264
SOURCE = Path(__file__).parent / "csrc" / "dspark_mono_gfx1250.cu"
_P, _I64, _I32, _F32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_float


class _KvView(ctypes.Structure):
    _fields_ = [
        ("kc", _P),
        ("vc", _P),
        ("slot_map", _P),
        ("s_blk", _I64),
        ("s_slot", _I64),
    ]
    _fields_ += [("s_head", _I64), ("block_size", _I32), ("_pad", _I32)]


class _QkvArgs(ctypes.Structure):
    _fields_ = [
        (n, _P) for n in ("res_in", "h_in", "res_out", "w_norm", "w_qkv", "w_q_norm")
    ]
    _fields_ += [
        (n, _P) for n in ("w_k_norm", "cos_sin", "positions", "part", "q_out", "cnt")
    ]
    _fields_ += [("kv", _KvView), ("S", _I32), ("eps", _F32)]


class _CtxArgs(ctypes.Structure):
    _fields_ = [
        (n, _P) for n in ("x", "w_norm", "w_kv", "w_k_norms", "cos_sin", "positions")
    ]
    _fields_ += [
        ("part", _P),
        ("cnt", _P),
        ("kv", _KvView * NUM_LAYERS),
        ("M", _I32),
        ("eps", _F32),
    ]


class _AttnArgs(ctypes.Structure):
    _fields_ = [
        (n, _P) for n in ("q", "kc", "vc", "block_table", "query_start_loc", "seq_lens")
    ]
    _fields_ += [(n, _P) for n in ("seg_o", "seg_m", "seg_l", "attn_out", "cnt")]
    _fields_ += [(n, _I64) for n in ("s_blk", "s_slot", "s_head")]
    _fields_ += [
        (n, _I32)
        for n in ("block_size", "bt_stride", "num_seqs", "n_seg", "S", "window")
    ]
    _fields_ += [("scale", _F32), ("_pad", _I32)]


class _MarkovArgs(ctypes.Structure):
    _fields_ = [(n, _P) for n in ("w1", "w2", "base_logits", "input_ids", "anchor_idx")]
    _fields_ += [
        (n, _P) for n in ("draft_tokens", "idx_map", "sample_pos", "temperature")
    ]
    _fields_ += [(n, _P) for n in ("seeds", "cache", "g_best", "cnt")]
    _fields_ += [(n, _I64) for n in ("tokens_stride", "cache_s0", "cache_s1")]
    _fields_ += [(n, _I32) for n in ("num_reqs", "n_spec", "step", "vocab")]


def build_library(cache_dir: str | Path | None = None) -> Path:
    """Compile the kernels (cached by source hash); raise if any kernel spills."""
    hipcc = shutil.which("hipcc")
    if hipcc is None:
        raise RuntimeError("rocm_dspark_draft_monokernel needs hipcc on PATH")
    src = SOURCE.read_bytes()
    out_dir = Path(cache_dir or Path.home() / ".cache" / "vllm" / "dspark_mono")
    out_dir.mkdir(parents=True, exist_ok=True)
    lib = out_dir / f"libdspark_mono_gfx1250_{hashlib.sha256(src).hexdigest()[:16]}.so"
    if lib.exists():
        return lib
    asm = lib.with_suffix(".s")
    flags = [hipcc, "-O3", "--offload-arch=gfx1250"]
    subprocess.run(
        [*flags, "--cuda-device-only", "-S", "-o", str(asm), str(SOURCE)], check=True
    )
    spills = [
        int(v) for v in re.findall(r"\.[sv]gpr_spill_count:\s+(\d+)", asm.read_text())
    ]
    if len(spills) != 14 or any(spills):
        raise RuntimeError(f"dspark monokernel build has register spills: {spills}")
    tmp = lib.with_suffix(".tmp.so")
    subprocess.run(
        [*flags, "-fPIC", "-shared", "-o", str(tmp), str(SOURCE)], check=True
    )
    tmp.replace(lib)
    return lib


def swa_segments(num_seqs: int) -> int:
    """Segment count aiter swa_split_attention uses for one query block per sequence."""
    fill = num_seqs * KV_HEADS
    return 32 if fill <= 16 else 16 if fill <= 32 else 8 if fill <= 128 else 4


class DSparkMono:
    """Kernel library + scratch buffers for one rank; launches go to torch's stream."""

    def __init__(
        self,
        lib_path: str | Path,
        device: torch.device,
        max_rows: int,
        max_seqs: int,
        max_ctx: int = 32,
    ) -> None:
        self.lib = ctypes.CDLL(str(lib_path))
        sizes = (_I32 * 5)()
        self.lib.dspark_mono_abi(sizes)
        want = [
            ctypes.sizeof(c)
            for c in (_KvView, _QkvArgs, _CtxArgs, _AttnArgs, _MarkovArgs)
        ]
        if list(sizes) != want:
            raise RuntimeError(
                f"dspark monokernel ABI mismatch: {list(sizes)} != {want}"
            )
        for name in ("qkv", "attn", "ctx_kv", "markov"):
            getattr(self.lib, f"dspark_mono_{name}").argtypes = [_P, _P]
        self.lib.dspark_mono_rowpar.argtypes = [_P, _P, _P, _I32, _I32, _I32, _P]
        self.lib.dspark_mono_gate_up.argtypes = [_P] * 6 + [_I32, _F32, _P]
        self.lib.dspark_mono_final_norm.argtypes = [_P] * 4 + [_I32, _F32, _P]
        lds = (_I32 * 7)()
        self.lib.dspark_mono_lds(lds)
        if max(lds) > MAX_DYNAMIC_LDS:
            raise RuntimeError(
                f"dspark monokernel dynamic LDS over the cap: {list(lds)}"
            )
        self.lds_bytes = list(lds)
        self._check(self.lib.dspark_mono_init(), "hipFuncSetAttribute")
        self.max_rows, self.max_seqs, self.max_ctx = max_rows, max_seqs, max_ctx

        def buf(*shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
            return torch.zeros(*shape, dtype=dtype, device=device)

        f32, i32 = torch.float32, torch.int32
        self.res = [buf(max_rows, HIDDEN), buf(max_rows, HIDDEN)]
        self.h_attn, self.h_mlp = buf(max_rows, HIDDEN), buf(max_rows, HIDDEN)
        self.out, self.act = buf(max_rows, HIDDEN), buf(max_rows, INTER)
        self.q, self.attn_out = buf(max_rows, Q_SIZE), buf(max_rows, Q_SIZE)
        self.part = buf(2 * max_rows * QKV_ROWS, dtype=f32)
        self.seg_o = buf(max_rows * Q_HEADS * MAX_SEGMENTS * HEAD_DIM, dtype=f32)
        self.seg_m = buf(max_rows * Q_HEADS * MAX_SEGMENTS, dtype=f32)
        self.seg_l = buf(max_rows * Q_HEADS * MAX_SEGMENTS, dtype=f32)
        self.ctx_part = buf(max_ctx * CTX_ROWS, dtype=f32)
        # Last-arriving-CTA counters and Markov argmax keys: zero between launches.
        self.cnt_qkv, self.cnt_ctx = buf(32, dtype=i32), buf(40, dtype=i32)
        self.cnt_attn, self.cnt_markov = (
            buf(max_seqs * KV_HEADS, dtype=i32),
            buf(1, dtype=i32),
        )
        self.g_best = buf(MAX_MARKOV_REQS, dtype=torch.int64)
        self.zero_temp = buf(1, dtype=f32)

    @staticmethod
    def _check(rc: int, what: str) -> None:
        if rc != 0:
            raise RuntimeError(f"dspark monokernel {what} failed with HIP code {rc}")

    @staticmethod
    def _ptr(t: torch.Tensor, dtype: torch.dtype, min_elems: int = 1) -> int:
        """Device pointer of a dense tensor: never null, aligned, large enough."""
        ptr = t.data_ptr()
        ok = (
            t.is_cuda
            and t.dtype == dtype
            and t.stride(-1) == 1
            and t.numel() >= min_elems
        )
        # BF16/FP32 data is read as 128-bit packs; integer metadata as scalars.
        align = 16 if dtype.is_floating_point else t.element_size()
        if not ok or ptr == 0 or ptr % align != 0:
            raise RuntimeError(
                f"dspark monokernel bad tensor: {t.dtype} {tuple(t.shape)} ptr={ptr:#x}"
            )
        return ptr

    @staticmethod
    def _stream() -> int:
        return torch.cuda.current_stream().cuda_stream

    def _kv_view(
        self, key_cache: torch.Tensor, value_cache: torch.Tensor, slot_map: torch.Tensor
    ) -> _KvView:
        """K/V views [blocks, block_size, kv_heads, 64] of one layer's BF16 cache."""
        bf, st = torch.bfloat16, key_cache.stride()
        ok = (
            key_cache.shape[2:] == (KV_HEADS, HEAD_DIM)
            and value_cache.shape == key_cache.shape
            and value_cache.stride() == st
            and key_cache.shape[0] * key_cache.shape[1] < 2**31
        )
        if not ok:
            raise RuntimeError(
                f"dspark monokernel bad KV cache view {tuple(key_cache.shape)}"
            )
        return _KvView(
            self._ptr(key_cache, bf),
            self._ptr(value_cache, bf),
            self._ptr(slot_map, torch.int64),
            st[0],
            st[1],
            st[2],
            key_cache.shape[1],
            0,
        )

    def qkv(
        self,
        w: dict[str, torch.Tensor],
        cos_sin: torch.Tensor,
        res_in: torch.Tensor,
        h_in: torch.Tensor | None,
        res_out: torch.Tensor | None,
        positions: torch.Tensor,
        kv: _KvView,
        eps: float,
    ) -> None:
        """Residual add + input norm + qkv + q/k norm + RoPE + KV insert, 1 launch.

        Writes q to `self.q` and, with `h_in`, the summed residual to `res_out`.
        """
        bf, rows, p = torch.bfloat16, positions.shape[0], self._ptr
        if not 1 <= rows <= self.max_rows or (h_in is not None) != (
            res_out is not None
        ):
            raise RuntimeError(f"dspark monokernel bad qkv call: {rows} rows")
        qa = _QkvArgs(
            p(res_in, bf, rows * HIDDEN),
            p(h_in, bf, rows * HIDDEN) if h_in is not None else None,
            p(res_out, bf, rows * HIDDEN) if res_out is not None else None,
            p(w["input_norm"], bf, HIDDEN),
            p(w["qkv"], bf, QKV_ROWS * HIDDEN),
            p(w["q_norm"], bf, HEAD_DIM),
            p(w["k_norm"], bf, HEAD_DIM),
            p(cos_sin, bf),
            p(positions, torch.int64, rows),
            p(self.part, torch.float32),
            p(self.q, bf),
            p(self.cnt_qkv, torch.int32),
            kv,
            rows,
            eps,
        )
        rc = self.lib.dspark_mono_qkv(ctypes.byref(qa), self._stream())
        self._check(rc, "qkv launch")

    def backbone(
        self,
        layers: list[dict[str, torch.Tensor]],
        w_final_norm: torch.Tensor,
        cos_sin: torch.Tensor,
        x: torch.Tensor,
        positions: torch.Tensor,
        attn: list[dict],
        eps: float,
        window: int,
        all_reduce: Callable[[torch.Tensor], torch.Tensor] | None = None,
        gemm: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        attention: Callable[[torch.Tensor, dict, torch.Tensor], None] | None = None,
        gate_up: Callable | None = None,
        final_norm: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """5 layers + final norm; `all_reduce` runs after o_proj/down.

        Each callable replaces one monokernel stage with the stock kernels:
        `gemm(x, w)` for o_proj and down, `attention(q, meta, out)`,
        `gate_up(res, h, w) -> (act, new_res)` and `final_norm(res, h) -> out`.
        The fused qkv launch always runs here.
        """
        bf, f32, i32 = torch.bfloat16, torch.float32, torch.int32
        rows = x.shape[0]
        if not 1 <= rows <= self.max_rows or len(layers) != NUM_LAYERS:
            raise RuntimeError(f"dspark monokernel bad backbone shape: {rows} rows")
        p, lib, stream = self._ptr, self.lib, self._stream()
        res_in, h_in, flip = x, None, 0
        for w, meta in zip(layers, attn, strict=True):
            num_seqs = meta["num_seqs"]
            if not 1 <= num_seqs <= self.max_seqs:
                raise RuntimeError(f"dspark monokernel bad num_seqs {num_seqs}")
            kv = self._kv_view(
                meta["key_cache"], meta["value_cache"], meta["slot_mapping"]
            )
            res_out = self.res[flip][:rows] if h_in is not None else None
            self.qkv(w, cos_sin, res_in, h_in, res_out, positions, kv, eps)
            if res_out is not None:
                res_in, flip = res_out, flip ^ 1
            if attention is not None:
                attention(
                    self.q[:rows].view(rows, Q_HEADS, HEAD_DIM),
                    meta,
                    self.attn_out[:rows].view(rows, Q_HEADS, HEAD_DIM),
                )
            else:
                aa = _AttnArgs(
                    p(self.q, bf),
                    kv.kc,
                    kv.vc,
                    p(meta["block_table"], i32),
                    p(meta["query_start_loc"], i32, num_seqs + 1),
                    p(meta["seq_lens"], i32, num_seqs),
                    p(self.seg_o, f32),
                    p(self.seg_m, f32),
                    p(self.seg_l, f32),
                    p(self.attn_out, bf),
                    p(self.cnt_attn, i32),
                    kv.s_blk,
                    kv.s_slot,
                    kv.s_head,
                    kv.block_size,
                    meta["block_table"].stride(0),
                    num_seqs,
                    swa_segments(num_seqs),
                    rows,
                    window,
                    HEAD_DIM**-0.5,
                    0,
                )
                self._check(
                    lib.dspark_mono_attn(ctypes.byref(aa), stream), "attention launch"
                )
            if gemm is not None:
                h_in = gemm(self.attn_out[:rows], w["o_proj"])
            else:
                rc = lib.dspark_mono_rowpar(
                    p(self.attn_out, bf),
                    p(w["o_proj"], bf, HIDDEN * Q_SIZE),
                    p(self.h_attn, bf),
                    rows,
                    Q_SIZE,
                    HIDDEN,
                    stream,
                )
                self._check(rc, "o_proj launch")
                h_in = self.h_attn[:rows]
            if all_reduce is not None:
                h_in = all_reduce(h_in)
            if gate_up is not None:
                act, res_in = gate_up(res_in, h_in, w)
            else:
                res_out = self.res[flip][:rows]
                rc = lib.dspark_mono_gate_up(
                    p(res_in, bf, rows * HIDDEN),
                    p(h_in, bf, rows * HIDDEN),
                    p(res_out, bf),
                    p(w["post_norm"], bf, HIDDEN),
                    p(w["gate_up"], bf, 2 * INTER * HIDDEN),
                    p(self.act, bf),
                    rows,
                    eps,
                    stream,
                )
                self._check(rc, "gate_up launch")
                res_in, flip = res_out, flip ^ 1
                act = self.act[:rows]
            if gemm is not None:
                h_in = gemm(act, w["down"])
            else:
                rc = lib.dspark_mono_rowpar(
                    p(act, bf, rows * INTER),
                    p(w["down"], bf, HIDDEN * INTER),
                    p(self.h_mlp, bf),
                    rows,
                    INTER,
                    HIDDEN,
                    stream,
                )
                self._check(rc, "down launch")
                h_in = self.h_mlp[:rows]
            if all_reduce is not None:
                h_in = all_reduce(h_in)
        if final_norm is not None:
            return final_norm(res_in, h_in)
        return self.final_norm(res_in, h_in, w_final_norm, eps)

    def final_norm(
        self, res_in: torch.Tensor, h_in: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> torch.Tensor:
        """Final residual add + RMSNorm, 1 launch; returns a view of `self.out`."""
        bf, rows, p = torch.bfloat16, h_in.shape[0], self._ptr
        if not 1 <= rows <= self.max_rows:
            raise RuntimeError(f"dspark monokernel bad final norm shape: {rows} rows")
        rc = self.lib.dspark_mono_final_norm(
            p(res_in, bf, rows * HIDDEN),
            p(h_in, bf, rows * HIDDEN),
            p(weight, bf, HIDDEN),
            p(self.out, bf),
            rows,
            eps,
            self._stream(),
        )
        self._check(rc, "final norm launch")
        return self.out[:rows]

    def context_kv(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        w_hidden_norm: torch.Tensor,
        w_fused_kv: torch.Tensor,
        w_k_norms: torch.Tensor,
        cos_sin: torch.Tensor,
        caches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        eps: float,
    ) -> None:
        """Hidden norm + 5-layer K/V GEMM + k norm + RoPE + cache insert in 1 launch."""
        bf, rows = torch.bfloat16, x.shape[0]
        if not 1 <= rows <= self.max_ctx or len(caches) != NUM_LAYERS:
            raise RuntimeError(f"dspark monokernel bad context shape: {rows} rows")
        p = self._ptr
        views = (_KvView * NUM_LAYERS)(*[self._kv_view(*c) for c in caches])
        ca = _CtxArgs(
            p(x, bf, rows * HIDDEN),
            p(w_hidden_norm, bf, HIDDEN),
            p(w_fused_kv, bf, CTX_ROWS * HIDDEN),
            p(w_k_norms, bf, NUM_LAYERS * HEAD_DIM),
            p(cos_sin, bf),
            p(positions, torch.int64, rows),
            p(self.ctx_part, torch.float32),
            p(self.cnt_ctx, torch.int32),
            views,
            rows,
            eps,
        )
        rc = self.lib.dspark_mono_ctx_kv(ctypes.byref(ca), self._stream())
        self._check(rc, "context KV launch")

    def markov(
        self,
        w1: torch.Tensor,
        w2: torch.Tensor,
        base_logits: torch.Tensor,
        input_ids: torch.Tensor,
        anchor_idx: torch.Tensor,
        draft_tokens: torch.Tensor,
        idx_map: torch.Tensor,
        sample_pos: torch.Tensor,
        temperature: torch.Tensor | None,
        seeds: torch.Tensor,
        cache: torch.Tensor | None,
        num_reqs: int,
        n_spec: int,
    ) -> None:
        """One launch per draft position; `temperature=None` is greedy (no cache)."""
        bf, i64, vocab = torch.bfloat16, torch.int64, w2.shape[0]
        ok = (
            1 <= num_reqs <= MAX_MARKOV_REQS
            and w2.shape == (vocab, MARKOV_RANK)
            and w1.shape[1] == MARKOV_RANK
            and w1.shape[0] >= vocab
            and vocab % 16 == 0
            and base_logits.shape == (num_reqs * n_spec, vocab)
            and base_logits.is_contiguous()
            and draft_tokens.shape[1] >= n_spec
            and (
                cache is None or (cache.shape[1] >= n_spec and cache.shape[2] >= vocab)
            )
        )
        if not ok:
            raise RuntimeError("dspark monokernel bad Markov shapes")
        p = self._ptr
        temp = (
            self.zero_temp.expand(idx_map.shape[0])
            if temperature is None
            else temperature
        )
        if temperature is None:
            idx_map = torch.zeros_like(idx_map[: num_reqs * n_spec])
        ma = _MarkovArgs(
            p(w1, bf),
            p(w2, bf),
            p(base_logits, bf),
            p(input_ids, torch.int32),
            p(anchor_idx, i64, num_reqs),
            p(draft_tokens, i64),
            p(idx_map, i64, num_reqs * n_spec),
            p(sample_pos, i64, num_reqs * n_spec),
            temp.data_ptr() if temperature is None else p(temp, torch.float32),
            p(seeds, i64),
            p(cache, bf) if cache is not None else None,
            p(self.g_best, i64),
            p(self.cnt_markov, torch.int32),
            draft_tokens.stride(0),
            cache.stride(0) if cache is not None else 0,
            cache.stride(1) if cache is not None else 0,
            num_reqs,
            n_spec,
            0,
            vocab,
        )
        stream = self._stream()
        for step in range(n_spec):
            ma.step = step
            rc = self.lib.dspark_mono_markov(ctypes.byref(ma), stream)
            self._check(rc, f"markov step {step} launch")
