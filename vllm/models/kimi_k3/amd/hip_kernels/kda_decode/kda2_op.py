# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Faster KDA decode core for gfx1250, ReplaySSM path only. kda_mono_core() takes the same arguments as today's op.

kda_mono_core(fallback)(...) launches AITER's FlyDSL kernel (see flydsl_kernel), or kda2
for other layouts and for the gate order of PAIR_ROWS. Everything else goes to
`fallback`, the installed kernel.
"""

import ctypes
import functools
import os

import torch

from vllm.distributed.parallel_state import get_tensor_model_parallel_world_size
from vllm.models.kimi_k3.amd.hip_kernels import flydsl_kernel

K = 128
NUM_HEADS = 96
HEADS = (24, 12)  # heads per rank: TP4 and TP8, one kernel for each
MAX_COLS, MAX_REQUESTS = 8, 128  # rows per request, requests per step
_i32, _i64, _f32, _vp = ctypes.c_int32, ctypes.c_int64, ctypes.c_float, ctypes.c_void_p
_lib = None  # stays loaded: a captured graph may replay the kernel
_pairs = None  # the build with -DGSUM=3
PAIR_ROWS = range(33, 65)  # AITER's f_b product adds its pieces in pairs at these rows


class _Params(ctypes.Structure):
    _fields_ = (
        [
            (n, _i64)
            for n in [
                "stride_proj",
                "stride_out",
                "stride_state_slot",
                "stride_cs_slot",
                "stride_cs_dim",
                "stride_cs_pos",
                "stride_cw_group",
                "stride_cw_width",
                "stride_cw_ch",
                "stride_rec_row",
                "stride_rec_head",
                "stride_rec_tok",
            ]
        ]
        + [
            (n, _i32)
            for n in [
                "stride_idx_seq",
                "num_slots",
                "num_state_slots",
                "num_tokens",
                "num_record_rows",
                "rec_toks",
                "T",
                "HV",
                "cache_updates",
            ]
        ]
        + [("lower_bound", _f32), ("norm_eps", _f32)]
    )


def _open(name):
    lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), name))
    lib.kda_launch.argtypes = (
        [ctypes.c_int] * 4 + [_vp] * 14 + [ctypes.POINTER(_Params), _vp]
    )
    return lib


@functools.cache
def _flydsl():
    """AITER's kernels, compiled and loaded: a graph capture must not compile."""
    if not flydsl_kernel("kda_decode"):
        return None
    from aiter.ops.flydsl import kda_replay_decode_gfx1250 as flydsl

    heads = NUM_HEADS // get_tensor_model_parallel_world_size()
    if heads in flydsl.HEADS:
        flydsl.preload_kda_replay_decode(heads)
    return flydsl


def load():
    _flydsl()
    return _load()


def _load():
    global _lib, _pairs
    if _lib is None:
        _pairs = _open("libkda2_pairs.so")
        _lib = _open("libkda2.so")
    return _lib


def _has(t):
    return t is not None and t.numel() > 0


def covered(
    proj,
    w_fb,
    a_log,
    dt_bias,
    conv_w,
    conv_state,
    state,
    state_idx,
    cu,
    acc,
    norm_w,
    out,
    n,
    T,
    cache,
    rec,
    rows,
):
    """True where kda2 may run. Reads no device data."""
    if not (cache and _has(cu) and _has(acc) and _has(rec) and _has(rows)):
        return False
    HV = a_log.numel()
    if (
        HV not in HEADS
        or state_idx.dim() != 2
        or not 1 <= state_idx.size(1) <= MAX_COLS
        or state_idx.size(1) != T
    ):
        return False
    P = HV * K
    bf, f4, i4 = torch.bfloat16, torch.float32, torch.int32
    types = (
        (proj, bf),
        (w_fb, bf),
        (norm_w, bf),
        (out, bf),
        (conv_state, bf),
        (a_log, f4),
        (dt_bias, f4),
        (conv_w, f4),
    )
    types += ((state, f4), (rec, f4), (state_idx, i4), (cu, i4), (acc, i4), (rows, i4))
    if any(t.dtype != d or not t.is_cuda for t, d in types):
        return False
    if torch.cuda.current_device() != proj.device.index:
        return False
    if any(
        t.device != proj.device
        or t.layout != torch.strided
        or t.is_neg()
        or t.is_conj()
        for t, _ in types
    ):
        return False
    if (
        torch.cuda.get_device_properties(proj.device).gcnArchName.split(":")[0]
        != "gfx1250"
    ):
        return False
    ns = state_idx.size(1)
    shapes = (
        proj.dim() == 2 and proj.stride(1) == 1 and proj.size(1) >= 4 * P + K + HV,
        out.dim() == 2
        and out.stride(1) == 1
        and out.size(1) == P
        and out.size(0) == proj.size(0),
        w_fb.is_contiguous() and tuple(w_fb.shape) == (P, K),
        a_log.is_contiguous() and dt_bias.is_contiguous() and dt_bias.numel() == P,
        tuple(conv_w.shape) == (3, 4, P) and conv_w.stride(2) == 1,
        norm_w.is_contiguous() and norm_w.numel() == K,
        state.dim() == 4
        and tuple(state.shape[1:]) == (HV, K, K)
        and tuple(state.stride()[1:]) == (K * K, K, 1),
        conv_state.dim() == 3
        and conv_state.size(1) == 3 * P
        and conv_state.size(2) >= 2 + ns
        and conv_state.stride(1) == 1,
        rec.dim() == 4
        and rec.size(1) == HV
        and rec.size(2) >= ns - 1
        and rec.size(3) == 3 * K
        and rec.stride(3) == 1,
        state_idx.stride(1) == 1
        and state_idx.size(0) >= n >= 1
        and n * HV <= 65535 * 16,
        cu.is_contiguous()
        and cu.numel() > n
        and acc.is_contiguous()
        and acc.numel() >= n,
        rows.is_contiguous() and rows.numel() >= n,
    )
    if not all(shapes):
        return False
    if not (
        0 < proj.size(0) <= MAX_COLS * MAX_REQUESTS
        and n <= MAX_REQUESTS
        and 0 < min(state.shape[0], conv_state.shape[0]) < 2**31
        and n <= rec.shape[0] < 2**31
        and rec.shape[2] < 2**31
        and ns <= state_idx.stride(0) < 2**31
        and proj.shape[1]
        <= proj.stride(0)
        < 2**27  # the kernel counts row offsets in 32 bits
        and P <= out.stride(0) < 2**30
        and P <= conv_w.stride(1) < 2**29
        and 3 * P <= conv_state.stride(2) < 2**27
        and conv_state.stride(0)
        >= (conv_state.size(2) - 1) * conv_state.stride(2) + 3 * P
        and state.stride(0) >= HV * K * K
        and 3 * K <= rec.stride(2) < 2**29
        and rec.stride(1) >= (rec.size(2) - 1) * rec.stride(2) + 3 * K
        and rec.stride(0)
        >= (HV - 1) * rec.stride(1) + (rec.size(2) - 1) * rec.stride(2) + 3 * K
    ):
        return False
    # State and convolution history can be interleaved in the same paged cache.
    if torch._C._overlaps(state, conv_state):
        step = 4 * state.stride(0)
        gap = (state.data_ptr() - conv_state.data_ptr()) % step
        cs_bytes = 2 * ((conv_state.size(2) - 1) * conv_state.stride(2) + 3 * P)
        if (
            2 * conv_state.stride(0) != step
            or gap < cs_bytes
            or gap + 4 * HV * K * K > step
        ):
            return False
    for dst in (out, rec):
        if any(
            torch._C._overlaps(dst, other) for other, _ in types if other is not dst
        ):
            return False
    for dst in (state, conv_state):
        if any(
            torch._C._overlaps(dst, src)
            for src in (
                proj,
                w_fb,
                a_log,
                dt_bias,
                conv_w,
                state_idx,
                cu,
                acc,
                norm_w,
                rows,
            )
        ):
            return False
    if out is proj or rec is state:
        return False
    # the tensor loads need 16-byte addresses
    ptrs = (proj, w_fb, conv_w, conv_state, state, norm_w, out, rec)
    steps = (
        proj.stride(0) * 2,
        out.stride(0) * 2,
        conv_state.stride(0) * 2,
        conv_state.stride(2) * 2,
        state.stride(0) * 4,
    )
    steps += (
        conv_w.stride(0) * 4,
        conv_w.stride(1) * 4,
        rec.stride(0) * 4,
        rec.stride(1) * 4,
        rec.stride(2) * 4,
    )
    return all(t.data_ptr() % 16 == 0 for t in ptrs) and all(
        s % 16 == 0 and 0 < s < 2**32 for s in steps
    )


def kda_mono_core(fallback):
    """Wrap today's op; the result has the same signature."""

    def run(proj, w_fb, a_log, dt_bias, conv_w, conv_state, state, state_idx, cu_seqlens, num_acc, norm_w, out, num_seqs, T,
            lower_bound, norm_eps, cache_updates, replay_records=None, replay_record_rows=None, gate_rows=0):  # fmt: skip
        # gate_rows: rows of AITER's f_b product in this step, padded ones included. The sums
        # use its order, so a gate at a BF16 tie rounds to the same side
        rec, rows = replay_records, replay_record_rows
        head = (
            proj,
            w_fb,
            a_log,
            dt_bias,
            conv_w,
            conv_state,
            state,
            state_idx,
            cu_seqlens,
            num_acc,
            norm_w,
            out,
        )
        pairs = a_log.numel() == 24 and gate_rows in PAIR_ROWS
        flydsl = None if pairs else _flydsl()
        if flydsl is not None and flydsl.kda_replay_decode(
            *head, num_seqs, T, lower_bound, norm_eps, cache_updates, rec, rows
        ):
            return
        if covered(*head, num_seqs, T, cache_updates, rec, rows):
            s = lambda t, i: t.stride(i)  # noqa: E731
            HV = a_log.numel()
            p = _Params(
                s(proj, 0), s(out, 0), s(state, 0), s(conv_state, 0), s(conv_state, 1), s(conv_state, 2),
                s(conv_w, 0), s(conv_w, 1), s(conv_w, 2), s(rec, 0), s(rec, 1), s(rec, 2),
                s(state_idx, 0), state_idx.size(1), min(state.size(0), conv_state.size(0)), proj.size(0),
                rec.size(0), rec.size(2), T, HV, 1, lower_bound, norm_eps,
            )  # fmt: skip
            ptrs = [t.data_ptr() for t in (*head, rec, rows)]
            stream = torch.cuda.current_stream(proj.device).cuda_stream
            lib = _load()
            if pairs:
                lib = _pairs
            err = lib.kda_launch(0, 1, 1, num_seqs * HV, *ptrs, ctypes.byref(p), stream)
            if err == 0:
                return
            if err != -1:  # -1: not covered, nothing was launched
                raise RuntimeError(f"kda2 launch failed: hip error {err}")
        extra = (rec, rows) if _has(rec) else ()
        fallback(*head, num_seqs, T, lower_bound, norm_eps, cache_updates, *extra)

    return run
