# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BF16 GEMM of large prefill steps that starts beside the exchange writing its input: one tile a
workgroup, tiles in the order in which their rows are complete."""

import torch

from vllm.triton_utils import gl, gluon
from vllm.triton_utils.argument_block import arguments, pack

from . import row_tags_gfx1250 as row_tags
from .row_tags_gfx1250 import (
    Arriving,
    launch_beside,
    order_is_there,
    ready_order,
    wait_rows,
)

HIDDEN = 8192
_WAVES = 4


@gluon.jit
def _lds_to_stores(num_warps: gl.constexpr):
    lanes = gl.arange(
        0, 32 * num_warps, layout=gl.BlockedLayout([1], [32], [num_warps], [0])
    )
    gl.inline_asm_elementwise(
        "s_wait_alu depctr_vm_vsrc(0)\n\tv_mov_b32_e32 $0, 0\n\t"
        "s_wait_alu depctr_va_vdst(0)\n\ts_mov_b32 exec_lo, 0x3f\n\tds_or_b32 $0, $0\n\t"
        "s_mov_b32 exec_lo, -1\n\ts_wait_dscnt 0x0\n\ts_wait_alu depctr_vm_vsrc(0)",
        "=&v,v",
        args=[lanes],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit(do_not_specialize=["number", "M"])
def _gemm(
    x_ptr,
    w_ptr,
    out_ptr,
    order_ptr,
    tags_ptr,
    stop_ptr,
    number,
    M,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    BUFFERS: gl.constexpr,
    LDS_X: gl.constexpr,
    LDS_W: gl.constexpr,
    LDS_OUT: gl.constexpr,
    WMMA: gl.constexpr,
    OPERAND_X: gl.constexpr,
    OPERAND_W: gl.constexpr,
    LIMIT: gl.constexpr,
):
    columns = gl.cdiv(N, BLOCK_N)
    group = gl.program_id(axis=0)
    first = gl.load(order_ptr + group // columns) * BLOCK_M
    column = (group % columns) * BLOCK_N
    wait_rows(tags_ptr, number, stop_ptr, first, BLOCK_M, M, LIMIT)

    x_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=x_ptr + first.to(gl.int64) * K,
        shape=(M - first, K),
        strides=(K, 1),
        block_shape=(BLOCK_M, BLOCK_K),
        layout=LDS_X,
    )
    w_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=w_ptr + column.to(gl.int64) * K,
        shape=(N - column, K),
        strides=(K, 1),
        block_shape=(BLOCK_N, BLOCK_K),
        layout=LDS_W,
    )
    xs = gl.allocate_shared_memory(
        x_ptr.type.element_ty, [BUFFERS, BLOCK_M, BLOCK_K], LDS_X
    )
    ws = gl.allocate_shared_memory(
        x_ptr.type.element_ty, [BUFFERS, BLOCK_N, BLOCK_K], LDS_W
    )

    loaded = 0
    used = 0
    for _ in gl.static_range(BUFFERS - 1):
        gl.amd.gfx1250.tdm.async_load(x_desc, [0, 0], xs.index(loaded % BUFFERS))
        gl.amd.gfx1250.tdm.async_load(w_desc, [0, 0], ws.index(loaded % BUFFERS))
        x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, BLOCK_K])
        w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, BLOCK_K])
        loaded += 1
    gl.amd.gfx1250.tdm.async_wait((BUFFERS - 2) * 2)
    a = gl.amd.cdna4.async_copy.load_shared_relaxed(xs.index(0), OPERAND_X)
    b = gl.amd.cdna4.async_copy.load_shared_relaxed(ws.index(0).permute([1, 0]), OPERAND_W)
    out = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA)
    for _ in range(K // BLOCK_K - (BUFFERS - 1)):
        out = gl.amd.gfx1250.wmma(a, b, out)
        gl.amd.gfx1250.tdm.async_load(x_desc, [0, 0], xs.index(loaded % BUFFERS))
        gl.amd.gfx1250.tdm.async_load(w_desc, [0, 0], ws.index(loaded % BUFFERS))
        x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, BLOCK_K])
        w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, BLOCK_K])
        gl.amd.gfx1250.tdm.async_wait((BUFFERS - 2) * 2)
        loaded += 1
        used += 1
        a = gl.amd.cdna4.async_copy.load_shared_relaxed(xs.index(used % BUFFERS), OPERAND_X)
        b = gl.amd.cdna4.async_copy.load_shared_relaxed(ws.index(used % BUFFERS).permute([1, 0]), OPERAND_W)
    for i in gl.static_range(BUFFERS - 2):
        gl.amd.gfx1250.tdm.async_wait((BUFFERS - 3 - i) * 2)
        used += 1
        next_a = gl.amd.cdna4.async_copy.load_shared_relaxed(xs.index(used % BUFFERS), OPERAND_X)
        next_b = gl.amd.cdna4.async_copy.load_shared_relaxed(ws.index(used % BUFFERS).permute([1, 0]), OPERAND_W)
        out = gl.amd.gfx1250.wmma(a, b, out)
        a = next_a
        b = next_b
    out = gl.amd.gfx1250.wmma(a, b, out)

    outs = gl.allocate_shared_memory(
        out_ptr.type.element_ty, [BLOCK_M, BLOCK_N], LDS_OUT
    )
    outs.store(out.to(out_ptr.type.element_ty))
    _lds_to_stores(gl.num_warps())
    gl.barrier()
    out_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=out_ptr,
        shape=(M, N),
        strides=(N, 1),
        block_shape=(BLOCK_M, BLOCK_N),
        layout=LDS_OUT,
    )
    gl.amd.gfx1250.tdm.async_store(out_desc, [first, column], outs)
    gl.amd.gfx1250.tdm.async_wait(0)


class BesideGemm:
    """`x @ weight.t()` for one shape of weight, compiled at load."""

    def __init__(self, columns: int, device: torch.device) -> None:
        from aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_a16w16 import (
            create_shared_layouts,
            create_wmma_layouts,
        )

        self.rows, self.cols, k, buffers = row_tags.QKV_TILE_ROWS, 256, 128, 3
        assert columns % self.cols == 0
        self.columns, self.device = columns, device
        wmma, operand_x, operand_w = create_wmma_layouts(_WAVES)
        lds_x, lds_w = create_shared_layouts(self.rows, self.cols, k, "TN", 16)
        pad = gl.PaddedSharedLayout.with_identity_for
        x = torch.zeros(self.rows, HIDDEN, dtype=torch.bfloat16, device=device)
        w = torch.zeros(self.cols, HIDDEN, dtype=torch.bfloat16, device=device)
        words = torch.zeros(self.rows + 4, dtype=torch.int64, device=device)
        self.kernel = _gemm[(1,)](
            x,
            w,
            torch.empty(self.rows, columns, dtype=torch.bfloat16, device=device),
            words.int(),
            words.int(),
            words,
            0,
            self.rows,
            N=columns,
            K=HIDDEN,
            BLOCK_M=self.rows,
            BLOCK_N=self.cols,
            BLOCK_K=k,
            BUFFERS=buffers,
            LDS_X=lds_x,
            LDS_W=lds_w,
            LDS_OUT=pad([[self.cols, 8]], [self.rows, self.cols], [1, 0]),
            WMMA=wmma,
            OPERAND_X=operand_x,
            OPERAND_W=operand_w,
            LIMIT=row_tags.DEADLINE_TICKS,
            num_warps=_WAVES,
        )
        reads = "".join(form for form, _ in arguments(self.kernel, [0] * 8))
        assert reads == "Q" * 6 + "ii" + "QQ", f"the kernel reads {reads}"
        torch.cuda.synchronize(device)

    def blocker(self, weight: torch.Tensor) -> str | None:
        good = weight.dtype == torch.bfloat16 and weight.is_contiguous()
        if good and tuple(weight.shape) == (self.columns, HIDDEN):
            return None
        return f"weight {weight.dtype} {tuple(weight.shape)}, strides {weight.stride()}"

    def __call__(
        self, x: torch.Tensor, weight: torch.Tensor, arriving: Arriving
    ) -> torch.Tensor:
        rows = x.shape[0]
        assert rows == arriving.rows and x.stride() == (HIDDEN, 1)
        out = torch.empty(rows, self.columns, dtype=torch.bfloat16, device=self.device)
        there = order_is_there(rows, self.rows, self.device)
        order = ready_order(rows, self.rows, self.device)
        number = arriving.number - (1 << 32 if arriving.number >> 31 else 0)
        args = [p.data_ptr() for p in (x, weight, out, order)]
        args += [arriving.tags, arriving.stop, number, rows]
        meta = self.kernel.metadata
        groups = order.numel() * (self.columns // self.cols)
        launch_beside(
            self.kernel.function,
            groups,
            meta.num_warps * 32,
            meta.shared,
            pack(arguments(self.kernel, args)),
            self.device,
            barrier=not there,
        )
        return out
