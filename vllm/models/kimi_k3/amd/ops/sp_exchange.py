# SPDX-License-Identifier: Apache-2.0
"""Four-rank gathers of contiguous, aligned, row-local Kimi projections."""

import torch
import torch.distributed._symmetric_memory as symm_mem

from vllm.triton_utils import tl, triton


@triton.jit
def _publish(
    X,
    Latent,
    Logits,
    Dest,
    rank,
    size,
    PACK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Express all three regions in 32-bit words so FP32 scores stay exact.
    pid = tl.program_id(0)
    nx = size * 3584
    nl = size * 1792
    ng = size * 896
    for block in range(
        pid, (nx + nl + ng if PACK else nx) // BLOCK, tl.num_programs(0)
    ):
        start = block * BLOCK
        index = start + tl.arange(0, BLOCK)
        if PACK:
            if start < nx:
                val = tl.load(X + index)
                off = rank * nx + index
            elif start < nx + nl:
                val = tl.load(Latent + (index - nx))
                off = 4 * nx + rank * nl + (index - nx)
            else:
                val = tl.load(Logits + (index - nx - nl))
                off = 4 * (nx + nl) + rank * ng + (index - nx - nl)
        else:
            val = tl.load(X + index)
            off = rank * nx + index
        for j in tl.static_range(4):
            peer = (pid + j + rank + 1) % 4
            dst = tl.load(Dest + peer).to(tl.pointer_type(tl.int32))
            tl.store(tl.multiple_of(dst, 16) + off, val)


class Exchange:
    """Return borrowed views for one stream. The next publish reuses them."""

    def __init__(self, tp, dev):
        if tp.world_size != 4:
            raise ValueError("Expected four local ranks")
        self.rank = tp.rank_in_group
        self.buf = symm_mem.empty((8192 * 6272,), dtype=torch.int32, device=dev)
        # The new buffer and its signal flags are cleared without a wait. A late
        # clear would erase the signals of peers that are in their first barrier.
        torch.cuda.synchronize(dev)
        self.handle = symm_mem.rendezvous(self.buf, tp.device_group.group_name)
        ptrs = self.handle.buffer_ptrs
        if len(ptrs) != 4 or not all(p and p % 256 == 0 for p in ptrs):
            raise RuntimeError("Invalid SP4 exchange buffer")
        self.ptrs = torch.tensor(ptrs, device=dev, dtype=torch.int64)

    def publish(self, rows, y, latent=None, logits=None):
        size = rows.size
        pack = latent is not None
        if not 0 < size <= 2048 or size % 16:
            raise ValueError("SP4 local row count must be aligned to 16")
        inputs = [(y, 7168, torch.bfloat16)]
        if pack:
            inputs += [(latent, 3584, torch.bfloat16), (logits, 896, torch.float32)]
        for x, width, dtype in inputs:
            if (
                x.shape != (size, width)
                or x.dtype != dtype
                or x.device != self.buf.device
                or not x.is_contiguous()
            ):
                raise RuntimeError("SP4 tensor layout mismatch")
        shared = y.view(torch.int32)
        self.handle.barrier(channel=0)
        _publish[(512,)](
            shared,
            latent.view(torch.int32) if pack else shared,
            logits.view(torch.int32) if pack else shared,
            self.ptrs,
            self.rank,
            size,
            PACK=pack,
            BLOCK=1024,
            num_warps=4,
        )
        self.handle.barrier(channel=0)
        m = rows.tokens
        total = size * 4
        end = total * 3584
        h = self.buf[:end].view(torch.bfloat16).view(total, 7168)[:m]
        if not pack:
            return h
        mid = end + total * 1792
        x = self.buf[end:mid].view(torch.bfloat16).view(total, 3584)[:m]
        score = self.buf[mid : mid + total * 896].view(torch.float32)
        return x, score.view(total, 896)[:m], h
