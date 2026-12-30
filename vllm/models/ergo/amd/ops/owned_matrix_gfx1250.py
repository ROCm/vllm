# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Output projection of the attention for prefill steps: each finished tile is written to the rank
that sums its rows. Host side of `owned_matrix_kernel_gfx1250`."""

import ctypes
import struct

import torch

from vllm.triton_utils import launch_memo
from vllm.triton_utils.launch_memo import relaunch
from vllm.triton_utils.prepared_launch import current_raw_stream

from .boundary_gfx1250 import _check, _hip

HIDDEN, HEADS = 8192, 2048
WORLD = 4
_ROW_BYTES = 2 * HIDDEN
_BLOCK_M, _BLOCK_N, _GROUPS = 256, 256, 256
_ARGUMENTS = "<6Q4i2Q"


def _tiles(share: int) -> int:
    return WORLD * -(-share // _BLOCK_M) * (HIDDEN // _BLOCK_N)


class OwnedMatrix:
    """`x @ weight.t()` for [rows, 2048], for all layers of a GPU."""

    @staticmethod
    def blocker(weight: torch.Tensor) -> str | None:
        if tuple(weight.shape) != (HIDDEN, HEADS) or weight.dtype != torch.bfloat16:
            return f"weight {weight.dtype} {tuple(weight.shape)}"
        if not weight.is_contiguous() or weight.data_ptr() % 16:
            return "weight not contiguous"
        if launch_memo.CHECK:
            return "VLLM_LAUNCH_MEMO_CHECK makes every launch the normal way"
        return None

    def prepare(self, weight: torch.Tensor) -> str | None:
        noted = [self._note(weight, share) for share in (_BLOCK_M - 1, 2 * _BLOCK_M - 1)]
        if None in noted:
            return "the matrix is no single launch of a kernel"
        (function, _, lanes, group_memory, values), other = noted
        if (function, lanes, group_memory) != (other[0], *other[2:4]):
            return "the matrix is another kernel for other rows"
        if "".join(form for form, _ in values) != "Q" * 6 + "i" * 4 + "QQ":
            return "the matrix has other arguments"
        self._args = ctypes.create_string_buffer(struct.calcsize(_ARGUMENTS))
        self._size = ctypes.c_size_t(len(self._args))
        self._block = (ctypes.c_void_p * 5)(
            1, ctypes.addressof(self._args), 2, ctypes.addressof(self._size), 3
        )
        self._extra = ctypes.addressof(self._block)
        self._function, self._lanes, self._group_memory = function, lanes, group_memory
        self._launch = _hip().hipExtModuleLaunchKernel
        return None

    @staticmethod
    def _note(weight: torch.Tensor, share: int) -> tuple | None:
        from .owned_matrix_kernel_gfx1250 import constants, owned_matrix_kernel

        tokens, tiles = WORLD * share, _tiles(share)
        x = weight.new_zeros(tokens, HEADS)
        places = weight.new_empty(WORLD, -(-share // _BLOCK_M) * _BLOCK_M, HIDDEN)

        def run(x, weight, *places):
            grid = (min(tiles, _GROUPS),)
            numbers = 0, share, tokens, tiles
            owned_matrix_kernel[grid](
                x, weight, *places, *numbers, **constants(HIDDEN, HEADS)
            )
            return places[0]

        noted: list[tuple] = []
        for beside in (None, lambda *launch: noted.append(launch[:-1])):
            relaunch(("wo_owned", share), run, x, weight, *places, beside=beside)
        torch.cuda.synchronize(weight.device)
        return noted[0] if len(noted) == 1 else None

    def __call__(self, x: torch.Tensor, weight: torch.Tensor, exchange) -> torch.Tensor:
        tokens, share, rank = x.shape[0], -(-x.shape[0] // WORLD), exchange.rank
        assert x.shape == (tokens, HEADS) and x.dtype == torch.bfloat16 and x.is_contiguous()
        assert not x.data_ptr() % 16 and exchange.takes_rows(tokens)
        whole = -(-share // _BLOCK_M) * _BLOCK_M
        assert whole <= exchange.rows
        y = x.new_empty(max(tokens, (WORLD - 1) * share + whole), HIDDEN)[:tokens]
        owners = [(rank + d) % WORLD for d in range(1, WORLD)]
        places = *map(exchange.landing, owners), y.data_ptr() + rank * share * _ROW_BYTES
        addresses = x.data_ptr(), weight.data_ptr(), *places
        tiles = _tiles(share)
        assert tiles >= _GROUPS
        numbers = owners[0], share, tokens, tiles
        struct.pack_into(_ARGUMENTS, self._args, 0, *addresses, *numbers, 0, 0)
        stream = current_raw_stream(x.device.index)
        grid = _GROUPS * self._lanes, 1, 1, self._lanes, 1, 1, self._group_memory
        rc = self._launch(self._function, *grid, stream, None, self._extra, None, None, 0)
        _check(rc, "output matrix")
        exchange.expect_rows(y)
        return y
