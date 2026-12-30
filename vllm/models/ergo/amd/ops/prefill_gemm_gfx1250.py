# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QKV projection of large prefill steps with AITER's FlyDSL GEMM: tile sizes by number of rows,
launches prepared once a size."""

import os

import torch

from vllm.triton_utils.prepared_launch import FlyDSLLaunch, current_raw_stream

QKV, OUTPUT = (2560, 8192), (8192, 2048)
DENSE, DRAFT_CONTEXT = (8192, 8192), (2048, 40960)
COLUMNS, HIDDEN = QKV

_128x256_ONE = (128, 256, 128, 3, 1, 4, 1)
_192x128_ONE = (192, 128, 128, 3, 2, 2, 1)
_192x192_ONE = (192, 192, 128, 3, 2, 2, 1)
_192x256_ONE = (192, 256, 128, 2, 2, 2, 1)
_256x128_ONE = (256, 128, 128, 3, 2, 2, 1)
_256x256_ONE = (256, 256, 128, 2, 2, 2, 1)
_192x256 = (192, 256, 128, 2, 2, 4, 1)
_192x256_SHORT = (192, 256, 64, 4, 2, 4, 1)
_256x256 = (256, 256, 128, 2, 2, 4, 1)
_256x320 = (256, 320, 128, 2, 4, 2, 1)
_320x256 = (320, 256, 128, 2, 2, 4, 1)


def _parts(tile: tuple[int, ...], n: int) -> tuple[int, ...]:
    return (*tile[:-1], n)


TABLES: dict[tuple[int, int], tuple[int, tuple]] = {
    QKV: (
        1537,
        (
            (2304, _192x128_ONE),
            (3072, _256x128_ONE),
            (3264, _192x192_ONE),
            (4800, _192x256_SHORT),
            (6400, _256x256),
            (8192, _256x320),
            (9600, _192x256_SHORT),
            (13056, _256x256),
            (16384, _256x320),
        ),
    ),
    OUTPUT: (
        513,
        (
            (1024, _128x256_ONE),
            (1536, _192x256),
            (2048, None),
            (2560, _320x256),
            (3072, _192x256),
            (4096, None),
            (5120, _320x256),
            (6144, None),
            (7680, _320x256),
        ),
    ),
    DENSE: (
        512,
        (
            (1024, _256x128_ONE),
            (1536, _192x256_ONE),
            (2048, _256x256),
            (2560, _320x256),
            (3072, _192x256_ONE),
            (4096, _256x256),
            (5120, _320x256),
            (6144, _256x256),
            (7680, _320x256),
            (8192, _256x256),
        ),
    ),
    DRAFT_CONTEXT: (
        512,
        (
            (1024, _parts(_256x128_ONE, 4)),
            (2048, _parts(_256x128_ONE, 2)),
            (3072, _parts(_192x256_ONE, 2)),
            (4096, None),
            (6144, _parts(_192x256_ONE, 2)),
            (8192, _256x256_ONE),
        ),
    ),
}

if os.environ.get("VLLM_ERGO_DENSE_TILES") == "0":
    del TABLES[DENSE]
if os.environ.get("VLLM_ERGO_PROMPT_TILES") == "0":
    del TABLES[OUTPUT], TABLES[DRAFT_CONTEXT]
    TABLES[QKV] = 3201, tuple(row for row in TABLES[QKV][1] if row[0] > 3264)


def tile_of(rows: int, shape: tuple[int, int] = QKV) -> tuple[int, ...] | None:
    first, tiles = TABLES[shape]
    if rows < first:
        return None
    return next((tile for last, tile in tiles if rows <= last), None)


_ROWS_ARGUMENT = 5


def _launch(x: torch.Tensor, weight: torch.Tensor, tile: tuple[int, ...], out=None):
    from aiter.ops.flydsl.gemm_a16w16_tdm import gemm_a16w16_tdm

    names = ("block_m", "block_n", "block_k", "stages", "m_waves", "n_waves", "split_k")
    options = dict(zip(names, tile, strict=True))
    return gemm_a16w16_tdm(x, weight.t(), out, interleave=True, **options)


class PromptMatrix:
    """`x @ weight.t()` for the row counts in the table of the weight's shape."""

    def __init__(self, shape: tuple[int, int]) -> None:
        self.shape = shape
        self._noted: dict[tuple, FlyDSLLaunch] = {}

    @classmethod
    def of(cls, weight: torch.Tensor) -> "tuple[PromptMatrix | None, str | None]":
        shape = tuple(weight.shape)
        if weight.dtype != torch.bfloat16 or shape not in TABLES:
            return None, f"weight {weight.dtype} {shape}"
        if not weight.is_contiguous():
            return None, f"weight strides {weight.stride()}"
        x = weight.new_zeros(1, shape[1])
        for tile in dict.fromkeys(tile for _, tile in TABLES[shape][1] if tile):
            try:
                _launch(x, weight, tile)
            except (ImportError, RuntimeError, ValueError) as e:
                return None, f"tile {tile}: {e}"
        return cls(shape), None

    def serves(self, x: torch.Tensor) -> bool:
        return tile_of(x.shape[0], self.shape) is not None

    def __call__(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        rows = x.shape[0]
        tile = tile_of(rows, self.shape)
        assert tile is not None and tuple(weight.shape) == self.shape
        out = x.new_empty(rows, self.shape[0])
        addresses = x.data_ptr(), weight.data_ptr(), out.data_ptr()
        key = tile, x.stride(), weight.stride()
        noted = self._noted.get(key)
        if noted is not None and not (addresses[0] | addresses[1]) & 15:
            noted(current_raw_stream(x.device.index), addresses, (rows,))
            return out
        noted = FlyDSLLaunch.note(
            lambda: _launch(x, weight, tile, out), addresses, {_ROWS_ARGUMENT: rows}
        )
        if noted is not None:
            self._noted[key] = noted
        return out
