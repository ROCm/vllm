# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Down projection of the experts for prefill steps with AITER's `moe_down_stay`: tiles of 64 and
128 rows, weights laid out by die and input row. Other steps use `moe_gemm_a8w4`.
VLLM_ERGO_DOWN_STAYS=0 turns it off."""

import functools
import os

import torch

from vllm.logger import init_logger
from vllm.triton_utils.launch_memo import relaunch

logger = init_logger(__name__)

ENABLED = os.environ.get("VLLM_ERGO_DOWN_STAYS") != "0"


@functools.cache
def _module():
    try:
        from aiter.ops.triton.moe import moe_down_stay
    except ImportError:
        logger.warning_once("Experts' down for prompts: this AITER has no staying kernel.")
        return None
    return moe_down_stay


@functools.cache
def counters(device: torch.device) -> torch.Tensor:
    """The tile counters of a GPU."""
    words = torch.zeros(_module().COUNTER_WORDS, dtype=torch.int32, device=device)
    torch.cuda.synchronize(device)
    return words


def serves(x, w, hist, tile: int, layout: dict, guest: bool) -> bool:
    """`layout`: how `w` lies, as `moe_gemm_a8w4` is told."""
    if not ENABLED or _module() is None:
        return False
    if guest or not layout.get("near"):
        why = "a guest expert is here" if guest else "its weights lie in plain order"
        logger.info_once("Experts' down for prompts: AITER's own kernel, %s.", why)
        return False
    return _module().serves(
        x,
        w,
        hist,
        tile,
        near=True,
        w_by_input=layout.get("w_by_input", False),
        split_scales=layout.get("split_scales", False),
    )


def down(x, x_scale, w, w_scale, tables, tile: int, size: tuple, written, beside=None):
    """`tables`: routes of each expert, first rows, first tiles, tiles."""
    hist, first_rows, _, tiles = tables

    def launch(x, x_scale, w, w_scale, hist, first_rows, tiles, words):
        return _module().moe_down_stay(
            *(x, w, x_scale, w_scale, hist, first_rows, tiles, words, tile),
            near=True,
            w_by_input=True,
        )

    logger.info_once("Experts' down for prompts: workgroups stay on their unit.")
    return relaunch(
        ("expert_down_stays", *size),
        launch,
        *(x, x_scale, w, w_scale, hist, first_rows, tiles, counters(x.device)),
        written=written,
        beside=beside,
    )
