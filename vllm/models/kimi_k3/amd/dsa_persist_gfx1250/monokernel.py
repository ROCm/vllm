# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Choice of the DSA decode kernel per shape.

Each path has its own workspace, so launches of different shapes never share barrier words:
- `k47`: one request with up to 8 rows. Two launches, the attention runs inside L1b. Fastest above about 4,000 tokens.
- `v13`: up to 16 rows, more than one request with 8 rows each or contexts up to 2,048 tokens. Three launches.
- `k20`: every other shape, and all shapes with 17 to 48 rows. Three launches, Q first in L1a.
- `v37`: the kernel before these three. Used for the fused output projection and for DCP > 1."""

from __future__ import annotations

from typing import Optional

import torch

from . import monokernel_v37 as v37
from .k20 import monokernel as k20
from .k47 import monokernel as k47
from .v13 import monokernel as v13

PATHS = {"v13": v13, "k20": k20, "k47": k47, "v37": v37}


def faster_than_chain(
    m_rows: int, batch_size: int, max_mla_blocks: int, fuse_o_proj: bool
) -> bool:
    """DCP = 1: does the persistent path beat the chain of separate kernels at every context? Above 16 rows this is measured for 3 to 8
    requests with 3 to 8 rows each. With 8 requests and 6 rows each it loses 0.7 us at 2,500 tokens, so 43 to 48 rows need at most 6 requests."""
    if m_rows <= 16:
        return True
    by_rows = (
        not fuse_o_proj and 4 <= max_mla_blocks <= k20.mla_back.L2_BT_MAX
    )  # the attention by rows of k20
    return by_rows and batch_size <= 8 and (m_rows <= 42 or batch_size <= 6)


def choose(
    m_rows: int,
    batch_size: int,
    next_n: int,
    max_tokens: Optional[int],
    fuse_o_proj: bool,
) -> str:
    """`max_tokens`: upper bound of `seq_lens` if the caller knows one (a captured graph is only valid within it)."""
    if fuse_o_proj:
        return "v37"
    if m_rows > 16:
        return "k20"
    if max_tokens is not None and max_tokens <= 2048:
        return "v13"
    if batch_size == 1 and m_rows <= 8 and (max_tokens is None or max_tokens > 4096):
        return "k47"
    return "v13" if batch_size > 1 and next_n == 8 else "k20"


def run_persist_dsa_decode(
    *, max_tokens: Optional[int] = None, skip_o_proj: bool = False, **kw
) -> torch.Tensor:
    # One transposed copy per weight for all paths.
    kw["w_uk_t"], kw["w_uv"] = (
        v37.get_w_uk_nk(kw["w_uk_t"]),
        v37.get_w_uv_kn(kw["w_uv"]),
    )
    path = choose(
        int(kw["hidden_states"].shape[0]),
        kw["batch_size"],
        kw["next_n"],
        max_tokens,
        not skip_o_proj,
    )
    return PATHS[path].run_persist_dsa_decode(skip_o_proj=skip_o_proj, **kw)


class _Workspaces:
    """The workspaces of all paths, for health checks."""

    def __init__(self, device):
        self.parts = [m.get_workspace(device) for m in PATHS.values()]

    def any_health_fault(self) -> bool:
        return any(w.any_health_fault() for w in self.parts)


def get_workspace(device) -> _Workspaces:
    return _Workspaces(device)


def clear_weight_caches() -> None:
    for m in PATHS.values():
        m.clear_weight_caches()
