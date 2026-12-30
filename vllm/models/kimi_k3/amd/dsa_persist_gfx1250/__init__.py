# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""True persistent FlyDSL gfx1250 DSA/MLA decode monokernel for Kimi-K3.1-Pro (DCP1 & DCP>1). `monokernel.choose` picks the path."""

from .dcp import build_persist_dsa_dcp_back, build_persist_dsa_dcp_mla
from .monokernel import faster_than_chain, run_persist_dsa_decode
from .monokernel_v37 import (
    MAX_PERSIST_BATCH,
    MAX_PERSIST_M,
    MAX_PERSIST_NEXT_N,
    build_persist_dsa_kernel,
    build_persist_dsa_l1,
    build_persist_dsa_l1_dcp,
    build_persist_dsa_l1a,
    build_persist_dsa_l1b,
    build_persist_dsa_l2,
    run_persist_dsa_dcp_back,
    run_persist_dsa_dcp_front,
    run_persist_dsa_dcp_mla,
)

__all__ = [
    "MAX_PERSIST_BATCH",
    "MAX_PERSIST_M",
    "MAX_PERSIST_NEXT_N",
    "build_persist_dsa_dcp_back",
    "build_persist_dsa_dcp_mla",
    "build_persist_dsa_kernel",
    "build_persist_dsa_l1",
    "build_persist_dsa_l1_dcp",
    "build_persist_dsa_l1a",
    "build_persist_dsa_l1b",
    "build_persist_dsa_l2",
    "faster_than_chain",
    "run_persist_dsa_dcp_back",
    "run_persist_dsa_dcp_front",
    "run_persist_dsa_dcp_mla",
    "run_persist_dsa_decode",
]
