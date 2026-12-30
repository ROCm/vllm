# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Whether a server keeps extra expert weights (copies, packed BF16 experts):
VLLM_MUSE_MORE_WEIGHTS, by default on for up to 32 requests."""

import os

from vllm.config import get_current_vllm_config_or_none
from vllm.logger import init_logger

logger = init_logger(__name__)

FEW_REQUESTS = 32
_ALL = "VLLM_MUSE_MORE_WEIGHTS"


def setting(name: str, on: str) -> str:
    """The environment variable `name` of a part; if it is not set, `on` or "0"."""
    if (value := os.environ.get(name)) is not None:
        why = "as set"
    elif (choice := os.environ.get(_ALL)) is not None:
        value, why = on if choice != "0" else "0", f"{_ALL}={choice}"
    else:
        config = get_current_vllm_config_or_none()
        most = None if config is None else config.scheduler_config.max_num_seqs
        value = on if most is not None and most <= FEW_REQUESTS else "0"
        why = f"--max-num-seqs {most}"
    logger.info_once("Muse %s=%s (%s)", name, value, why)
    return value
