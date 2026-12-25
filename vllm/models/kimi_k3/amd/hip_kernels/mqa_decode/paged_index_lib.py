# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""C interface of libpaged_index.so (paged_index.hip)."""

import ctypes
import functools
import os

BY_REQUEST, BY_PAGES, UNEVEN = 0, 1, 2  # how the pages are cut into workgroups
NOT_TAKEN = -1
_PTRS = ("q", "qs", "k", "w", "ctx", "bt", "start", "out")
_STRIDES = ("sq", "sk", "sbt", "so")  # q, k in bytes, bt, out in elements
_SIZES = ("batch", "n", "pages", "blocks", "length", "per")


class Args(ctypes.Structure):
    _fields_ = [
        *((p, ctypes.c_void_p) for p in _PTRS),
        *((p, ctypes.c_int64) for p in _STRIDES),
        *((p, ctypes.c_int) for p in _SIZES),
    ]


@functools.cache
def load(path=None):
    """Stays loaded for the life of the process: captured graphs replay its kernels."""
    here = os.path.dirname(os.path.abspath(__file__))
    lib = ctypes.CDLL(path or os.path.join(here, "libpaged_index.so"))
    arg = ctypes.POINTER(Args), ctypes.c_int, ctypes.c_int, ctypes.c_void_p
    lib.paged_index.argtypes = arg
    return lib
