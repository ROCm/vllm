# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepares built gfx1250 kernels for a driver without XNACK replay. Refuses to build kernels if
replay is on."""

import ctypes
import functools
import os
import re
import shutil
import struct
import subprocess
import tempfile

from vllm.logger import init_logger

logger = init_logger(__name__)

_DRIVERS = re.compile(
    r"7\.2\.4(\.\d+)?"
    r"|6\.19\.14(\.3140\d+)?|7\.1\.3(\.3150\d+)?|7\.1\.9(\.3160\d+)?|7\.2\.3(\.3170\d+)?"
)
_DRIVER_VERSION = "/sys/module/amdgpu/version"
_XNACK_ENABLED = 0x206
_NOP = b"\x00\x00\x80\xbf"
_WAIT = re.compile(
    r"^\s*s_wait_xcnt\s.*//\s*([0-9A-Fa-f]+):\s*BFC5[0-9A-Fa-f]{4}\s*$", re.M
)
_ENDLESS = re.compile(r"^\s*s_(?:monitor_)?sleep\s+0x[89a-f][0-9a-f]{3}\b", re.M | re.I)


def _driver() -> str:
    try:
        with open(_DRIVER_VERSION) as f:
            return f.read().strip()
    except OSError:
        return "unknown"


def _replay_enabled() -> bool | None:
    try:
        hsa = ctypes.CDLL("libhsa-runtime64.so.1")
    except OSError:
        return None
    if hsa.hsa_init():
        return None
    enabled = ctypes.c_bool(True)
    failed = hsa.hsa_system_get_info(_XNACK_ENABLED, ctypes.byref(enabled))
    hsa.hsa_shut_down()
    return None if failed else enabled.value


@functools.cache
def replay_waits_needed() -> bool:
    driver, replay = _driver(), _replay_enabled()
    if replay:
        raise RuntimeError(
            f"amdgpu driver {driver}: XNACK replay is on. The gfx1250 kernels need a driver that "
            "runs without it: boot the host with amdgpu.noretry=1 on its kernel command line and "
            "start again."
        )
    if os.environ.get("VLLM_GFX1250_REPLAY_WAITS") == "1":
        why = "asked for by VLLM_GFX1250_REPLAY_WAITS=1"
    elif replay is None:
        why = "the runtime does not report XNACK replay"
    elif not _DRIVERS.fullmatch(driver):
        why = "this driver version is not in the list of known versions"
    else:
        logger.info(
            "amdgpu driver %s: known version, no XNACK replay",
            driver,
        )
        return False
    logger.warning(
        "amdgpu driver %s: %s; the gfx1250 kernels use the general form: same results, "
        "decode steps can be slightly slower.",
        driver,
        why,
    )
    return True


def _images(code: bytes) -> list[int]:
    if code.startswith(b"\x7fELF"):
        return [0]
    magic = b"__CLANG_OFFLOAD_BUNDLE__"
    if not code.startswith(magic):
        raise ValueError("neither an ELF image nor a plain offload bundle")
    count, at = struct.unpack_from("<Q", code, len(magic))[0], len(magic) + 8
    starts = []
    for _ in range(count):
        start, size, name = struct.unpack_from("<QQQ", code, at)
        at += 24 + name
        if size and code[start : start + 4] == b"\x7fELF":
            starts.append(start)
    return starts


def _text(code: bytes, image: int) -> tuple[int, int, int]:
    table = struct.unpack_from("<Q", code, image + 40)[0]
    entry, count = struct.unpack_from("<HH", code, image + 58)
    for i in range(count):
        section = struct.unpack_from("<IIQQQQ", code, image + table + i * entry)
        if section[1] == 1 and section[2] & 4:
            return section[3], image + section[4], section[5]
    raise ValueError("no executable section")


def _wait_offsets(code: bytes) -> list[int]:
    tool = shutil.which("llvm-objdump")
    if tool is None:
        bin_dir = os.path.dirname(os.path.realpath(shutil.which("hipcc") or ""))
        tool = os.path.join(bin_dir, "..", "llvm", "bin", "llvm-objdump")
    offsets = []
    for image in _images(code):
        address, offset, size = _text(code, image)
        with tempfile.NamedTemporaryFile(suffix=".elf") as f:
            f.write(code[image:])
            f.flush()
            listing = subprocess.run(
                [tool, "-d", f.name], capture_output=True, text=True
            )
        if listing.returncode:
            raise ValueError(f"llvm-objdump: {listing.stderr[-500:]}")
        if _ENDLESS.search(listing.stdout):
            return []
        for wait in _WAIT.finditer(listing.stdout):
            at = int(wait[1], 16) - address
            if (
                not 0 <= at < size
                or code[offset + at + 2 : offset + at + 4] != b"\xc5\xbf"
            ):
                raise ValueError("the listing does not fit the file")
            offsets.append(offset + at)
    return offsets


def without_replay_waits(code: bytes) -> bytes:
    """`code`, a built kernel file, for a driver without XNACK replay."""
    try:
        offsets = _wait_offsets(code)
    except (OSError, ValueError, struct.error) as e:
        logger.warning(
            "gfx1250 kernels use the general form: %s", e
        )
        return code
    out = bytearray(code)
    for at in offsets:
        out[at : at + 4] = _NOP
    return bytes(out)
