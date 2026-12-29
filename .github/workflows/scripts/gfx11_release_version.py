#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Derive a gfx11 release wheel version from its release tag.

    python gfx11_release_version.py --tag gfx11-v0.30.1rc1 \
        --constraints constraints.txt
    # -> 0.30.1rc1+gfx11.rocm10.3  (torch==2.13.0+rocm10.3.0a20261202)

The tag carries the public version; the ROCm major.minor comes from the
torch the wheel was built against, so it is never typed by hand.
"""

import argparse
import sys

from packaging.version import InvalidVersion, Version

TAG_PREFIX = "gfx11-v"


def release_version(tag: str, constraints: str) -> str:
    return f"{parse_tag(tag)}+gfx11.{rocm_label(constraints)}"


def parse_tag(tag: str) -> Version:
    """gfx11-v0.30.1rc1 -> Version('0.30.1rc1'), rejecting anything else."""
    if not tag.startswith(TAG_PREFIX):
        raise ValueError(f"{tag!r} does not start with {TAG_PREFIX!r}")
    public = tag.removeprefix(TAG_PREFIX)
    try:
        version = Version(public)
    except InvalidVersion as e:
        raise ValueError(f"{public!r} is not a PEP 440 version") from e
    # Non-canonical spellings (0.30.1-rc1, 0.30.1RC1) would publish a wheel
    # whose version differs from its tag.
    if str(version) != public:
        raise ValueError(f"{public!r} is not canonical; tag it as {version}")
    if (
        not 3 <= len(version.release) <= 4
        or version.epoch
        or version.local
        or version.is_devrelease
        or version.is_postrelease
    ):
        raise ValueError(f"{public!r}: only X.Y.Z[.N][rcM] is allowed")
    if version.pre and version.pre[0] != "rc":
        raise ValueError(f"{public!r}: only rc pre-releases are allowed")
    return version


def rocm_label(constraints: str) -> str:
    """torch==2.13.0+rocm10.3.0a20261202 -> rocm10.3"""
    for line in constraints.splitlines():
        if line.startswith("torch=="):
            local = Version(line.removeprefix("torch==")).local or ""
            # The major stays inside the alphanumeric "rocmXX" segment, which
            # PEP 440 compares as a string (rocm9 > rocm10), so it must be 2
            # digits; the 1-digit minor keeps every label the same rocmXX.Y shape.
            major, minor, *_ = local.removeprefix("rocm").split(".") + [""]
            if not (
                local.startswith("rocm")
                and len(major) == 2
                and len(minor) == 1
                and (major + minor).isdigit()
            ):
                raise ValueError(
                    f"torch pin {line!r}: expected +rocm<XX>.<Y>.<...> local version"
                )
            return f"rocm{major}.{minor}"
    raise ValueError("no torch==<ver>+rocm<XX>.<Y>.<...> pin in constraints")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tag", required=True, help="Release tag, e.g. gfx11-v0.30.1")
    parser.add_argument(
        "--constraints",
        required=True,
        help="Resolved constraints file containing the torch pin",
    )
    args = parser.parse_args()

    with open(args.constraints) as f:
        constraints = f.read()
    try:
        print(release_version(args.tag, constraints))
    except ValueError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
