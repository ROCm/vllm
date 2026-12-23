#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Promote an approved gfx11 release-candidate wheel to the final release.

The final wheel is the RC wheel with only its version rewritten, so the
binaries QA tested are the ones that ship. Rebuilding the RC's commit is not
guaranteed to reproduce them: AMDGPU codegen has been nondeterministic
(ROCm/llvm-project#4513), and GPU code objects embed the compiler's install
path (ROCm/llvm-project#5813).

    # Fetch gfx11-v0.30.1rc4's wheels from the index and write 0.30.1 wheels;
    # refused unless 0.30.1 is the line's next release (0.30.1, then 0.30.1.1, ...)
    python gfx11_promote_package.py promote --tag gfx11-v0.30.1 \\
        --rc-tag gfx11-v0.30.1rc4 --out-dir dist/ \\
        --index-url https://rocm.frameworks-nightlies.amd.com/whl-multi-arch-staging/vllm-gfx11-dev/

    # Same, from a local RC wheel (no index, so no next-release check)
    python gfx11_promote_package.py promote --tag gfx11-v0.30.1 \\
        --rc-tag gfx11-v0.30.1rc4 --out-dir dist/ --rc-wheel vllm-0.30.1rc4+...whl

    # Print the release tag gfx11-v0.30.1rc4 would be promoted to
    python gfx11_promote_package.py next-tag --rc-tag gfx11-v0.30.1rc4 \\
        --index-url https://rocm.frameworks-nightlies.amd.com/whl-multi-arch-staging/vllm-gfx11-dev/

    # List the files whose contents differ between two wheels
    python gfx11_promote_package.py compare a.whl b.whl

Only the version changes: the wheel filename, the .dist-info directory name,
METADATA's Version, vllm/_version.py and RECORD. Every other file is copied
unchanged and checked against the RC's RECORD hashes before anything is
written to --out-dir.
"""

import argparse
import binascii
import csv
import email.parser
import hashlib
import html.parser
import io
import shutil
import sys
import tempfile
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Iterable
from pathlib import Path

from gfx11_release_version import TAG_PREFIX, parse_tag
from packaging.utils import parse_wheel_filename
from packaging.version import Version

PACKAGE = "vllm"
VERSION_FILE = "vllm/_version.py"
# Stands in for "<name>-<version>.dist-info" so wheels of different versions
# can be compared path by path.
DIST_INFO = "{dist-info}"


def record_hash(f: io.BufferedIOBase) -> str:
    digest = hashlib.file_digest(f, "sha256").digest()
    b64 = binascii.b2a_base64(digest, newline=False).decode()
    return "sha256=" + b64.translate(str.maketrans("+/", "-_")).rstrip("=")


def version_tuple(version: Version) -> tuple[int | str, ...]:
    """The __version_tuple__ setuptools_scm writes for this version."""
    fields: tuple[int | str, ...] = version.release
    if version.pre:
        fields += (f"{version.pre[0]}{version.pre[1]}",)
    if version.local:
        fields += (version.local,)
    return fields


class Wheel:
    def __init__(self, path: Path):
        self.path = path
        self.zip = zipfile.ZipFile(path)
        dist_infos = {
            name.split("/")[0]
            for name in self.zip.namelist()
            if name.count("/") == 1 and name.endswith(".dist-info/METADATA")
        }
        if len(dist_infos) != 1:
            raise ValueError(
                f"{path.name}: expected one .dist-info, found {dist_infos}"
            )
        self.dist_info = dist_infos.pop()
        metadata = self.zip.read(f"{self.dist_info}/METADATA").decode()
        headers = email.parser.Parser().parsestr(metadata, headersonly=True)
        versions = headers.get_all("Version", [])
        if len(versions) != 1:
            raise ValueError(f"{path.name}: METADATA has {len(versions)} Versions")
        self.version_str = versions[0]
        _, filename_version, _, _ = parse_wheel_filename(path.name)
        if filename_version != Version(self.version_str):
            raise ValueError(
                f"{path.name}: METADATA {self.version_str} != filename version"
            )
        if self.dist_info != f"{PACKAGE}-{self.version_str}.dist-info":
            raise ValueError(f"{path.name}: unexpected {self.dist_info}")

    @property
    def version(self) -> Version:
        return Version(self.version_str)

    def record(self) -> list[list[str]]:
        return list(
            csv.reader(io.StringIO(self.zip.read(f"{self.dist_info}/RECORD").decode()))
        )

    def hashes(self) -> dict[str, str]:
        """RECORD's hash per file, after checking RECORD matches the contents.

        Paths under the .dist-info directory are keyed as {dist-info}/...
        """
        record_name = f"{self.dist_info}/RECORD"
        recorded = {path: digest for path, digest, _ in self.record()}
        members = {info.filename for info in self.zip.infolist() if not info.is_dir()}
        if set(recorded) != members:
            raise ValueError(
                f"{self.path.name}: RECORD and archive list different files: "
                f"{sorted(set(recorded) ^ members)[:10]}"
            )
        hashes = {}
        for name in members - {record_name}:
            with self.zip.open(name) as f:
                digest = record_hash(f)
            if recorded[name] != digest:
                raise ValueError(f"{self.path.name}: {name} does not match RECORD")
            hashes[name.replace(self.dist_info, DIST_INFO, 1)] = digest
        return hashes


def differing_files(a: Wheel, b: Wheel) -> list[str]:
    a_hashes, b_hashes = a.hashes(), b.hashes()
    return sorted(
        name
        for name in a_hashes.keys() | b_hashes.keys()
        if a_hashes.get(name) != b_hashes.get(name)
    )


def rewrite_version_file(text: str, old: Version, new: Version) -> str:
    replacements = [
        (repr(str(old)), repr(str(new))),
        (repr(version_tuple(old)), repr(version_tuple(new))),
    ]
    for before, after in replacements:
        if text.count(before) != 1:
            raise ValueError(f"{VERSION_FILE}: expected {before} exactly once")
        text = text.replace(before, after)
    return text


def promote_wheel(rc: Wheel, final_public: Version, out_dir: Path) -> Path:
    if not rc.version.local:
        raise ValueError(f"{rc.path.name}: RC version has no local label")
    # The local label (+gfx11.rocmX.Y) records what the RC was built
    # against, so it carries over rather than being derived again.
    new_str = f"{final_public}+{rc.version.local}"
    new = Version(new_str)
    old_str = rc.version_str
    new_dist_info = f"{PACKAGE}-{new_str}.dist-info"

    parts = rc.path.name.split("-")
    if parts[1] != old_str:
        raise ValueError(f"{rc.path.name}: version is not the second name field")
    out_path = out_dir / "-".join([parts[0], new_str, *parts[2:]])

    def rename(name: str) -> str:
        if name.startswith(f"{rc.dist_info}/"):
            return new_dist_info + name[len(rc.dist_info) :]
        return name

    rewritten = {
        f"{rc.dist_info}/METADATA": rc.zip.read(f"{rc.dist_info}/METADATA")
        .decode()
        .replace(f"\nVersion: {old_str}\n", f"\nVersion: {new_str}\n", 1)
        .encode(),
        VERSION_FILE: rewrite_version_file(
            rc.zip.read(VERSION_FILE).decode(), rc.version, new
        ).encode(),
    }
    rows = []
    for path, digest, size in rc.record():
        if path in rewritten:
            data = rewritten[path]
            digest, size = record_hash(io.BytesIO(data)), str(len(data))
        rows.append([rename(path), digest, size])
    record = io.StringIO()
    csv.writer(record, lineterminator="\n").writerows(rows)
    rewritten[f"{rc.dist_info}/RECORD"] = record.getvalue().encode()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / out_path.name
        with zipfile.ZipFile(tmp_path, "w") as dst:
            for info in rc.zip.infolist():
                new_info = zipfile.ZipInfo(rename(info.filename), info.date_time)
                new_info.external_attr = info.external_attr
                new_info.create_system = info.create_system
                new_info.compress_type = info.compress_type
                if info.filename in rewritten:
                    dst.writestr(new_info, rewritten[info.filename])
                    continue
                new_info.file_size = info.file_size
                with (
                    rc.zip.open(info) as src_file,
                    dst.open(new_info, "w") as dst_file,
                ):
                    shutil.copyfileobj(src_file, dst_file, 1 << 20)

        final = Wheel(tmp_path)
        check_promoted(rc, final, new)
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(tmp_path, out_path)
    return out_path


def check_promoted(rc: Wheel, final: Wheel, expected: Version) -> None:
    if final.version_str != str(expected):
        raise ValueError(f"promoted wheel is {final.version_str}, expected {expected}")
    allowed = {f"{DIST_INFO}/METADATA", VERSION_FILE}
    if unexpected := set(differing_files(rc, final)) - allowed:
        raise ValueError(
            f"promotion changed more than the version: {sorted(unexpected)}"
        )


class _Links(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "a" and (href := dict(attrs).get("href")):
            self.hrefs.append(href)


def index_wheels(index_url: str) -> dict[str, str]:
    """Wheel filename -> download URL, for every vllm wheel on the index."""
    page_url = urllib.parse.urljoin(index_url.rstrip("/") + "/", f"{PACKAGE}/")
    links = _Links()
    with urllib.request.urlopen(page_url) as response:
        links.feed(response.read().decode())
    wheels = {}
    for href in links.hrefs:
        url = urllib.parse.urljoin(page_url, href).partition("#")[0]
        filename = urllib.parse.unquote(url.rsplit("/", 1)[-1])
        if filename.endswith(".whl"):
            wheels[filename] = url
    return wheels


def wheel_public_version(filename: str) -> Version:
    return Version(parse_wheel_filename(filename)[1].public)


def download_rc_wheels(
    wheels: dict[str, str], rc_public: Version, dest: Path
) -> list[Path]:
    paths = []
    for filename, url in wheels.items():
        if wheel_public_version(filename) != rc_public:
            continue
        path = dest / filename
        with urllib.request.urlopen(url) as response, open(path, "wb") as f:
            shutil.copyfileobj(response, f, 1 << 20)
        print(f"Downloaded {filename}")
        paths.append(path)
    if not paths:
        raise ValueError(f"no {PACKAGE} {rc_public} wheels on the index")
    return paths


def check_release(final: Version, rc: Version) -> None:
    """The release keeps the RC's X.Y.Z and may add a 4th field: 0.30.1rc2
    can become 0.30.1 or 0.30.1.1, but never 0.30.2.
    """
    if final.is_prerelease:
        raise ValueError(f"{final} is an RC; promote to a final version")
    if not rc.is_prerelease:
        raise ValueError(f"{rc} is not an RC")
    if final.release[:3] != rc.release[:3]:
        raise ValueError(f"{final} does not keep {rc}'s X.Y.Z")
    if final <= rc:
        raise ValueError(f"{final} is older than {rc}")


def next_release(xyz: tuple[int, ...], published: Iterable[Version]) -> Version:
    """Each X.Y.Z line releases X.Y.Z, then X.Y.Z.1, X.Y.Z.2, ... with no gaps;
    other lines (an older line's hotfix, say) are independent."""
    line = [
        v.release for v in published if not v.is_prerelease and v.release[:3] == xyz
    ]
    if not line:
        return Version(".".join(map(str, xyz)))
    newest = max(line)
    patch = newest[3] + 1 if len(newest) > 3 else 1
    return Version(".".join(map(str, (*xyz, patch))))


def check_next_release(final: Version, published: Iterable[Version]) -> None:
    expected = next_release(final.release[:3], published)
    # Compare release tuples: Version treats 0.30.1.0 and 0.30.1 as equal.
    if final.release != expected.release:
        raise ValueError(f"{final} is not the next release: expected {expected}")


def promote(args: argparse.Namespace) -> None:
    final_public = parse_tag(args.tag)
    rc_public = parse_tag(args.rc_tag)
    check_release(final_public, rc_public)

    with tempfile.TemporaryDirectory() as tmp:
        if args.rc_wheel:
            rc_paths = [Path(p) for p in args.rc_wheel]
        else:
            wheels = index_wheels(args.index_url)
            check_next_release(final_public, {wheel_public_version(w) for w in wheels})
            rc_paths = download_rc_wheels(wheels, rc_public, Path(tmp))
        for rc_path in rc_paths:
            rc = Wheel(rc_path)
            if Version(rc.version.public) != rc_public:
                raise ValueError(f"{rc_path.name} is not a {args.rc_tag} wheel")
            out = promote_wheel(rc, final_public, Path(args.out_dir))
            print(f"Promoted {rc_path.name} -> {out.name}")


def next_tag(args: argparse.Namespace) -> None:
    rc_public = parse_tag(args.rc_tag)
    wheels = index_wheels(args.index_url)
    final = next_release(
        rc_public.release[:3], {wheel_public_version(w) for w in wheels}
    )
    check_release(final, rc_public)
    print(f"{TAG_PREFIX}{final}")


def compare(args: argparse.Namespace) -> None:
    a, b = Wheel(Path(args.a)), Wheel(Path(args.b))
    print(f"{a.path.name}: {a.version_str}\n{b.path.name}: {b.version_str}")
    differing = differing_files(a, b)
    for name in differing:
        print(f"differs: {name}")
    print(f"{len(differing)} file(s) differ")
    if set(differing) - {f"{DIST_INFO}/METADATA", VERSION_FILE}:
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("promote", help="Rewrite RC wheels to the final version")
    p.add_argument(
        "--tag",
        required=True,
        help="Release tag, e.g. gfx11-v0.30.1 or gfx11-v0.30.1.1",
    )
    p.add_argument(
        "--rc-tag", required=True, help="Approved RC tag, e.g. gfx11-v0.30.1rc2"
    )
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--index-url", help="PEP 503 index the RC was published to")
    source.add_argument("--rc-wheel", nargs="+", help="Local RC wheel(s)")
    p.add_argument("--out-dir", required=True, help="Where to write final wheels")
    p.set_defaults(func=promote)

    n = sub.add_parser("next-tag", help="Print the release tag an RC promotes to")
    n.add_argument("--rc-tag", required=True, help="RC tag, e.g. gfx11-v0.30.1rc2")
    n.add_argument("--index-url", required=True, help="PEP 503 index of releases")
    n.set_defaults(func=next_tag)

    c = sub.add_parser(
        "compare",
        help="List differing files; exit 1 if more than the version differs",
    )
    c.add_argument("a")
    c.add_argument("b")
    c.set_defaults(func=compare)

    args = parser.parse_args()
    try:
        args.func(args)
    except ValueError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
