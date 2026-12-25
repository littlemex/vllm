# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Out-of-engine evictor for the filesystem secondary tier.

The fs tier never deletes the block files it writes, so a tier on a bounded
filesystem (a tmpfs export, a local NVMe) eventually fills and every store
fails. This module reclaims space from outside the engine: run it as its own
process, next to the filesystem, against the tier's root directories.

One cycle:
  1. Read the usage of the filesystem holding the roots.
  2. If usage is at or above `high_usage`, list the block files under the
     roots and delete the least recently used ones until the projected
     usage is below `low_usage`.
  3. Delete temporary files older than `tmp_grace_s` (left behind by a
     writer that died between create and rename).

Recency is `max(st_atime, st_mtime)`. On filesystems mounted with
`relatime` (the Linux default) atime is refreshed by the first read after
a write and then at most daily, so the order is "written or first re-read
most recently" rather than exact LRU.

Only files the fs tier names are touched: `<hash>.bin` block files and
`<hash>.bin_<uuid>.tmp` temporaries. Anything else under the roots is left
alone.

Deleting a block that an engine has already looked up is safe: the load
fails, the tier reports the block missing, and the request recomputes it.

Usage:
    python -m vllm.v1.kv_offload.tiering.fs.evictor \\
        --root-dir /mnt/kv --high-usage 0.85 --low-usage 0.75 --interval-s 10
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass

logger = logging.getLogger("vllm.kv_offload.fs_evictor")

_BLOCK_RE = re.compile(r"^[0-9a-f]+\.bin$")
_TMP_RE = re.compile(r"^[0-9a-f]+\.bin_[0-9a-f]{32}\.tmp$")


@dataclass(frozen=True)
class FileEntry:
    path: str
    size: int
    recency: float


@dataclass
class CycleReport:
    usage_before: float
    usage_after: float
    scanned_files: int
    evicted_files: int
    evicted_bytes: int
    removed_tmp_files: int
    elapsed_s: float


def filesystem_usage(path: str) -> float:
    """Fraction of the filesystem holding `path` unavailable to writers."""
    st = os.statvfs(path)
    if st.f_blocks == 0:
        return 0.0
    return 1.0 - st.f_bavail / st.f_blocks


def filesystem_size(path: str) -> int:
    st = os.statvfs(path)
    return st.f_blocks * st.f_frsize


def _walk_files(root: str) -> Iterator[os.DirEntry]:
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            yield entry
                    except OSError:
                        continue
        except OSError:
            # A directory removed by another process mid-scan.
            continue


def scan(
    roots: Iterable[str], tmp_grace_s: float, now: float
) -> tuple[list[FileEntry], list[str]]:
    """Return block files under `roots`, and temporaries older than the
    grace period."""
    blocks: list[FileEntry] = []
    stale_tmps: list[str] = []
    for root in roots:
        for entry in _walk_files(root):
            name = entry.name
            try:
                st = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if _BLOCK_RE.match(name):
                blocks.append(
                    FileEntry(entry.path, st.st_size, max(st.st_atime, st.st_mtime))
                )
            elif _TMP_RE.match(name) and now - st.st_mtime > tmp_grace_s:
                stale_tmps.append(entry.path)
    return blocks, stale_tmps


def select_victims(
    blocks: list[FileEntry], bytes_to_free: int
) -> list[FileEntry]:
    """Least recently used blocks whose sizes add up to `bytes_to_free`."""
    if bytes_to_free <= 0:
        return []
    victims: list[FileEntry] = []
    freed = 0
    for entry in sorted(blocks, key=lambda e: e.recency):
        if freed >= bytes_to_free:
            break
        victims.append(entry)
        freed += entry.size
    return victims


def _remove(path: str, remove_fn: Callable[[str], None]) -> bool:
    try:
        remove_fn(path)
        return True
    except FileNotFoundError:
        return False
    except OSError as exc:
        logger.warning("Failed to remove %s: %s", path, exc)
        return False


def run_cycle(
    roots: list[str],
    high_usage: float,
    low_usage: float,
    tmp_grace_s: float,
    *,
    dry_run: bool = False,
    usage_fn: Callable[[str], float] = filesystem_usage,
    size_fn: Callable[[str], int] = filesystem_size,
    remove_fn: Callable[[str], None] = os.remove,
    clock: Callable[[], float] = time.time,
) -> CycleReport:
    start = clock()
    probe = roots[0]
    usage_before = usage_fn(probe)
    blocks: list[FileEntry] = []
    stale_tmps: list[str] = []
    evicted_files = evicted_bytes = removed_tmp = 0

    need_eviction = usage_before >= high_usage
    blocks, stale_tmps = scan(roots, tmp_grace_s, start)
    for path in stale_tmps:
        if dry_run or _remove(path, remove_fn):
            removed_tmp += 1

    if need_eviction:
        bytes_to_free = int((usage_before - low_usage) * size_fn(probe))
        for victim in select_victims(blocks, bytes_to_free):
            if dry_run or _remove(victim.path, remove_fn):
                evicted_files += 1
                evicted_bytes += victim.size

    return CycleReport(
        usage_before=usage_before,
        usage_after=usage_before if dry_run else usage_fn(probe),
        scanned_files=len(blocks),
        evicted_files=evicted_files,
        evicted_bytes=evicted_bytes,
        removed_tmp_files=removed_tmp,
        elapsed_s=clock() - start,
    )


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--root-dir",
        action="append",
        required=True,
        help="Root directory of an fs tier (repeatable). All roots must be "
        "on the same filesystem.",
    )
    p.add_argument("--high-usage", type=float, default=0.85)
    p.add_argument("--low-usage", type=float, default=0.75)
    p.add_argument("--interval-s", type=float, default=10.0)
    p.add_argument("--tmp-grace-s", type=float, default=600.0)
    p.add_argument("--status-file", help="Write the last cycle report here.")
    p.add_argument("--once", action="store_true", help="Run one cycle.")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if not (0.0 < args.low_usage <= args.high_usage <= 1.0):
        p.error("expected 0 < --low-usage <= --high-usage <= 1")
    devices = set()
    for root in args.root_dir:
        if not os.path.isdir(root):
            p.error(f"--root-dir {root} is not a directory")
        devices.add(os.stat(root).st_dev)
    if len(devices) > 1:
        p.error("all --root-dir values must be on the same filesystem")
    return args


def _write_status(path: str, report: CycleReport) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump({"time": time.time(), **asdict(report)}, f)
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = _parse_args(argv)
    while True:
        try:
            report = run_cycle(
                args.root_dir,
                args.high_usage,
                args.low_usage,
                args.tmp_grace_s,
                dry_run=args.dry_run,
            )
        except OSError as exc:
            logger.warning("Eviction cycle failed: %s", exc)
        else:
            if report.evicted_files or report.removed_tmp_files:
                logger.info("cycle %s", asdict(report))
            if args.status_file:
                _write_status(args.status_file, report)
        if args.once:
            return 0
        time.sleep(args.interval_s)


if __name__ == "__main__":
    sys.exit(main())
