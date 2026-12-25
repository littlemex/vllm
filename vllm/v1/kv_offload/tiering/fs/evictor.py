# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Out-of-engine evictor for the filesystem secondary tier.

The fs tier never deletes the block files it writes, so a tier on a bounded
filesystem (a tmpfs export, a local NVMe) eventually fills and every store
fails. This module reclaims space from outside the engine: run it as its own
process, next to the filesystem, against the tier's root directories.

One cycle:
  1. Read the usage of the filesystem holding the roots.
  2. If usage is at or above `high_usage`, list the files under the roots,
     delete temporaries older than `tmp_grace_s` (left behind by a writer
     that died between create and rename), read the usage again, and delete
     the least recently used blocks until the bytes actually removed bring
     usage down to `low_usage`.
  3. Otherwise list nothing, except every `tmp_sweep_every` cycles, when
     only stale temporaries are deleted.

Usage is the larger of block and inode usage.

Recency is `max(st_atime, st_mtime)`. On filesystems mounted with
`relatime` (the Linux default) atime is refreshed by the first read after
a write and then at most daily, so the order is "written or first re-read
most recently" rather than exact LRU.

Only files laid out the way the fs tier names them are touched:
`.../<hhh>/<hh>_g<group>/<hash>.bin` block files, where `<hash>` starts with
`<hhh><hh>`, and `<hash>.bin_<uuid32>.tmp` temporaries in the same
directories. Anything else under the roots is left alone.

The block order is approximate in a second way: a request's blocks form a
prefix chain written at nearly the same time, so a chain is usually evicted
within one cycle, but the chain straddling the cut can lose its head and
keep a tail that no request can use until it ages out too.

Deleting a block that an engine has already looked up is safe: the load
fails, the tier reports the block missing, and the request recomputes it.

The module uses only the standard library, so it can run as a plain script
on a storage host without vLLM or torch installed.

Usage:
    python3 evictor.py \\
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

_BLOCK_RE = re.compile(r"^([0-9a-f]{5,})\.bin$")
_TMP_RE = re.compile(r"^([0-9a-f]{5,})\.bin_[0-9a-f]{32}\.tmp$")
_GROUP_DIR_RE = re.compile(r"^([0-9a-f]{2})_g[0-9]+$")
_PREFIX_DIR_RE = re.compile(r"^[0-9a-f]{3}$")


def _tier_hash(path: str, name: str, pattern: re.Pattern[str]) -> bool:
    """Whether `name` in `path`'s directory is a file the fs tier wrote:
    `<hhh>/<hh>_g<n>/<hash>...` with `<hash>` starting with `<hhh><hh>`."""
    m = pattern.match(name)
    if m is None:
        return False
    group_dir = os.path.dirname(path)
    g = _GROUP_DIR_RE.match(os.path.basename(group_dir))
    prefix = os.path.basename(os.path.dirname(group_dir))
    if g is None or not _PREFIX_DIR_RE.match(prefix):
        return False
    return m.group(1).startswith(prefix + g.group(1))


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
    # Every block was deleted and usage is still above low_usage: something
    # other than the tier fills the filesystem.
    target_unreachable: bool = False


def filesystem_usage(path: str) -> float:
    """Fraction of the filesystem holding `path` unavailable to writers: the
    larger of block and inode usage."""
    st = os.statvfs(path)
    usage = 0.0
    if st.f_blocks > 0:
        usage = 1.0 - st.f_bavail / st.f_blocks
    if st.f_files > 0:
        usage = max(usage, 1.0 - st.f_favail / st.f_files)
    return usage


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
            if _tier_hash(entry.path, name, _BLOCK_RE):
                blocks.append(
                    FileEntry(entry.path, st.st_size, max(st.st_atime, st.st_mtime))
                )
            elif (
                _tier_hash(entry.path, name, _TMP_RE)
                and now - st.st_mtime > tmp_grace_s
            ):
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
    sweep_tmps: bool = False,
    usage_fn: Callable[[str], float] = filesystem_usage,
    size_fn: Callable[[str], int] = filesystem_size,
    remove_fn: Callable[[str], None] = os.remove,
    clock: Callable[[], float] = time.time,
    timer: Callable[[], float] = time.monotonic,
) -> CycleReport:
    """One eviction cycle; see the module docstring.

    Below `high_usage` the roots are listed only if `sweep_tmps` is set,
    and then only stale temporaries are deleted.
    """
    started = timer()
    probe = roots[0]
    usage_before = usage_fn(probe)
    need_eviction = usage_before >= high_usage
    report = CycleReport(usage_before, usage_before, 0, 0, 0, 0, 0.0)
    if not need_eviction and not sweep_tmps:
        report.elapsed_s = timer() - started
        return report

    blocks, stale_tmps = scan(roots, tmp_grace_s, clock())
    report.scanned_files = len(blocks)
    for path in stale_tmps:
        if dry_run or _remove(path, remove_fn):
            report.removed_tmp_files += 1

    if need_eviction:
        # Measure again: the temporaries just removed may already be enough.
        usage = usage_before if dry_run else usage_fn(probe)
        bytes_to_free = int((usage - low_usage) * size_fn(probe))
        if dry_run:
            victims = select_victims(blocks, bytes_to_free)
            report.evicted_files = len(victims)
            report.evicted_bytes = sum(v.size for v in victims)
        else:
            # Count only what is actually removed, so files that cannot be
            # deleted (EPERM, EBUSY) are skipped instead of stalling the
            # cycle on the same oldest files forever.
            exhausted = True
            for victim in sorted(blocks, key=lambda e: e.recency):
                if report.evicted_bytes >= bytes_to_free:
                    exhausted = False
                    break
                if _remove(victim.path, remove_fn):
                    report.evicted_files += 1
                    report.evicted_bytes += victim.size
        if not dry_run:
            report.usage_after = usage_fn(probe)
            report.target_unreachable = exhausted and report.usage_after > low_usage
            if report.target_unreachable:
                logger.warning(
                    "Deleted every block under %s but usage is still %.3f "
                    "(> %.3f): other data fills this filesystem",
                    roots,
                    report.usage_after,
                    low_usage,
                )
    elif not dry_run:
        report.usage_after = usage_fn(probe)

    report.elapsed_s = timer() - started
    return report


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
    p.add_argument(
        "--tmp-sweep-every",
        type=int,
        default=30,
        help="Below --high-usage, list the roots for stale temporaries only "
        "every N cycles.",
    )
    p.add_argument("--status-file", help="Write the last cycle report here.")
    p.add_argument("--once", action="store_true", help="Run one cycle.")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if not (0.0 < args.low_usage <= args.high_usage <= 1.0):
        p.error("expected 0 < --low-usage <= --high-usage <= 1")
    if args.interval_s <= 0 or args.tmp_grace_s < 0 or args.tmp_sweep_every < 1:
        p.error("expected --interval-s > 0, --tmp-grace-s >= 0, --tmp-sweep-every >= 1")
    devices = set()
    for root in args.root_dir:
        if not os.path.isdir(root):
            p.error(f"--root-dir {root} is not a directory")
        devices.add(os.stat(root).st_dev)
    if len(devices) > 1:
        p.error("all --root-dir values must be on the same filesystem")
    return args


def _write_status(path: str, report: CycleReport) -> None:
    # The status file may sit on the full filesystem; failing to write it
    # must never stop the evictor.
    tmp = f"{path}.tmp"
    try:
        with open(tmp, "w") as f:
            json.dump({"time": time.time(), **asdict(report)}, f)
        os.replace(tmp, path)
    except OSError as exc:
        logger.warning("Failed to write status file %s: %s", path, exc)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = _parse_args(argv)
    cycle = 0
    while True:
        ok = True
        try:
            report = run_cycle(
                args.root_dir,
                args.high_usage,
                args.low_usage,
                args.tmp_grace_s,
                dry_run=args.dry_run,
                sweep_tmps=args.once or cycle % args.tmp_sweep_every == 0,
            )
        except OSError as exc:
            ok = False
            logger.warning("Eviction cycle failed: %s", exc)
        else:
            if report.evicted_files or report.removed_tmp_files or args.dry_run:
                logger.info("cycle %s", asdict(report))
            if args.status_file:
                _write_status(args.status_file, report)
        if args.once:
            return 0 if ok else 1
        cycle += 1
        time.sleep(args.interval_s)


if __name__ == "__main__":
    sys.exit(main())
