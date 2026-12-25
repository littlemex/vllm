# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FileSystemTierManager: pure-Python filesystem tier for KV cache offloading.

Store path:
    Data is written to a temp file (<dest_path.tmp>) via os.write,
    then os.replace'd to the final path (without .tmp).

Load path:
    Data is read from the block file directly via os.readv into the
    provided memoryview slice.

File naming:  <base_path>_r<rank>/<hhh>/<hh>_g<group_idx>/<hash_hex>.bin
              (hash-based subdirectories to limit directory fan-out)
"""

import json
import os
import threading
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from typing_extensions import override

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    Locality,
    LookupResult,
    Medium,
    OffloadingEvent,
    OffloadKey,
    ReqContext,
)
from vllm.v1.kv_offload.config import OffloadAccessMode
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs.lookup import FsAsyncLookupManager
from vllm.v1.kv_offload.tiering.backpressure import BackpressureDetector
from vllm.v1.kv_offload.tiering.base import (
    JobId,
    JobResult,
    ParentContext,
    ScheduleEndContext,
    SecondaryTierManager,
    TransferJob,
)
from vllm.v1.kv_offload.tiering.fs.io import (
    batch_load_block,
    batch_store_block,
    probe_o_direct,
)
from vllm.v1.kv_offload.tiering.fs.thread_pool import DualQueueThreadPool

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import OffloadingSpec

logger = init_logger(__name__)

# How long a load worker waits on the manager lock between drain checks.
_MANAGER_LOCK_POLL_S: float = 0.5


@dataclass
class _JobRecord:
    """Per-job state shared by the submit path and get_finished_jobs."""

    job: TransferJob
    # Blocks actually read or written; reported as transfer_bytes.
    transferred_blocks: int | None = None
    # Load jobs: blocks read by each task, in key order. None until the job is
    # materialized. A task that fails stores the blocks it read before the
    # failure, so the loaded prefix is the sum up to the first short slice.
    slice_loaded: list[int] | None = None
    # Load jobs: the key range each task reads, fixed at materialization.
    slices: list[range] | None = None


def _split(n: int, per_task: int | None) -> list[range]:
    """Split `range(n)` into contiguous slices of at most `per_task` items."""
    if not per_task or n <= per_task:
        return [range(n)]
    return [range(i, min(i + per_task, n)) for i in range(0, n, per_task)]


def _split_even(n: int, n_parts: int) -> list[range]:
    """Split `range(n)` into `n_parts` contiguous slices, some possibly empty."""
    base, extra = divmod(n, n_parts)
    out, start = [], 0
    for i in range(n_parts):
        stop = start + base + (1 if i < extra else 0)
        out.append(range(start, stop))
        start = stop
    return out


def _num_load_tasks(job: TransferJob, per_task: int | None) -> int:
    """Tasks to enqueue for a load before its keys are known.

    A promotion's keys are only available after materialization, which runs
    on the pool thread, but the pool needs the task count up front. Size it
    from the keys the job asked for; materialization can only shrink that set.
    """
    if not per_task:
        return 1
    requested = getattr(job, "requested_keys", None)
    if requested is None:
        try:
            requested = job.keys
        except ValueError:
            return 1
    return max(1, len(_split(len(requested), per_task)))


def _loaded_prefix(slice_loaded: list[int], slices: list[range]) -> int:
    """Number of leading keys loaded: full slices up to the first short one."""
    total = 0
    for loaded, sl in zip(slice_loaded, slices):
        total += loaded
        if loaded < len(sl):
            break
    return total


class _MaterializeOnce:
    """Runs a job's materialization exactly once across its tasks.

    The first task to arrive materializes; the others wait for it and share
    the outcome.
    """

    __slots__ = ("_lock", "_result")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._result: bool | None = None

    def run(self, materialize) -> bool:
        with self._lock:
            if self._result is None:
                self._result = False
                self._result = materialize()
            return self._result


class FileSystemTierManager(SecondaryTierManager):
    """Pure-Python disk-backed secondary tier.

    Read-priority threads service load jobs preferentially; write-priority
    threads service store jobs preferentially.  Both groups can drain either
    queue, so neither starves.

    submit_store / submit_load are non-blocking: they enqueue tasks and return.
    get_finished_jobs() polls job completion and returns completed JobResults.

    Cross-process sharing:
        KV cache sharing between multiple vLLM instances using the same
        `root_dir` (e.g., via a shared PVC) works by default: `NONE_HASH`
        (the chain-hash seed for block content hashes) is derived from a fixed
        default seed, so identical token content produces identical block
        filenames across instances. Setting the `PYTHONHASHSEED` environment
        variable to the same value on all instances overrides the default seed,
        and is required to share a cache when using a non-cryptographic
        prefix-caching hash algorithm, which seeds `NONE_HASH` randomly.
    """

    allows_deferred_primary: ClassVar[bool] = True
    medium: ClassVar[Medium] = Medium.STORAGE

    def __init__(
        self,
        offloading_spec: "OffloadingSpec",
        parent_ctx: "ParentContext",
        tier_type: str,
        root_dir: str,
        n_read_threads: int = 16,
        n_write_threads: int = 16,
        enable_kv_events: bool = False,
        locality: str | None = None,
        backpressure_detector: BackpressureDetector | None = None,
        access_mode: OffloadAccessMode | str = OffloadAccessMode.READWRITE,
        blocks_per_io_task: int | None = None,
    ):
        """Args:
        offloading_spec: Contains normalized offloading configuration and
            blocks_per_chunk.
        parent_ctx: Handles into the composing tiering manager.
        tier_type: Tier type identifier, set by SecondaryTierFactory.
        root_dir: Root directory for block files.
        n_read_threads: Number of read-priority I/O threads.
        n_write_threads: Number of write-priority I/O threads.
        enable_kv_events: Emit BlockStored KV events for blocks
            successfully stored to this tier. Effective only when KV
            cache events are enabled globally (kv_events_config).
        locality: Whether this tier's storage is LOCAL or REMOTE relative
            to the publishing vLLM instance.
        backpressure_detector: Optional backpressure detector.
        access_mode: `read` serves loads but never writes blocks, `write`
            writes blocks but never serves loads, and `readwrite` (default)
            does both.
        blocks_per_io_task: Largest number of blocks one I/O task reads or
            writes. A job larger than this is split into contiguous slices
            that the thread pool runs in parallel, so one long request uses
            several I/O threads instead of one. None (default) runs each job
            as a single task.

        """
        super().__init__(
            offloading_spec,
            parent_ctx,
            tier_type,
            backpressure_detector,
            access_mode=access_mode,
        )
        self.locality = Locality(locality) if locality is not None else None

        self.events: list[OffloadingEvent] | None = None
        if enable_kv_events:
            if offloading_spec.kv_events_config.enable_kv_cache_events:
                self.events = []
            else:
                logger.warning(
                    "enable_kv_events is set on secondary tier '%s' but KV "
                    "cache events are disabled globally; the tier will not "
                    "emit events.",
                    tier_type,
                )
        # Record job execution information.
        self._job_records: dict[JobId, _JobRecord] = {}
        # Fatal errors recorded by FS worker threads.
        self._job_errors: dict[JobId, Exception] = {}

        self._block_size: int = self.block_size_bytes
        if blocks_per_io_task is not None and blocks_per_io_task < 1:
            raise ValueError(
                f"blocks_per_io_task must be >= 1, got {blocks_per_io_task}"
            )
        self._blocks_per_io_task = blocks_per_io_task

        # Opt in; FileMapper enables it only for a parallelism-invariant block.
        self.file_mapper = FileMapper.from_offloading_spec(
            root_dir=root_dir,
            offloading_spec=offloading_spec,
            blocks_per_file=offloading_spec.blocks_per_chunk,
            parallel_agnostic=True,
        )

        config_path = self.file_mapper.get_config_file_path()

        # Write config file. A read-only tier must not write anything, and may
        # be backed by a read-only mount (where even mkdir fails), so only a
        # writable tier touches the directory or creates the file.
        if self.access_mode.can_write:
            os.makedirs(os.path.dirname(config_path), exist_ok=True)
            if not os.path.exists(config_path):
                with open(config_path, "w") as f:
                    json.dump(
                        self.file_mapper.get_run_config(), f, indent=2, sort_keys=True
                    )

        # Prefer O_DIRECT to bypass the page cache, but fall back to buffered
        # I/O on filesystems that reject it (e.g. overlayfs, some NFS mounts)
        # rather than failing every block.
        # This can result in a write as part of the probe even if we are in
        # read only mode.
        self._use_o_direct = probe_o_direct(os.path.dirname(config_path))
        if not self._use_o_direct:
            logger.warning(
                "O_DIRECT is not supported at '%s'; falling back to buffered "
                "I/O for the '%s' KV offload tier.",
                root_dir,
                tier_type,
            )

        self._pool: DualQueueThreadPool[JobId] = DualQueueThreadPool(
            n_read_threads,
            n_write_threads,
            thread_name_prefix="vllm_kv_py_fs",
        )

        self._lookup_manager = FsAsyncLookupManager(self.file_mapper, self.tier_type)
        # Set while drain_jobs() / shutdown waits on the pool
        self._draining = False

    @override
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        result = self._lookup_manager.lookup(key, req_context)
        if result is None:
            return LookupResult.RETRY
        return LookupResult.HIT if result else LookupResult.MISS

    @override
    def submit_store(self, job_metadata: TransferJob) -> None:
        job_id = job_metadata.job_id
        record = self._job_records[job_id] = _JobRecord(job_metadata)

        keys = list(job_metadata.keys)
        paths = [self.file_mapper.get_file_name(key) for key in keys]
        offsets = [int(cid) * self._block_size for cid in job_metadata.chunk_ids]
        slices = _split(len(paths), self._blocks_per_io_task)
        count_lock = threading.Lock()

        def make_store_task(sl: range):
            def store_task() -> None:
                n = batch_store_block(
                    paths[sl.start : sl.stop],
                    self._primary_kv_view,
                    offsets[sl.start : sl.stop],
                    self._block_size,
                    self._use_o_direct,
                )
                with count_lock:
                    record.transferred_blocks = (record.transferred_blocks or 0) + n

            return store_task

        self._pool.enqueue_store(
            job_id, len(slices), [make_store_task(sl) for sl in slices]
        )

    @override
    def submit_load(self, job_metadata: TransferJob) -> None:
        job_id = job_metadata.job_id
        record = self._job_records[job_id] = _JobRecord(job_metadata)

        n_tasks = _num_load_tasks(job_metadata, self._blocks_per_io_task)
        once = _MaterializeOnce()
        materialized_keys: list[OffloadKey] = []
        materialized_offsets: list[int] = []

        def materialize() -> bool:
            try:
                materialized = self._materialize_under_lock(job_metadata)
            except Exception as exc:
                # Allocation raised an error that must be propagated
                # to the scheduler thread.
                self._job_errors[job_id] = exc
                raise
            if materialized:
                # keys/chunk_ids are valid only after materialization; copy
                # them once so every task slices the same sequences.
                materialized_keys.extend(job_metadata.keys)
                materialized_offsets.extend(
                    int(cid) * self._block_size for cid in job_metadata.chunk_ids
                )
                assert len(materialized_keys) == len(materialized_offsets)
                record.slices = _split_even(len(materialized_keys), n_tasks)
                record.slice_loaded = [0] * n_tasks
            return materialized

        def make_load_task(idx: int):
            def load_task() -> None:
                if not once.run(materialize):
                    return
                assert record.slice_loaded is not None and record.slices is not None
                sl = record.slices[idx]
                if not sl:
                    return
                # TODO (varun): Path generation is expensive. Consider doing in
                # Scheduler thread.
                paths = [
                    self.file_mapper.get_file_name(k)
                    for k in materialized_keys[sl.start : sl.stop]
                ]
                offsets = materialized_offsets[sl.start : sl.stop]
                try:
                    batch_load_block(
                        paths,
                        self._primary_kv_view,
                        offsets,
                        self._block_size,
                        self._use_o_direct,
                    )
                    record.slice_loaded[idx] = len(paths)
                except OSError as exc:
                    # Runs on the pool worker thread. Record how many blocks
                    # this slice loaded before the failure so get_finished_jobs
                    # can keep the loaded prefix; this write precedes task_done,
                    # so the scheduler reads it safely under the GIL once the
                    # finished queue hands back this job.
                    record.slice_loaded[idx] = getattr(exc, "num_succeeded", 0)
                    # Surfaces errno (e.g. EMFILE "Too many open files") for
                    # both the C and Python load paths.
                    logger.debug(
                        "Load of %d blocks for job %s failed at block %d: %s",
                        len(paths),
                        job_id,
                        sl.start + record.slice_loaded[idx],
                        exc,
                    )
                    raise

            return load_task

        self._pool.enqueue_load(
            job_id,
            n_tasks,
            [make_load_task(i) for i in range(n_tasks)],
        )

    @override
    def get_finished_jobs(self) -> Iterable[JobResult]:
        """Collect finished jobs; a failed promotion marks only its failed keys
        as a miss here (scheduler thread)."""
        if self._job_errors:
            # Raise allocation errors in scheduler thread.
            raise next(iter(self._job_errors.values()))
        results = []
        for finished in self._pool.get_finished():
            job_id = finished.job_id
            record = self._job_records.pop(job_id)

            if record.slice_loaded is not None:
                assert record.slices is not None
                record.transferred_blocks = _loaded_prefix(
                    record.slice_loaded, record.slices
                )
            block_count = record.transferred_blocks
            transfer_bytes = (
                block_count * self._block_size if block_count is not None else None
            )

            if (not record.job.is_promotion) and finished.success:
                # Successful store makes previously absent keys known-present.
                store_keys = record.job.keys
                self._lookup_manager.mark_present(store_keys)
                if self.events is not None and store_keys:
                    req_ctx = record.job.req_context
                    self.events.append(
                        OffloadingEvent(
                            keys=list(store_keys),
                            medium=self.medium,
                            removed=False,
                            locality=self.locality,
                            req_id=req_ctx.req_id,
                            positions=[record.job.positions.get(k) for k in store_keys],
                        )
                    )

            is_load_materialized = record.job.is_promotion and block_count is not None
            if is_load_materialized and not finished.success:
                # A batched load stops at the first bad block and reports how
                # many loaded before it. Those earlier blocks are kept in the
                # primary tier (reported via successful_keys); only this block
                # and the ones after it are marked a miss and recomputed.
                load_keys = list(record.job.keys)
                assert block_count <= len(load_keys)
                successful = load_keys[:block_count]
                failed = load_keys[block_count:]

                self._lookup_manager.mark_miss(failed)
                results.append(
                    JobResult(
                        job_id=finished.job_id,
                        success=False,
                        successful_keys=tuple(successful) if successful else None,
                        transfer_time=finished.transfer_time,
                        transfer_bytes=transfer_bytes,
                        finished_at=finished.finished_at,
                    )
                )
                continue

            results.append(
                JobResult(
                    job_id=finished.job_id,
                    success=finished.success,
                    transfer_time=finished.transfer_time,
                    transfer_bytes=transfer_bytes,
                    finished_at=finished.finished_at,
                )
            )
        return results

    @override
    def take_events(self) -> Iterable[OffloadingEvent]:
        if self.events is not None:
            yield from self.events
            self.events.clear()

    @contextmanager
    def _drain_scope(self):
        """Mark the tier as draining when the block runs"""
        self._draining = True
        try:
            yield
        finally:
            self._draining = False

    def _materialize_under_lock(self, transfer_job: TransferJob) -> bool:
        """Determine if the manager_lock can be acquired and materialize
        job under the lock.
        Returns True, if lock acquired and materialization successful.
        Returns False, if lock can't be acquired or materialization failed.
        Raise if materialize() raises.
        """
        while True:
            if self._draining:
                return False
            if self.manager_lock.acquire(timeout=_MANAGER_LOCK_POLL_S):
                try:
                    return transfer_job.materialize()
                finally:
                    self.manager_lock.release()

    @override
    def drain_jobs(self) -> None:
        """Block until all in-flight transfers in the threadpool finish."""
        with self._drain_scope():
            self._pool.wait_idle()

    def on_request_finished(self, req_context: ReqContext) -> None:
        self._lookup_manager.cleanup(req_context.req_id)

    @override
    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        self._lookup_manager.flush()

    @override
    def shutdown(self) -> None:
        """Release resources held by this tier.

        Shuts down the lookup manager and the thread pool,
        clearing pending tasks and waiting for active threads to complete.
        """
        self._lookup_manager.shutdown()
        with self._drain_scope():
            self._pool.shutdown(wait=True)
