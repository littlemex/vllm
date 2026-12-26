# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AsyncLookupManager: per-tier async lookup manager for secondary tier
existence checks.

Each secondary tier that wants non-blocking lookups composes its own
AsyncLookupManager instance internally.  The manager maintains lookup
state and uses a background thread to execute batch_lookup() calls.

Locking design
--------------
There is no explicit lock.  Thread safety is achieved by ownership:

* _lookup_state, _req_keys, and _lookup_batch are owned by whichever thread
  holds the OffloadingManager lock.  lookup(), flush(), cleanup(), and reset()
  access them directly.  That is usually the scheduler thread, but a tier reached
  through ParentManager -- a peer lookup fanning out from another tier, say --
  can arrive on the tiering manager's tier-poll thread instead.  Both hold
  the manager lock, so the accesses stay serialized.

* _lookup_queue is written by the scheduler (flush → put_nowait, one item
  per step) and read by the background thread (get).  queue.Queue is
  thread-safe.

* _pending_results is written by the background thread (put) and read by
  the scheduler (get_nowait inside drain_results).  queue.SimpleQueue is
  thread-safe by design.

lookup() accumulates new keys in _lookup_batch without touching the queue.
flush() is called once per step from the tier's on_schedule_end(), posting
the entire batch as a single queue item so the background thread sees one
batch per step.
Results are drained on the first lookup after each flush, at flush(), and
after worker shutdown.

Probing is parallel when configured (`LookupConfig`): flush() splits each
request's keys into jobs of at most `chunk_keys` keys, interleaved across
requests so one long prompt does not hold back short ones, and `workers`
threads probe them. Results are still applied only on the scheduler thread.
A request whose keys stay unresolved past `deadline_s` sees them as absent
(the key stays pending for other requests). With `max_pending_keys`, keys
beyond that many unresolved ones are not probed and read as absent. The
defaults (one worker, one job per request, no deadline, no bound, no
cancellation, no statistics log) are the original behaviour. In-flight
lookups with no remaining request references are retained until drained or
reset, allowing new requests to share the same probe; a successful store
drops such an orphan instead (see mark_present()). With `cancel_unwanted`, a
queued job none of whose keys is still asked for is skipped instead.
"""

import itertools
import queue
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from enum import Enum, auto

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import OffloadKey, ReqContext

logger = init_logger(__name__)


class LookupPhase(Enum):
    """Lifecycle phase of a lookup probe."""

    PENDING = auto()  # Accumulated in _lookup_batch, but not yet submitted.
    IN_FLIGHT = auto()  # Submitted to the worker, but not yet resolved.
    RESOLVED = auto()  # A final verdict has been applied to the state.


@dataclass(slots=True)
class LookupState:
    generation: int
    phase: LookupPhase = LookupPhase.PENDING
    # None while pending/in flight; True if the key is known to exist (a probe
    # found it, or this instance stored it); False if absent or explicitly
    # marked missing after a failed load.
    result: bool | None = None
    request_ids: set[str] = field(default_factory=set)  # requests asking for the lookup
    # Context of the latest asker, to probe again if a cancelled probe's key
    # is asked for again.
    req_context: ReqContext | None = None


@dataclass(frozen=True)
class LookupConfig:
    """How a tier probes for existence (see the module docstring)."""

    workers: int = 1
    # Keys per job; 0 keeps one job per request.
    chunk_keys: int = 0
    # Seconds a request waits for its keys before treating them as absent.
    deadline_s: float | None = None
    # Unresolved keys beyond this many are not probed (0: no bound).
    max_pending_keys: int = 0
    # Skip a queued job once none of its keys is asked for any more.
    cancel_unwanted: bool = False
    # Log the probe statistics at most this often (0: never).
    stats_log_interval_s: float = 0.0

    def __post_init__(self) -> None:
        if self.workers < 1:
            raise ValueError(f"lookup workers must be >= 1, got {self.workers}")
        if self.chunk_keys < 0 or self.max_pending_keys < 0:
            raise ValueError("lookup chunk_keys and max_pending_keys must be >= 0")
        if self.deadline_s is not None and self.deadline_s <= 0:
            raise ValueError(f"lookup deadline_s must be > 0, got {self.deadline_s}")
        if self.stats_log_interval_s < 0:
            raise ValueError("lookup stats_log_interval_s must be >= 0")

    @classmethod
    def from_kwargs(
        cls,
        lookup_workers: int = 1,
        lookup_chunk_keys: int = 0,
        lookup_deadline_s: float | None = None,
        lookup_max_pending_keys: int = 0,
        lookup_cancel_unwanted: bool = False,
        lookup_stats_log_interval_s: float = 0.0,
    ) -> "LookupConfig":
        """From a tier's `lookup_*` settings."""
        return cls(
            workers=lookup_workers,
            chunk_keys=lookup_chunk_keys,
            deadline_s=lookup_deadline_s,
            max_pending_keys=lookup_max_pending_keys,
            cancel_unwanted=lookup_cancel_unwanted,
            stats_log_interval_s=lookup_stats_log_interval_s,
        )


@dataclass(slots=True)
class _ProbeJob:
    req_context: ReqContext
    entries: list[tuple[OffloadKey, int]]
    enqueued_at: float
    # Keys of this job still asked for by some request; at 0 the job is
    # cancelled and the worker skips the probe.
    live: int = 0
    cancelled: bool = False


class _ProbeStats:
    """Counters shared by the workers and the scheduler thread."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        self.jobs = 0
        self.keys = 0
        self.hits = 0
        self.errors = 0
        self.cancelled_jobs = 0
        self.queue_wait_sum = 0.0
        self.queue_wait_max = 0.0
        self.probe_sum = 0.0
        self.probe_max = 0.0
        self.expired_keys = 0
        self.shed_keys = 0


class AsyncLookupManager(ABC):
    """Per-tier async lookup manager for secondary tier existence checks.

    Each secondary tier that wants non-blocking lookups composes its own
    AsyncLookupManager instance internally. The manager maintains lookup
    state (cache, queue) and uses a background thread to execute the actual
    batch_lookup() calls.

    Subclasses implement only batch_lookup() — all queue management,
    state tracking, and result delivery is provided by this base class.

    The owning tier delegates its lookup(), on_schedule_end(), and
    on_request_finished() to this manager:
      - lookup() → drain_results() + lookup state check
      - on_schedule_end() → flush()
      - on_request_finished() → cleanup()
    """

    def __init__(
        self,
        tier_type: str,
        config: LookupConfig | None = None,
    ) -> None:
        self._tier_type = tier_type
        self._config = config or LookupConfig()
        # Deadline bookkeeping (only with deadline_s): req_id -> number of
        # unresolved keys it references, the time that number last rose
        # from 0, and the seconds it waited in earlier such periods. A
        # request that asks for its keys in several rounds (a prefix scan
        # with a lookup window) waits in several periods; the deadline
        # covers their sum, not the time between them.
        self._track_wait = self._config.deadline_s is not None
        self._req_unresolved: dict[str, int] = {}
        self._req_started: dict[str, float] = {}
        self._req_waited: dict[str, float] = {}
        # req_id -> keys it was told are absent without a verdict (deadline
        # passed, or shed by the bound); they stay absent for that request.
        self._req_absent: dict[str, set[OffloadKey]] = {}
        # In-flight key -> its job, to cancel a job nobody waits for.
        self._inflight_jobs: dict[OffloadKey, _ProbeJob] = {}
        # Keys not resolved yet (pending or in flight).
        self._num_unresolved = 0
        self._stats = _ProbeStats()
        self._last_stats_log = time.monotonic()

        # key → LookupState; scheduler-owned, no lock needed.
        self._lookup_state: dict[OffloadKey, LookupState] = {}
        # req_id → keys looked up by that request (reverse index for cleanup).
        self._req_keys: dict[str, set[OffloadKey]] = {}
        # Results from an older state must not be applied after cleanup removes
        # and recreates a key.
        self._next_generation = 0

        # Accumulates (key, req_context, generation) triples during lookup().
        # Flushed as one queue item per step by flush().
        self._lookup_batch: list[tuple[OffloadKey, ReqContext, int]] = []

        # Scheduler → workers: probe jobs, in the order they should run.
        # None is used as a shutdown sentinel (one per worker).
        self._lookup_queue: queue.SimpleQueue[_ProbeJob | None] = queue.SimpleQueue()

        # Worker → scheduler: completed request-group result batches.
        # Each item is a list of (key, generation) pairs and the parallel hits.
        # SimpleQueue is explicitly thread-safe for one writer / one reader.
        self._pending_results: queue.SimpleQueue[
            tuple[list[tuple[OffloadKey, int]], list[bool]]
        ] = queue.SimpleQueue()
        self._need_to_drain: bool = False

        workers = self._config.workers
        self._threads = [
            threading.Thread(
                target=self._worker,
                name=(
                    f"vllm_offloading_lookup_{tier_type}"
                    if workers == 1
                    else f"vllm_offloading_lookup_{tier_type}_{i}"
                ),
                daemon=True,
            )
            for i in range(workers)
        ]
        for thread in self._threads:
            thread.start()
        self._thread = self._threads[0]

    @abstractmethod
    def batch_lookup(
        self, keys: list[OffloadKey], req_context: ReqContext
    ) -> Iterable[bool]:
        """Check whether a batch of blocks exist in this tier.

        Called from the worker thread — must be synchronous and must not
        touch the primary tier or scheduler state.

        Returns a list parallel to keys: True if present, False if not.
        Any other length is a tier bug and fails the engine.
        """
        ...

    # ------------------------------------------------------------------
    # Scheduler-thread API
    # ------------------------------------------------------------------

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> bool | None:
        """Non-blocking lookup called from the scheduler thread.

        Returns:
            True  — block is present in this tier.
            False — block is not present in this tier.
            None  — result not yet available; retry next step.

        """
        if self._need_to_drain:
            self.drain_results()
            self._need_to_drain = False
        req_id = req_context.req_id
        state = self._lookup_state.get(key)
        absent = self._req_absent.get(req_id)
        if absent is not None and key in absent:
            # Already told absent without a verdict: a verdict found since
            # then is used, otherwise it stays absent for this request.
            if state is not None and state.result is not None:
                return state.result
            return False
        if self._waited_too_long(req_id):
            if state is not None and state.result is not None:
                return self._attach(key, state, req_id, req_context)
            if state is not None and req_id in state.request_ids:
                # Stop waiting on it: the key stays pending for others.
                self._req_keys[req_id].discard(key)
                self._release(key, state, req_id)
            self._req_absent.setdefault(req_id, set()).add(key)
            with self._stats.lock:
                self._stats.expired_keys += 1
            return False
        if state is None:
            cfg = self._config
            if cfg.max_pending_keys and self._num_unresolved >= cfg.max_pending_keys:
                # Too much unresolved already: do not queue more probing.
                self._req_absent.setdefault(req_id, set()).add(key)
                with self._stats.lock:
                    self._stats.shed_keys += 1
                return False
            state = LookupState(generation=self._next_generation)
            self._next_generation += 1
            self._lookup_state[key] = state
            self._lookup_batch.append((key, req_context, state.generation))
            self._num_unresolved += 1
        return self._attach(key, state, req_id, req_context)

    def _attach(
        self,
        key: OffloadKey,
        state: LookupState,
        req_id: str,
        req_context: ReqContext,
    ) -> bool | None:
        """Make `req_id` a waiter of `key` and return the current verdict."""
        if req_id not in state.request_ids:
            if not state.request_ids and state.phase is LookupPhase.IN_FLIGHT:
                # An orphaned probe is wanted again: count it live again.
                job = self._inflight_jobs.get(key)
                if job is not None:
                    job.live += 1
                    job.cancelled = False
            state.request_ids.add(req_id)
            self._req_keys.setdefault(req_id, set()).add(key)
            if state.result is None:
                self._wait_started(req_id)
        state.req_context = req_context
        return state.result

    def flush(self) -> None:
        """Post this step's accumulated keys to the worker thread.

        Called once per step from on_schedule_end() after all lookup() calls
        are done. The worker receives the full batch and processes it during
        the model-execution window, maximising time available before the next
        step's drain_results(). Also drains completed lookups when there
        are no new keys to submit.
        """
        self.drain_results()
        self._need_to_drain = True
        batch = self._lookup_batch
        self._lookup_batch = []
        # Group by request, in first-seen order.
        groups: dict[str, tuple[ReqContext, list[tuple[OffloadKey, int]]]] = {}
        for key, req_context, generation in batch:
            state = self._lookup_state.get(key)
            if state is None or state.generation != generation:
                continue
            assert state.phase is LookupPhase.PENDING
            state.phase = LookupPhase.IN_FLIGHT
            req_id = req_context.req_id
            if req_id not in groups:
                groups[req_id] = (req_context, [])
            groups[req_id][1].append((key, generation))
        now = time.monotonic()
        size = self._config.chunk_keys
        chunked = [
            [
                _ProbeJob(ctx, entries[i : i + size], now)
                for i in range(0, len(entries), size)
            ]
            if size
            else [_ProbeJob(ctx, entries, now)]
            for ctx, entries in groups.values()
        ]
        # Round-robin across requests.
        for round_jobs in itertools.zip_longest(*chunked):
            for job in round_jobs:
                if job is None:
                    continue
                job.live = len(job.entries)
                for key, _ in job.entries:
                    self._inflight_jobs[key] = job
                self._lookup_queue.put(job)
        self._maybe_log_stats(now)

    def drain_results(self) -> None:
        """Apply pending worker results to _lookup_state.

        Called from lookup(), flush(), and shutdown() on the scheduler thread.
        """
        while True:
            try:
                entries, hits = self._pending_results.get_nowait()
            except queue.Empty:
                break
            # Checked here because an assertion in the worker thread would only
            # kill that thread and leave its lookups in flight forever.
            assert len(hits) == len(entries), (
                f"batch_lookup on tier {self._tier_type} returned {len(hits)} "
                f"results for {len(entries)} keys"
            )
            for (key, generation), result in zip(entries, hits):
                state = self._lookup_state.get(key)
                if state is None or state.generation != generation:
                    continue
                self._inflight_jobs.pop(key, None)
                if not state.request_ids:
                    del self._lookup_state[key]
                    self._num_unresolved -= 1
                    continue
                assert state.phase is LookupPhase.IN_FLIGHT
                if result is None:
                    # Cancelled before probing, then asked for again: probe it
                    # again under a new generation.
                    assert state.req_context is not None
                    state.generation = self._next_generation
                    self._next_generation += 1
                    state.phase = LookupPhase.PENDING
                    self._lookup_batch.append((key, state.req_context, state.generation))
                    continue
                self._num_unresolved -= 1
                # Each lookup generation is enqueued exactly once. A matching
                # generation must not receive a second result; stale
                # generations were discarded above.
                assert state.result is None, (
                    "cached key received a second lookup result; the "
                    "enqueue-once invariant is broken and could reopen the "
                    "failed-load livelock"
                )
                state.result = result
                state.phase = LookupPhase.RESOLVED
                for req_id in state.request_ids:
                    self._wait_done(req_id)

    def mark_miss(self, keys: Collection[OffloadKey]) -> None:
        """Force the cached verdict for `keys` to False after a failed load, so
        the scheduler stops re-issuing the doomed promotion (livelock, #49176).
        Keys with no cached entry are skipped, and so are keys whose entry is
        a newer probe still PENDING or IN_FLIGHT: its own result will land,
        and forcing it to RESOLVED here would trip the phase asserts in
        flush() / drain_results() on the scheduler thread."""
        for key in keys:
            state = self._lookup_state.get(key)
            if state is not None and state.phase is LookupPhase.RESOLVED:
                state.result = False

    def mark_present(self, keys: Collection[OffloadKey]) -> None:
        """Record that keys were successfully stored to this tier.

        Unlike mark_miss(), which leaves a newer probe alone (#59096), a store
        completion is newer information than any probe started before it, so
        this supersedes them: advancing the generation makes a stale pending
        batch entry fail flush()'s generation check and a stale in-flight
        result fail drain_results()'s, before either phase assert is reached.

        Keys with no cached entry are skipped, since a verdict with no owning
        request could never be reclaimed. An in-flight entry whose requests all
        finished is dropped; cleanup() already removed the reverse-index
        entries, so its late result is simply ignored.
        """
        for key in keys:
            state = self._lookup_state.get(key)
            if state is None or state.result is True:
                continue
            unresolved = state.phase is not LookupPhase.RESOLVED
            if not state.request_ids:
                del self._lookup_state[key]
                if unresolved:
                    self._num_unresolved -= 1
                # cleanup() already took this key off its job's live count.
                self._inflight_jobs.pop(key, None)
                continue
            # Generations are opaque identity tokens compared for equality
            # only, so bumping one key cannot affect another key's results.
            state.generation = self._next_generation
            self._next_generation += 1
            state.result = True
            state.phase = LookupPhase.RESOLVED
            if unresolved:
                self._num_unresolved -= 1
                for req_id in state.request_ids:
                    self._wait_done(req_id)
            self._forget_inflight(key)

    def cleanup(self, req_id: str) -> None:
        """Release request references, retaining in-flight lookups.

        Called from the tier's on_request_finished(). Uses the reverse
        index to visit only keys associated with this request.
        """
        for key in self._req_keys.pop(req_id, ()):
            self._release(key, self._lookup_state[key], req_id)
        self._req_unresolved.pop(req_id, None)
        self._req_started.pop(req_id, None)
        self._req_waited.pop(req_id, None)
        self._req_absent.pop(req_id, None)

    def reset(self) -> None:
        """Discard cached and outstanding probes without waiting for the worker."""
        # Keep generations increasing so late results cannot match new probes.
        self._lookup_state.clear()
        self._req_keys.clear()
        self._lookup_batch.clear()
        self._req_unresolved.clear()
        self._req_started.clear()
        self._req_waited.clear()
        self._req_absent.clear()
        if self._config.cancel_unwanted:
            for job in self._inflight_jobs.values():
                job.cancelled = True
        self._inflight_jobs.clear()
        self._num_unresolved = 0

    def shutdown(self) -> None:
        """Stop the worker thread and drain completed lookups."""
        for _ in self._threads:
            self._lookup_queue.put(None)  # unblock each worker's get()
        for thread in self._threads:
            thread.join()
        self.drain_results()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _release(self, key: OffloadKey, state: LookupState, req_id: str) -> None:
        """Drop `req_id` as a waiter of `key` (the caller updates _req_keys)."""
        state.request_ids.discard(req_id)
        if state.result is None:
            self._wait_done(req_id)
        if state.request_ids:
            return
        if state.phase is LookupPhase.IN_FLIGHT:
            # Kept so a new asker shares the probe; its job may be skipped.
            self._job_key_unwanted(self._inflight_jobs.get(key))
            return
        if state.phase is LookupPhase.PENDING:
            self._num_unresolved -= 1
        del self._lookup_state[key]

    def _forget_inflight(self, key: OffloadKey) -> None:
        """A waited-for in-flight key got its verdict another way."""
        self._job_key_unwanted(self._inflight_jobs.pop(key, None))

    def _job_key_unwanted(self, job: _ProbeJob | None) -> None:
        if job is None:
            return
        job.live -= 1
        if job.live <= 0 and self._config.cancel_unwanted:
            # Nobody waits for any key of the job: skip probing.
            job.cancelled = True

    def _wait_started(self, req_id: str) -> None:
        if not self._track_wait:
            return
        n = self._req_unresolved.get(req_id, 0)
        if n == 0:
            self._req_started[req_id] = time.monotonic()
        self._req_unresolved[req_id] = n + 1

    def _wait_done(self, req_id: str) -> None:
        if not self._track_wait:
            return
        n = self._req_unresolved.get(req_id, 0) - 1
        if n > 0:
            self._req_unresolved[req_id] = n
        else:
            self._req_unresolved.pop(req_id, None)
            started = self._req_started.pop(req_id, None)
            if started is not None:
                self._req_waited[req_id] = (
                    self._req_waited.get(req_id, 0.0) + time.monotonic() - started
                )

    def _waited_too_long(self, req_id: str) -> bool:
        started = self._req_started.get(req_id)
        deadline_s = self._config.deadline_s
        if started is None or deadline_s is None:
            return False
        waited = self._req_waited.get(req_id, 0.0) + time.monotonic() - started
        return waited > deadline_s

    def _maybe_log_stats(self, now: float) -> None:
        interval = self._config.stats_log_interval_s
        if interval <= 0 or now - self._last_stats_log < interval:
            return
        elapsed = now - self._last_stats_log
        self._last_stats_log = now
        st = self._stats
        with st.lock:
            if not (st.jobs or st.cancelled_jobs or st.expired_keys or st.shed_keys):
                return
            jobs = max(st.jobs, 1)
            line = (
                f"jobs={st.jobs} keys={st.keys} hits={st.hits} "
                f"errors={st.errors} cancelled_jobs={st.cancelled_jobs} "
                f"queue_wait_mean_s={st.queue_wait_sum / jobs:.4f} "
                f"queue_wait_max_s={st.queue_wait_max:.4f} "
                f"probe_mean_s={st.probe_sum / jobs:.4f} "
                f"probe_max_s={st.probe_max:.4f} "
                f"probe_s_per_key={st.probe_sum / max(st.keys, 1):.5f} "
                f"expired_keys={st.expired_keys} shed_keys={st.shed_keys}"
            )
            st.reset()
        logger.info(
            "Lookup stats tier %s over %.0f s: %s, unresolved=%d, queued_jobs=%d, "
            "workers=%d",
            self._tier_type,
            elapsed,
            line,
            self._num_unresolved,
            self._lookup_queue.qsize(),
            self._config.workers,
        )

    @property
    def stats(self) -> dict[str, int]:
        return {
            "unresolved": self._num_unresolved,
            "inflight_keys": len(self._inflight_jobs),
        }

    def _worker(self) -> None:
        stats = self._stats
        while True:
            job = self._lookup_queue.get()
            if job is None:
                break
            entries = job.entries
            if job.cancelled:
                with stats.lock:
                    stats.cancelled_jobs += 1
                self._pending_results.put((entries, [None] * len(entries)))
                continue
            keys = [key for key, _ in entries]
            started = time.monotonic()
            error = False
            try:
                hits = list(self.batch_lookup(keys, job.req_context))
            except Exception as exc:
                logger.warning(
                    "batch_lookup failed on tier %s for %d keys: %s",
                    self._tier_type,
                    len(keys),
                    exc,
                )
                hits = [False] * len(keys)
                error = True
            took = time.monotonic() - started
            waited = started - job.enqueued_at
            with stats.lock:
                stats.jobs += 1
                stats.keys += len(keys)
                stats.hits += sum(1 for h in hits if h is True)
                stats.errors += int(error)
                stats.queue_wait_sum += waited
                stats.queue_wait_max = max(stats.queue_wait_max, waited)
                stats.probe_sum += took
                stats.probe_max = max(stats.probe_max, took)
            # Post each completed job before processing the next one. The
            # lists are not modified after they are enqueued.
            self._pending_results.put((entries, hits))
