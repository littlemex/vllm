# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RemoteMemoryTierManager: a secondary tier in the DRAM of a memory server.

Configure it as an out-of-tree tier:

    {"type": "RemoteMemoryTierManager",
     "module_path": "vllm.v1.kv_offload.tiering.memsrv.manager",
     "endpoint": "tcp://<memory server private ip>:17950"}

The server keeps the chunks, the index and the eviction (see `server.py`);
this tier reserves and acquires slots there and moves the bytes itself over
the data plane. Chunks are grouped per namespace: the configured
``namespace`` prefix plus a digest of the engine's KV layout (the same run
description the filesystem tier uses for its directory), so engines with the
same layout share chunks and different layouts never mix.
"""

from __future__ import annotations

import itertools
import os
import queue
import time
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import zmq

from vllm.logger import init_logger
from vllm.v1.kv_offload.async_lookup import AsyncLookupManager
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
from vllm.v1.kv_offload.tiering.backpressure import BackpressureDetector
from vllm.v1.kv_offload.tiering.base import (
    JobResult,
    ParentContext,
    ScheduleEndContext,
    TransferJob,
)
from vllm.v1.kv_offload.tiering.deferred_setup import DeferredPrimaryRegionSetup
from vllm.v1.kv_offload.tiering.memsrv import protocol
from vllm.v1.kv_offload.tiering.memsrv.server import set_heartbeat
from vllm.v1.kv_offload.tiering.memsrv.client import (
    ClientConfig,
    IoLoop,
    JobOutcome,
    JobSpec,
)
from vllm.v1.kv_offload.tiering.memsrv.dataplane import (
    ClientDataPlane,
    NixlClientDataPlane,
    ShmClientDataPlane,
    preload_libcuda,
)

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import OffloadingSpec

logger = init_logger(__name__)

_DRAIN_WARN_S = 5.0
# Data planes that could not be closed safely; kept for the process lifetime.
_LEAKED: list[ClientDataPlane] = []


def namespace_for(prefix: str, offloading_spec: OffloadingSpec) -> str:
    mapper = FileMapper.from_offloading_spec(
        root_dir=prefix,
        offloading_spec=offloading_spec,
        blocks_per_file=offloading_spec.blocks_per_chunk,
        parallel_agnostic=True,
    )
    return f"{mapper.base_path}_r{mapper.rank}"


class _MemsrvLookup(AsyncLookupManager):
    """Batched QUERY on a socket owned by the lookup worker thread.

    A timeout or an open circuit breaker counts as a miss: the request
    computes the chunks instead of waiting on the server.
    """

    def __init__(self, tier: RemoteMemoryTierManager, tier_type: str) -> None:
        self._tier = tier
        self._sock: zmq.Socket | None = None
        self._rid = itertools.count(1)
        self.timeouts = 0
        super().__init__(tier_type=tier_type)

    def _socket(self) -> zmq.Socket:
        if self._sock is None:
            sock = zmq.Context.instance().socket(zmq.DEALER)
            sock.setsockopt(zmq.LINGER, 0)
            set_heartbeat(sock)
            sock.connect(self._tier._client_cfg.endpoint)
            self._sock = sock
        return self._sock

    def batch_lookup(
        self, keys: list[OffloadKey], req_context: ReqContext
    ) -> Iterable[bool]:
        io = self._tier._io
        if io is None or io.breaker_open():
            return [False] * len(keys)
        out: list[bool] = []
        step = protocol.MAX_KEYS_PER_MESSAGE
        for b0 in range(0, len(keys), step):
            batch = keys[b0 : b0 + step]
            got = self._query(batch)
            if got is None:
                return out + [False] * (len(keys) - len(out))
            out.extend(got)
        return out

    def _query(self, keys: list[OffloadKey]) -> list[bool] | None:
        sock = self._socket()
        rid = next(self._rid)
        try:
            sock.send(
                protocol.encode(
                    {
                        "op": protocol.QUERY,
                        "rid": rid,
                        "ns": self._tier.namespace,
                        "keys": list(keys),
                    }
                ),
                zmq.NOBLOCK,
            )
        except zmq.Again:
            self._drop_socket()
            return None
        deadline = time.monotonic() + self._tier._query_timeout_s
        while True:
            left = deadline - time.monotonic()
            if left <= 0 or not sock.poll(int(left * 1000) + 1):
                self.timeouts += 1
                # A fresh socket drops this query instead of queueing more
                # behind it while the server is away.
                self._drop_socket()
                return None
            reply = protocol.decode(sock.recv())
            if reply.get("rid") != rid:
                continue  # late answer to a query that already timed out
            present = reply.get("present") if reply.get("ok") else None
            if not isinstance(present, list) or len(present) != len(keys):
                return None
            return [bool(p) for p in present]

    def _drop_socket(self) -> None:
        if self._sock is not None:
            self._sock.close(linger=0)
            self._sock = None

    def shutdown(self) -> None:
        super().shutdown()
        self._drop_socket()


class RemoteMemoryTierManager(DeferredPrimaryRegionSetup):
    medium: ClassVar[Medium] = Medium.CPU

    def __init__(
        self,
        offloading_spec: OffloadingSpec,
        parent_ctx: ParentContext,
        tier_type: str,
        endpoint: str,
        namespace: str = "vllm",
        data_plane: str = "nixl",
        backend: str = "LIBFABRIC",
        data_plane_options: dict[str, Any] | None = None,
        max_inflight_requests: int = 16,
        request_bytes: int = 32 << 20,
        max_descriptor_bytes: int = 8 << 20,
        lease_s: float = 30.0,
        lease_margin_s: float = 2.0,
        rpc_timeout_s: float = 5.0,
        query_timeout_s: float = 0.5,
        breaker_threshold: int = 3,
        breaker_cooldown_s: float = 10.0,
        preload_libcuda_path: str | None = None,
        primary_registration_bytes: int = 0,
        enable_kv_events: bool = False,
        locality: str | None = "REMOTE",
        backpressure_detector: BackpressureDetector | None = None,
        access_mode: OffloadAccessMode | str = OffloadAccessMode.READWRITE,
    ) -> None:
        """Args:
        endpoint: Control socket of the memory server, tcp://<ip>:<port>.
        namespace: Prefix of the namespace; the KV layout digest is appended.
        data_plane: ``nixl`` (production) or ``shm`` (single-host tests).
        backend: NIXL backend, LIBFABRIC for EFA.
        data_plane_options: Extra keyword arguments of the data plane.
        max_inflight_requests: Transfer requests running at once.
        request_bytes: Target size of one transfer request.
        max_descriptor_bytes: Largest merged descriptor.
        lease_s: Lease asked for reservations and read pins.
        lease_margin_s: No new transfer is posted in the last part of a
            lease.
        rpc_timeout_s: Wait for a control reply before failing the step.
        query_timeout_s: Wait for a lookup reply before counting a miss.
        breaker_threshold: Consecutive control timeouts that open the
            breaker; while open, lookups miss and jobs fail at once.
        breaker_cooldown_s: How long the breaker stays open.
        preload_libcuda_path: libcuda to load before NIXL, for hosts that
            have no GPU driver.
        primary_registration_bytes: Register the primary buffer in segments
            of this size (0 registers it whole).

        """
        super().__init__(
            offloading_spec,
            parent_ctx,
            tier_type,
            backpressure_detector,
            access_mode=access_mode,
        )
        self.locality = Locality(locality) if locality is not None else None
        if data_plane not in ("nixl", "shm"):
            raise ValueError(f"data_plane must be 'nixl' or 'shm', not {data_plane!r}")
        if not query_timeout_s > 0:
            raise ValueError("query_timeout_s must be positive")
        if primary_registration_bytes < 0 or (
            primary_registration_bytes % self.block_size_bytes
        ):
            raise ValueError(
                "primary_registration_bytes must be a multiple of the chunk size"
            )
        self.namespace = namespace_for(namespace, offloading_spec)
        self._client_cfg = ClientConfig(
            endpoint=endpoint,
            namespace=self.namespace,
            slot_bytes=self.block_size_bytes,
            max_inflight_requests=max_inflight_requests,
            request_bytes=request_bytes,
            max_descriptor_bytes=max_descriptor_bytes,
            lease_s=lease_s,
            lease_margin_s=lease_margin_s,
            rpc_timeout_s=rpc_timeout_s,
            breaker_threshold=breaker_threshold,
            breaker_cooldown_s=breaker_cooldown_s,
        )
        self._client_cfg.validate()
        self._query_timeout_s = query_timeout_s
        self._data_plane_kind = data_plane
        self._backend = backend
        self._dp_options = dict(data_plane_options or {})
        self._preload_libcuda = preload_libcuda_path
        self._registration_bytes = primary_registration_bytes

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
        self._dp: ClientDataPlane | None = None
        self._io: IoLoop | None = None
        self._lookup_manager: _MemsrvLookup | None = None
        self._jobs: dict[int, TransferJob] = {}
        self._immediate: list[JobResult] = []
        self._init_region(self._setup)

    # ------------------------------------------------------------------

    def _setup(self) -> None:
        view = self._primary_kv_view
        if self._data_plane_kind == "nixl":
            preload_libcuda(self._preload_libcuda)
            dp: ClientDataPlane = NixlClientDataPlane(
                view,
                agent_name=f"memsrv-client-{os.getpid()}-{os.urandom(4).hex()}",
                backend=self._backend,
                registration_bytes=self._registration_bytes,
                **self._dp_options,
            )
            segment = dp.segment_bytes
        else:
            dp = ShmClientDataPlane(view, **self._dp_options)
            segment = view.nbytes
        try:
            io = IoLoop(self._client_cfg, dp, segment_bytes=max(1, segment))
        except BaseException:
            dp.close()
            raise
        self._dp = dp
        self._io = io
        self._lookup_manager = _MemsrvLookup(self, self.tier_type)
        logger.info(
            "Remote memory tier %s: server %s, namespace %s, %d-byte chunks",
            self.tier_type,
            self._client_cfg.endpoint,
            self.namespace,
            self.block_size_bytes,
        )

    # ------------------------------------------------------------------

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        if not self._request_is_ready(req_context):
            return LookupResult.MISS
        assert self._lookup_manager is not None
        result = self._lookup_manager.lookup(key, req_context)
        if result is None:
            return LookupResult.RETRY
        return LookupResult.HIT if result else LookupResult.MISS

    def submit_store(self, job_metadata: TransferJob) -> None:
        if not self._request_is_ready(job_metadata.req_context):
            self._immediate.append(JobResult(job_metadata.job_id, success=False))
            return
        self._submit(job_metadata)

    def submit_load(self, job_metadata: TransferJob) -> None:
        if not self._request_is_ready(job_metadata.req_context):
            self._immediate.append(JobResult(job_metadata.job_id, success=False))
            return
        # Called under the manager lock, so materialize directly.
        if not job_metadata.materialize() or not job_metadata.keys:
            self._immediate.append(JobResult(job_metadata.job_id, success=True))
            return
        self._submit(job_metadata)

    def _submit(self, job: TransferJob) -> None:
        assert self._io is not None
        self._jobs[job.job_id] = job
        self._io.submit(
            JobSpec(
                job_id=job.job_id,
                is_promotion=job.is_promotion,
                keys=list(job.keys),
                chunk_ids=np.asarray(job.chunk_ids, dtype=np.int64).copy(),
            )
        )

    def get_finished_jobs(self) -> Iterable[JobResult]:
        results = self._immediate
        self._immediate = []
        if self._io is None:
            return results
        while True:
            try:
                outcome = self._io.results.get_nowait()
            except queue.Empty:
                break
            results.append(self._to_result(outcome))
        return results

    def _to_result(self, out: JobOutcome) -> JobResult:
        job = self._jobs.pop(out.job_id)
        assert self._lookup_manager is not None
        success = bool(out.ok.all())
        successful_keys = None
        if out.is_promotion:
            if not success:
                failed = [k for k, ok in zip(out.keys, out.ok) if not ok]
                self._lookup_manager.mark_miss(failed)
                good = [k for k, ok in zip(out.keys, out.ok) if ok]
                successful_keys = tuple(good) if good else None
        elif out.stored:
            self._lookup_manager.mark_present(out.stored)
            if self.events is not None:
                self.events.append(
                    OffloadingEvent(
                        keys=list(out.stored),
                        medium=self.medium,
                        removed=False,
                        locality=self.locality,
                        req_id=job.req_context.req_id,
                        positions=[job.positions.get(k) for k in out.stored],
                    )
                )
        return JobResult(
            job_id=out.job_id,
            success=success,
            successful_keys=successful_keys,
            transfer_time=out.transfer_time,
            transfer_bytes=out.transfer_bytes,
            finished_at=out.finished_at,
        )

    def has_pending_work(self) -> bool:
        return bool(self._jobs) or bool(self._immediate)

    def take_events(self) -> Iterable[OffloadingEvent]:
        if self.events is not None:
            yield from self.events
            self.events.clear()

    def on_request_finished(self, req_context: ReqContext) -> None:
        if self._finish_request(req_context) and self._lookup_manager is not None:
            self._lookup_manager.cleanup(req_context.req_id)

    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        if self.is_ready() and self._lookup_manager is not None:
            self._lookup_manager.flush()

    def drain_jobs(self) -> None:
        """Wait for every submitted job; results stay queued for the next
        get_finished_jobs()."""
        if self._io is None:
            return
        start = time.monotonic()
        warned = False
        pending: list[JobResult] = []
        waiting = len(self._jobs)
        while waiting:
            try:
                outcome = self._io.results.get(timeout=0.1)
            except queue.Empty:
                if not warned and time.monotonic() - start > _DRAIN_WARN_S:
                    logger.warning(
                        "Remote memory tier still draining %d jobs after %.0fs",
                        waiting,
                        _DRAIN_WARN_S,
                    )
                    warned = True
                continue
            pending.append(self._to_result(outcome))
            waiting -= 1
        self._immediate.extend(pending)

    def shutdown(self) -> None:
        super().shutdown()
        if self._lookup_manager is not None:
            self._lookup_manager.shutdown()
            self._lookup_manager = None
        quiesced = True
        if self._io is not None:
            quiesced = self._io.stop()
            self._io = None
        if self._dp is not None and quiesced:
            self._dp.close()
            self._dp = None
        elif self._dp is not None:
            # A transfer may still access the primary buffer: keep the
            # registration (and this object, which holds the view) alive.
            logger.error(
                "Remote memory tier %s shut down with transfers running; "
                "leaving the data plane registered",
                self.tier_type,
            )
            _LEAKED.append(self._dp)
            self._dp = None

    def stats(self) -> dict[str, int]:
        out = dict(self._io.counters) if self._io is not None else {}
        if self._lookup_manager is not None:
            out["lookup_timeouts"] = self._lookup_manager.timeouts
        return out
