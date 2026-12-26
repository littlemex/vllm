# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engine-side I/O thread of the remote memory tier.

One thread owns the control socket and the data plane, so neither is ever
entered concurrently. The scheduler hands it jobs through a queue and reads
outcomes from another.

Store:  RESERVE -> WRITE the reserved chunks -> COMMIT the ones written.
Load:   ACQUIRE -> READ the present chunks -> RELEASE.

A job's outcome is reported only after every transfer it started has reached
a terminal state, so the primary chunks it touched are never released while
the data plane may still access them. Every lease is tied to the server
epoch it was granted in; when the epoch changes, nothing of the old epoch is
posted, committed or released. A transfer is posted only while its lease has
time left, and a transfer still running when the server's quarantine for its
lease is half over stops the process: past that point the server may hand
the slot to someone else, and the only safe way to stop a transfer that
cannot be aborted is to end the process that owns it.
"""

from __future__ import annotations

import itertools
import os
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import zmq

from vllm.logger import init_logger
from vllm.v1.kv_offload.tiering.memsrv import protocol
from vllm.v1.kv_offload.tiering.memsrv.server import set_heartbeat
from vllm.v1.kv_offload.tiering.memsrv.dataplane import (
    DONE,
    ERR,
    PROC,
    READ,
    WRITE,
    ClientDataPlane,
)
from vllm.v1.kv_offload.tiering.memsrv.descriptors import Request, build_requests

logger = init_logger(__name__)


@dataclass
class ClientConfig:
    endpoint: str
    namespace: str
    slot_bytes: int
    max_inflight_requests: int = 16
    request_bytes: int = 32 << 20
    max_descriptor_bytes: int = 8 << 20
    lease_s: float = 30.0
    rpc_timeout_s: float = 5.0
    breaker_threshold: int = 3
    breaker_cooldown_s: float = 10.0
    shutdown_timeout_s: float = 30.0
    # Leases are not used for new transfers in their last part.
    lease_margin_s: float = 2.0

    def validate(self) -> None:
        if not self.endpoint.startswith("tcp://"):
            raise ValueError("endpoint must look like tcp://<ip>:<port>")
        for name in ("max_inflight_requests", "request_bytes", "max_descriptor_bytes"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("lease_s", "rpc_timeout_s", "breaker_cooldown_s"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")
        if not 0 <= self.lease_margin_s < self.lease_s:
            raise ValueError("lease_margin_s must be in [0, lease_s)")
        if self.breaker_threshold <= 0:
            raise ValueError("breaker_threshold must be positive")


@dataclass
class JobSpec:
    job_id: int
    is_promotion: bool
    keys: list[bytes]
    chunk_ids: np.ndarray


@dataclass
class JobOutcome:
    job_id: int
    is_promotion: bool
    keys: list[bytes]
    ok: np.ndarray  # bool per key
    # Store jobs: keys now known to be on the server.
    stored: list[bytes]
    transfer_bytes: int
    transfer_time: float
    finished_at: float


@dataclass
class _Job:
    spec: JobSpec
    started: float
    ok: np.ndarray
    stored: list[bytes] = field(default_factory=list)
    parts: int = 0
    nbytes: int = 0


@dataclass
class _Lease:
    """Requests of one reservation or acquisition."""

    job: _Job
    lease_id: int
    epoch: int
    sent_at: float
    lease_s: float
    remaining: int = 0
    written: list[int] = field(default_factory=list)
    # Posted but failed: the data plane may not have quiesced on them.
    unsafe: list[int] = field(default_factory=list)

    @property
    def expires(self) -> float:
        return self.sent_at + self.lease_s


@dataclass
class _Xfer:
    lease: _Lease
    req: Request
    op: str
    handle: Any = None
    poll_errors: int = 0


class IoLoop:
    def __init__(
        self,
        cfg: ClientConfig,
        data_plane: ClientDataPlane,
        *,
        segment_bytes: int,
        name: str = "vllm_memsrv_io",
    ) -> None:
        cfg.validate()
        self.cfg = cfg
        self._dp = data_plane
        self._segment_bytes = segment_bytes
        self.incarnation = os.urandom(16)
        self.results: queue.SimpleQueue[JobOutcome] = queue.SimpleQueue()
        self._inbox: queue.SimpleQueue[JobSpec] = queue.SimpleQueue()
        self._wake_r, self._wake_w = os.pipe()
        os.set_blocking(self._wake_r, False)
        os.set_blocking(self._wake_w, False)
        self._stopping = threading.Event()
        # Read by other threads; plain attribute stores are atomic.
        self.breaker_open_until = 0.0
        self.fatal = False
        self.quiesced = True
        self.counters: dict[str, int] = {
            "rpc_timeouts": 0,
            "send_failures": 0,
            "epoch_resets": 0,
            "xfer_failures": 0,
            "breaker_trips": 0,
            "expired_before_post": 0,
        }

        self._ctx = zmq.Context.instance()
        self._sock: zmq.Socket | None = None
        self._poller = zmq.Poller()
        self._rid = itertools.count(1)
        self._rpcs: dict[int, tuple[float, Callable[[dict | None], None] | None]] = {}
        self._epoch: int | None = None
        self._quarantine_s = 0.0
        self._hello_pending = False
        self._failures = 0
        self._waiting: deque[_Job] = deque()
        self._waiting_since: dict[int, float] = {}
        self._queued: deque[_Xfer] = deque()
        self._inflight: list[_Xfer] = []
        self._jobs: dict[int, _Job] = {}
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------
    # Any thread
    # ------------------------------------------------------------------

    def submit(self, spec: JobSpec) -> None:
        self._inbox.put(spec)
        self._wake()

    def stop(self) -> bool:
        """Stop the thread. Returns False if transfers were still running,
        in which case the data plane and the primary buffer must stay alive."""
        self._stopping.set()
        self._wake()
        self._thread.join()
        os.close(self._wake_r)
        os.close(self._wake_w)
        return self.quiesced

    def breaker_open(self) -> bool:
        return self.fatal or time.monotonic() < self.breaker_open_until

    def _wake(self) -> None:
        try:
            os.write(self._wake_w, b"x")
        except OSError:
            pass

    # ------------------------------------------------------------------
    # I/O thread
    # ------------------------------------------------------------------

    def _open_socket(self) -> None:
        if self._sock is not None:
            self._poller.unregister(self._sock)
            self._sock.close(linger=0)
        sock = self._ctx.socket(zmq.DEALER)
        sock.setsockopt(zmq.LINGER, 0)
        set_heartbeat(sock)
        sock.connect(self.cfg.endpoint)
        self._sock = sock
        self._poller.register(sock, zmq.POLLIN)

    def _run(self) -> None:
        self._open_socket()
        self._poller.register(self._wake_r, zmq.POLLIN)
        stop_deadline = None
        while True:
            if self._stopping.is_set() and stop_deadline is None:
                stop_deadline = time.monotonic() + self.cfg.shutdown_timeout_s
                self._fail_unstarted()
            if stop_deadline is not None and (
                not self._inflight or time.monotonic() > stop_deadline
            ):
                break
            try:
                self._step()
            except Exception:
                logger.exception("memsrv I/O thread hit an error; tier disabled")
                self._go_fatal()
        self.quiesced = not self._inflight
        if self._inflight:
            logger.error(
                "memsrv: %d transfers still running at shutdown; keeping the "
                "data plane registered",
                len(self._inflight),
            )
        busy = {id(x.lease.job) for x in self._inflight}
        for job in list(self._jobs.values()):
            if id(job) not in busy:
                self._finish(job, force=True)
        assert self._sock is not None
        self._sock.close(linger=0)

    def _step(self) -> None:
        timeout = 1 if self._inflight else self._idle_timeout_ms()
        for s, _ in self._poller.poll(timeout):
            if s == self._wake_r:
                try:
                    os.read(self._wake_r, 4096)
                except BlockingIOError:
                    pass
        self._recv_replies()
        self._accept_jobs()
        self._expire_rpcs()
        self._maybe_hello()
        self._post_queued()
        self._poll_inflight()

    def _idle_timeout_ms(self) -> int:
        if not self._rpcs:
            return 100
        nearest = min(d for d, _ in self._rpcs.values())
        return max(1, min(100, int((nearest - time.monotonic()) * 1000) + 1))

    def _go_fatal(self) -> None:
        """Stop serving: fail everything that holds no running transfer and
        keep polling the ones that do until they end."""
        self.fatal = True
        self._epoch = None
        rpcs, self._rpcs = self._rpcs, {}
        for _, cb in rpcs.values():
            if cb is not None:
                try:
                    cb(None)
                except Exception:
                    logger.exception("memsrv callback failed while disabling")
        self._fail_unstarted()
        busy = {id(x.lease.job) for x in self._inflight}
        for job in list(self._jobs.values()):
            if id(job) not in busy:
                self._finish(job, force=True)

    # --- control channel ----------------------------------------------

    def _send(
        self, msg: dict[str, Any], cb: Callable[[dict | None], None] | None
    ) -> None:
        assert self._sock is not None
        rid = next(self._rid)
        msg["rid"] = rid
        msg["inc"] = self.incarnation
        if self._epoch is not None:
            msg["epoch"] = self._epoch
        try:
            self._sock.send(protocol.encode(msg), zmq.NOBLOCK)
        except zmq.Again:
            # The send queue is full (server unreachable): fail at once.
            self.counters["send_failures"] += 1
            self._failures += 1
            if cb is not None:
                cb(None)
            return
        self._rpcs[rid] = (time.monotonic() + self.cfg.rpc_timeout_s, cb)

    def _recv_replies(self) -> None:
        assert self._sock is not None
        while True:
            try:
                data = self._sock.recv(zmq.NOBLOCK)
            except zmq.Again:
                return
            try:
                reply = protocol.decode(data)
            except Exception:
                logger.warning("memsrv: undecodable reply dropped")
                continue
            entry = self._rpcs.pop(reply.get("rid"), None)
            if entry is None:
                self._cleanup_late(reply)
                continue
            self._failures = 0
            if not reply.get("ok") and reply.get("err") == protocol.ERR_EPOCH:
                self._reset_epoch()
            cb = entry[1]
            if cb is not None:
                cb(reply)

    def _cleanup_late(self, reply: dict) -> None:
        """A reply that arrived after its timeout: hand back what it holds.
        Nothing was transferred into it, so it can be freed at once."""
        if not reply.get("ok") or self._epoch is None:
            return
        if "res" in reply and protocol.RESERVED in reply.get("status", ()):
            self._send({"op": protocol.COMMIT, "res": reply["res"], "keys": []}, None)
        elif "acq" in reply and any(loc is not None for loc in reply.get("loc", ())):
            self._send({"op": protocol.RELEASE, "acq": reply["acq"]}, None)

    def _expire_rpcs(self) -> None:
        now = time.monotonic()
        expired = [rid for rid, (d, _) in self._rpcs.items() if d <= now]
        for rid in expired:
            _, cb = self._rpcs.pop(rid)
            self.counters["rpc_timeouts"] += 1
            self._failures += 1
            if cb is not None:
                cb(None)
        if self._failures >= self.cfg.breaker_threshold:
            self._trip_breaker()

    def _trip_breaker(self) -> None:
        self._failures = 0
        self.counters["breaker_trips"] += 1
        self.breaker_open_until = time.monotonic() + self.cfg.breaker_cooldown_s
        logger.warning(
            "memsrv %s unreachable; failing fast for %.0fs",
            self.cfg.endpoint,
            self.cfg.breaker_cooldown_s,
        )
        self._reset_epoch()
        # A fresh socket drops the requests queued for the dead server.
        rpcs, self._rpcs = self._rpcs, {}
        self._open_socket()
        for _, cb in rpcs.values():
            if cb is not None:
                cb(None)
        while self._waiting:
            self._finish(self._waiting.popleft())

    def _reset_epoch(self) -> None:
        if self._epoch is not None:
            self.counters["epoch_resets"] += 1
        self._epoch = None
        # Nothing granted by the old epoch may be posted any more.
        while self._queued:
            self._xfer_done(self._queued.popleft(), ok=False, posted=False)

    def _maybe_hello(self) -> None:
        if (
            self._epoch is not None
            or self._hello_pending
            or not self._waiting
            or self._inflight
            or self._queued
            or self._stopping.is_set()
            or self.fatal
        ):
            return
        if self.breaker_open():
            while self._waiting:
                self._finish(self._waiting.popleft())
            return
        self._hello_pending = True
        self._send(
            {
                "op": protocol.HELLO,
                "ns": self.cfg.namespace,
                "slot_bytes": self.cfg.slot_bytes,
                "dp": self._dp.kind,
                "info": self._dp.hello_info(),
            },
            self._on_hello,
        )

    def _refuse_hello(self, why: str) -> None:
        logger.error("memsrv HELLO failed: %s", why)
        self.breaker_open_until = time.monotonic() + self.cfg.breaker_cooldown_s
        while self._waiting:
            self._finish(self._waiting.popleft())

    def _on_hello(self, reply: dict | None) -> None:
        self._hello_pending = False
        if reply is None:
            while self._waiting:
                self._finish(self._waiting.popleft())
            return
        if not reply.get("ok"):
            self._refuse_hello(str(reply.get("msg")))
            return
        if self._inflight or self._queued:
            # Should not happen (HELLO waits for them); never rebind under
            # running transfers.
            self._refuse_hello("transfers still running")
            return
        lease_cap = float(reply.get("max_lease_s", self.cfg.lease_s))
        quarantine_s = float(reply.get("quarantine_s", 0.0))
        lease_s = min(self.cfg.lease_s, lease_cap)
        if quarantine_s < 2 * lease_s:
            self._refuse_hello(
                f"server quarantine {quarantine_s}s is shorter than twice the "
                f"lease {lease_s}s; a slow transfer could outlive it"
            )
            return
        if lease_s < self.cfg.lease_s:
            logger.warning(
                "memsrv caps leases at %.0fs; using it instead of %.0fs",
                lease_s,
                self.cfg.lease_s,
            )
        if lease_s <= self.cfg.lease_margin_s:
            self._refuse_hello("lease cap is below the lease margin")
            return
        self.cfg.lease_s = lease_s
        self._quarantine_s = quarantine_s
        try:
            self._dp.connect(reply["info"])
        except Exception as exc:
            self._refuse_hello(f"data plane connect failed: {exc!r}")
            return
        self._epoch = reply["epoch"]
        logger.info("memsrv connected to %s", self.cfg.endpoint)
        while self._waiting:
            self._start(self._waiting.popleft())

    # --- jobs ---------------------------------------------------------

    def _accept_jobs(self) -> None:
        now = time.monotonic()
        while True:
            try:
                spec = self._inbox.get_nowait()
            except queue.Empty:
                break
            job = _Job(spec, started=now, ok=np.zeros(len(spec.keys), dtype=bool))
            self._jobs[spec.job_id] = job
            if self._stopping.is_set() or self.breaker_open() or not spec.keys:
                self._finish(job)
            elif self._epoch is None:
                self._waiting.append(job)
                self._waiting_since[spec.job_id] = now
            else:
                self._start(job)
        # Jobs that waited too long for a connection.
        while (
            self._waiting
            and now - self._waiting_since[self._waiting[0].spec.job_id]
            > self.cfg.rpc_timeout_s
        ):
            self._finish(self._waiting.popleft())

    def _start(self, job: _Job) -> None:
        keys = job.spec.keys
        step = protocol.MAX_KEYS_PER_MESSAGE
        op = protocol.ACQUIRE if job.spec.is_promotion else protocol.RESERVE
        epoch = self._epoch
        assert epoch is not None
        for b0 in range(0, len(keys), step):
            idx = np.arange(b0, min(b0 + step, len(keys)))
            job.parts += 1
            sent_at = time.monotonic()
            lease_s = self.cfg.lease_s
            self._send(
                {"op": op, "keys": keys[b0 : b0 + step], "lease_s": lease_s},
                lambda reply, job=job, idx=idx, sent_at=sent_at, lease_s=lease_s: (
                    self._on_lease(job, idx, epoch, sent_at, lease_s, reply)
                ),
            )

    def _on_lease(
        self,
        job: _Job,
        idx: np.ndarray,
        epoch: int,
        sent_at: float,
        lease_s: float,
        reply: dict | None,
    ) -> None:
        job.parts -= 1
        if reply is None or not reply.get("ok") or epoch != self._epoch:
            self._maybe_finish(job)
            return
        loads = job.spec.is_promotion
        locs = reply["loc"]
        if not isinstance(locs, list) or len(locs) != len(idx):
            raise RuntimeError("memsrv reply has the wrong number of locations")
        if loads:
            lease_id = reply["acq"]
            hit = np.array([loc is not None for loc in locs], dtype=bool)
        else:
            lease_id = reply["res"]
            status = np.asarray(reply["status"], dtype=np.int64)
            if len(status) != len(idx):
                raise RuntimeError("memsrv reply has the wrong number of statuses")
            keys = job.spec.keys
            for i in idx[status == protocol.PRESENT]:
                job.ok[i] = True
                job.stored.append(keys[i])
            # Another writer holds these; nothing to do and nothing failed.
            job.ok[idx[status == protocol.PENDING]] = True
            hit = status == protocol.RESERVED
        moving = idx[hit]
        if len(moving) == 0:
            self._maybe_finish(job)
            return
        loc = np.asarray([locs[i] for i in np.flatnonzero(hit)], dtype=np.int64)
        slot = self.cfg.slot_bytes
        lease = _Lease(job, lease_id, epoch, sent_at, lease_s)
        requests = build_requests(
            moving,
            job.spec.chunk_ids[moving].astype(np.int64) * slot,
            loc[:, 0],
            loc[:, 1],
            slot,
            segment_bytes=self._segment_bytes,
            max_descriptor_bytes=self.cfg.max_descriptor_bytes,
            request_bytes=self.cfg.request_bytes,
        )
        op = READ if loads else WRITE
        lease.remaining = len(requests)
        job.parts += 1  # held by the lease until its closing message
        for req in requests:
            self._queued.append(_Xfer(lease, req, op))

    def _post_queued(self) -> None:
        while self._queued and len(self._inflight) < self.cfg.max_inflight_requests:
            x = self._queued.popleft()
            lease = x.lease
            if (
                lease.epoch != self._epoch
                or time.monotonic() >= lease.expires - self.cfg.lease_margin_s
            ):
                self.counters["expired_before_post"] += 1
                self._xfer_done(x, ok=False, posted=False)
                continue
            r = x.req
            try:
                x.handle = self._dp.post(x.op, r.local_off, r.slab, r.remote_off, r.length)
            except Exception as exc:
                # post() raises only when nothing was handed to the hardware.
                logger.warning("memsrv %s post failed: %s", x.op, exc)
                self.counters["xfer_failures"] += 1
                self._xfer_done(x, ok=False, posted=False)
                continue
            self._inflight.append(x)

    def _poll_inflight(self) -> None:
        still = []
        now = time.monotonic()
        for x in self._inflight:
            try:
                state = self._dp.poll(x.handle)
            except Exception as exc:
                # Unknown, not terminal: keep it and look again.
                x.poll_errors += 1
                if x.poll_errors in (1, 100, 10000):
                    logger.warning("memsrv poll failed (%d times): %s", x.poll_errors, exc)
                state = PROC
            if state == PROC:
                self._check_stuck(x, now)
                still.append(x)
                continue
            try:
                self._dp.release(x.handle)
            except Exception as exc:
                # Keep it: the transfer may still touch primary memory.
                logger.warning("memsrv release failed: %s", exc)
                self._check_stuck(x, now)
                still.append(x)
                continue
            ok = state == DONE
            if not ok:
                assert state == ERR or state not in (PROC, DONE)
                self.counters["xfer_failures"] += 1
            self._xfer_done(x, ok=ok, posted=True)
        self._inflight = still

    def _check_stuck(self, x: _Xfer, now: float) -> None:
        limit = x.lease.expires + self._quarantine_s / 2
        if now < limit:
            return
        logger.critical(
            "memsrv %s transfer still running %.0fs after its lease ended; the "
            "server may reuse the slot soon. Stopping the process so the "
            "transfer cannot write into memory it no longer owns.",
            x.op,
            now - x.lease.expires,
        )
        os.abort()

    def _xfer_done(self, x: _Xfer, *, ok: bool, posted: bool) -> None:
        lease = x.lease
        job = lease.job
        if ok and x.op == READ and time.monotonic() > lease.expires:
            # Read finished after its lease: the server may have moved on.
            ok = False
        if ok:
            job.nbytes += x.req.nbytes
            if x.op == READ:
                job.ok[x.req.key_idx] = True
            else:
                lease.written.extend(x.req.key_idx.tolist())
        elif posted and x.op == WRITE:
            lease.unsafe.extend(x.req.key_idx.tolist())
        lease.remaining -= 1
        if lease.remaining == 0:
            self._close_lease(lease)

    def _close_lease(self, lease: _Lease) -> None:
        job = lease.job
        if lease.epoch != self._epoch or self.fatal:
            # The server that granted it is gone, or we are shutting the
            # tier off: let the lease expire into quarantine on its side.
            job.parts -= 1
            self._maybe_finish(job)
            return
        if job.spec.is_promotion:
            self._send({"op": protocol.RELEASE, "acq": lease.lease_id}, None)
            job.parts -= 1
            self._maybe_finish(job)
            return
        keys = job.spec.keys
        written_idx = list(lease.written)
        written = [keys[i] for i in written_idx]
        unsafe = [keys[i] for i in lease.unsafe]

        def on_commit(reply: dict | None) -> None:
            job.parts -= 1
            if reply is not None and reply.get("ok"):
                job.ok[written_idx] = True
                job.stored.extend(written)
            self._maybe_finish(job)

        self._send(
            {
                "op": protocol.COMMIT,
                "res": lease.lease_id,
                "keys": written,
                "unsafe": unsafe,
            },
            on_commit,
        )

    def _maybe_finish(self, job: _Job) -> None:
        if job.parts == 0:
            self._finish(job)

    def _finish(self, job: _Job, force: bool = False) -> None:
        if self._jobs.pop(job.spec.job_id, None) is None:
            return
        self._waiting_since.pop(job.spec.job_id, None)
        now = time.monotonic()
        if force:
            job.ok[:] = False
        self.results.put(
            JobOutcome(
                job_id=job.spec.job_id,
                is_promotion=job.spec.is_promotion,
                keys=job.spec.keys,
                ok=job.ok,
                stored=job.stored if not force else [],
                transfer_bytes=job.nbytes,
                transfer_time=now - job.started,
                finished_at=now,
            )
        )

    def _fail_unstarted(self) -> None:
        while True:
            try:
                spec = self._inbox.get_nowait()
            except queue.Empty:
                break
            job = _Job(spec, started=time.monotonic(), ok=np.zeros(len(spec.keys), bool))
            self._jobs[spec.job_id] = job
            self._finish(job)
        while self._waiting:
            self._finish(self._waiting.popleft())
        while self._queued:
            self._xfer_done(self._queued.popleft(), ok=False, posted=False)
