# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parallel probing, deadline and bound of AsyncLookupManager."""

import threading
import time
from collections.abc import Iterable

import pytest

from vllm.v1.kv_offload.async_lookup import (
    AsyncLookupManager,
    LookupConfig,
    LookupPhase,
)
from vllm.v1.kv_offload.base import OffloadKey, ReqContext, make_offload_key


def _key(i: int) -> OffloadKey:
    return make_offload_key(str(i).encode(), 0)


def _ctx(req_id: str) -> ReqContext:
    return ReqContext(req_id=req_id)


class _Probe(AsyncLookupManager):
    """In-memory tier whose probe takes `delay_s` per key and records order
    and concurrency."""

    def __init__(self, existing=(), delay_s=0.0, **cfg):
        self.existing = set(existing)
        self.delay_s = delay_s
        self.calls: list[tuple[str, int]] = []
        self.active = 0
        self.max_active = 0
        self.gate: threading.Event | None = None
        self.raise_for: set[str] = set()
        self._mu = threading.Lock()
        super().__init__(tier_type="test", config=LookupConfig(**cfg))

    def batch_lookup(
        self, keys: list[OffloadKey], req_context: ReqContext
    ) -> Iterable[bool]:
        with self._mu:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.calls.append((req_context.req_id, len(keys)))
        try:
            if self.gate is not None:
                assert self.gate.wait(timeout=10)
            if req_context.req_id in self.raise_for:
                raise OSError("probe failed")
            time.sleep(self.delay_s * len(keys))
            return [k in self.existing for k in keys]
        finally:
            with self._mu:
                self.active -= 1


def _resolve(mgr, keys, ctx, timeout=10.0):
    """Flush and poll until every key resolves; returns the verdicts."""
    deadline = time.monotonic() + timeout
    mgr.flush()
    while True:
        results = [mgr.lookup(k, ctx) for k in keys]
        if all(r is not None for r in results):
            return results
        assert time.monotonic() < deadline, "lookups did not resolve"
        time.sleep(0.005)
        mgr.flush()


def test_defaults_are_the_original_single_worker_behaviour(monkeypatch):
    from vllm.v1.kv_offload import async_lookup

    logged: list[str] = []
    monkeypatch.setattr(
        async_lookup.logger, "info", lambda fmt, *args: logged.append(fmt % args)
    )
    mgr = _Probe(existing={_key(1)})
    try:
        assert len(mgr._threads) == 1
        assert mgr._thread.name == "vllm_offloading_lookup_test"
        keys = [_key(1), _key(2)]
        assert [mgr.lookup(k, _ctx("r")) for k in keys] == [None, None]
        assert _resolve(mgr, keys, _ctx("r")) == [True, False]
        assert mgr.calls == [("r", 2)]  # one job for the request
        mgr._last_stats_log -= 3600
        mgr.flush()
        assert logged == []  # no statistics line by default
    finally:
        mgr.shutdown()


def test_defaults_keep_an_orphaned_probe_for_the_next_asker():
    mgr = _Probe(existing={_key(2)})
    mgr.gate = threading.Event()
    try:
        mgr.lookup(_key(1), _ctx("first"))
        mgr.lookup(_key(2), _ctx("gone"))
        mgr.flush()  # the worker blocks on "first"; "gone" stays queued
        mgr.cleanup("gone")
        assert mgr.lookup(_key(2), _ctx("retry")) is None
        mgr.gate.set()
        assert _resolve(mgr, [_key(2)], _ctx("retry")) == [True]
        # Probed once, by the queued job of "gone".
        assert [c for c in mgr.calls if c[0] != "first"] == [("gone", 1)]
    finally:
        mgr.gate.set()
        mgr.shutdown()


def _shared_job(mgr):
    """Queue job J = [1, 2] of r1 behind a blocked job; r2 also waits on 2."""
    mgr.gate = threading.Event()
    mgr.lookup(_key(0), _ctx("blocker"))
    mgr.lookup(_key(1), _ctx("r1"))
    mgr.lookup(_key(2), _ctx("r1"))
    mgr.lookup(_key(2), _ctx("r2"))
    mgr.flush()


def test_reasking_an_orphaned_key_keeps_its_job_live():
    mgr = _Probe(existing={_key(2)}, workers=1, cancel_unwanted=True)
    try:
        _shared_job(mgr)
        mgr.cleanup("r1")  # 1 orphaned
        mgr.lookup(_key(1), _ctx("r3"))  # wanted again
        mgr.cleanup("r3")  # orphaned again; 2 is still wanted by r2
        mgr.gate.set()
        assert _resolve(mgr, [_key(2)], _ctx("r2")) == [True]
        assert [c for c in mgr.calls if c[0] != "blocker"] == [("r1", 2)]
        assert mgr._stats.cancelled_jobs == 0
    finally:
        mgr.gate.set()
        mgr.shutdown()


def test_store_of_an_orphaned_key_keeps_its_job_live():
    mgr = _Probe(existing={_key(2)}, workers=1, cancel_unwanted=True)
    try:
        _shared_job(mgr)
        mgr.cleanup("r1")  # 1 orphaned
        mgr.mark_present([_key(1)])
        mgr.gate.set()
        assert _resolve(mgr, [_key(2)], _ctx("r2")) == [True]
        assert [c for c in mgr.calls if c[0] != "blocker"] == [("r1", 2)]
        assert mgr._stats.cancelled_jobs == 0
    finally:
        mgr.gate.set()
        mgr.shutdown()


def test_deadline_counts_time_waiting_not_time_since_first_lookup():
    mgr = _Probe(existing={_key(1), _key(2)}, deadline_s=0.2)
    try:
        mgr.lookup(_key(1), _ctx("r"))
        assert _resolve(mgr, [_key(1)], _ctx("r")) == [True]
        time.sleep(0.3)  # e.g. waiting for capacity, nothing unresolved
        assert mgr.lookup(_key(2), _ctx("r")) is None  # a fresh wait
        assert _resolve(mgr, [_key(2)], _ctx("r")) == [True]
        assert mgr._stats.expired_keys == 0
    finally:
        mgr.shutdown()


def test_deadline_covers_the_sum_of_separate_waits():
    mgr = _Probe(existing={_key(i) for i in range(3)}, deadline_s=0.3)
    try:
        mgr.lookup(_key(0), _ctx("r"))
        assert _resolve(mgr, [_key(0)], _ctx("r")) == [True]
        time.sleep(0.35)  # nothing unresolved: not waiting, not counted
        mgr.gate = threading.Event()
        assert mgr.lookup(_key(1), _ctx("r")) is None
        mgr.flush()
        time.sleep(0.2)  # waiting: counted
        assert mgr.lookup(_key(1), _ctx("r")) is None
        mgr.gate.set()
        assert _resolve(mgr, [_key(1)], _ctx("r")) == [True]
        mgr.gate = threading.Event()
        assert mgr.lookup(_key(2), _ctx("r")) is None  # a later round
        mgr.flush()
        time.sleep(0.15)
        # 0.2 s + 0.15 s of waiting > 0.3 s, though this round took 0.15 s.
        assert mgr.lookup(_key(2), _ctx("r")) is False
    finally:
        if mgr.gate is not None:
            mgr.gate.set()
        mgr.shutdown()


def test_expired_request_stops_waiting_and_its_probe_is_skipped():
    mgr = _Probe(workers=1, chunk_keys=1, deadline_s=0.1, cancel_unwanted=True)
    mgr.gate = threading.Event()
    try:
        mgr.lookup(_key(0), _ctx("blocker"))
        mgr.lookup(_key(1), _ctx("r"))
        mgr.flush()
        time.sleep(0.15)
        assert mgr.lookup(_key(1), _ctx("r")) is False
        assert mgr.lookup(_key(1), _ctx("r")) is False  # stays absent for r
        assert mgr._stats.expired_keys == 1  # once per key and request
        assert "r" not in mgr._lookup_state[_key(1)].request_ids
        mgr.gate.set()
        deadline = time.monotonic() + 5
        while _key(1) in mgr._lookup_state:
            assert time.monotonic() < deadline
            mgr.flush()
            time.sleep(0.005)
        assert ("r", 1) not in mgr.calls
        mgr.cleanup("r")
        mgr.cleanup("blocker")
        assert mgr.stats == {"unresolved": 0, "inflight_keys": 0}
        assert mgr._req_started == {} and mgr._req_unresolved == {}
    finally:
        mgr.gate.set()
        mgr.shutdown()


def test_shed_key_stays_absent_for_that_request():
    mgr = _Probe(existing={_key(1), _key(2)}, max_pending_keys=1)
    try:
        assert mgr.lookup(_key(1), _ctx("r")) is None
        assert mgr.lookup(_key(2), _ctx("r")) is False  # shed
        assert _resolve(mgr, [_key(1)], _ctx("r")) == [True]
        assert mgr.lookup(_key(2), _ctx("r")) is False  # still, for r
        assert _key(2) not in mgr._lookup_state
        assert mgr.lookup(_key(2), _ctx("other")) is None  # others may probe
    finally:
        mgr.shutdown()


def test_parallel_workers_are_faster_and_bounded():
    keys = [_key(i) for i in range(64)]

    def run(**cfg):
        mgr = _Probe(existing=set(keys[::2]), delay_s=0.01, **cfg)
        try:
            for k in keys:
                mgr.lookup(k, _ctx("r"))
            start = time.monotonic()
            got = _resolve(mgr, keys, _ctx("r"))
            return time.monotonic() - start, got, mgr.max_active
        finally:
            mgr.shutdown()

    serial_s, serial, serial_active = run()
    parallel_s, parallel, max_active = run(workers=8, chunk_keys=8)
    assert parallel == serial == [i % 2 == 0 for i in range(64)]
    assert serial_active == 1
    assert 1 < max_active <= 8
    assert parallel_s * 2 < serial_s


def test_jobs_interleave_across_requests():
    mgr = _Probe(workers=1, chunk_keys=8)
    mgr.gate = threading.Event()
    try:
        for i in range(32):
            mgr.lookup(_key(i), _ctx("long"))
        mgr.lookup(_key(100), _ctx("short"))
        mgr.flush()
        mgr.gate.set()
        _resolve(mgr, [_key(100)], _ctx("short"))
        _resolve(mgr, [_key(i) for i in range(32)], _ctx("long"))
        # The short request runs right after the long one's first job.
        assert mgr.calls[:2] == [("long", 8), ("short", 1)]
    finally:
        mgr.gate.set()
        mgr.shutdown()


def test_deadline_is_per_request_and_the_key_stays_pending_for_others():
    mgr = _Probe(existing={_key(1)}, deadline_s=0.3)
    mgr.gate = threading.Event()
    try:
        assert mgr.lookup(_key(1), _ctx("a")) is None
        mgr.flush()  # probe blocked
        time.sleep(0.35)
        assert mgr.lookup(_key(1), _ctx("a")) is False  # a gave up
        assert mgr.lookup(_key(1), _ctx("b")) is None  # b only started
        assert mgr._lookup_state[_key(1)].phase is LookupPhase.IN_FLIGHT
        mgr.gate.set()
        assert _resolve(mgr, [_key(1)], _ctx("b")) == [True]
        assert mgr._stats.expired_keys >= 1
    finally:
        mgr.gate.set()
        mgr.shutdown()


def test_unresolved_bound_sheds_new_keys():
    mgr = _Probe(max_pending_keys=2)
    mgr.gate = threading.Event()
    try:
        assert mgr.lookup(_key(1), _ctx("r")) is None
        assert mgr.lookup(_key(2), _ctx("r")) is None
        assert mgr.lookup(_key(3), _ctx("r")) is False  # not probed
        assert _key(3) not in mgr._lookup_state
        assert mgr._stats.shed_keys == 1
        mgr.gate.set()
        _resolve(mgr, [_key(1), _key(2)], _ctx("r"))
        assert mgr.stats["unresolved"] == 0
        assert mgr.lookup(_key(3), _ctx("r")) is False  # stays shed for r
        assert mgr.lookup(_key(3), _ctx("r2")) is None  # room again
    finally:
        mgr.gate.set()
        mgr.shutdown()


def test_job_nobody_waits_for_is_not_probed():
    mgr = _Probe(workers=1, chunk_keys=1, cancel_unwanted=True)
    mgr.gate = threading.Event()
    try:
        mgr.lookup(_key(1), _ctx("first"))
        mgr.lookup(_key(2), _ctx("gone"))
        mgr.flush()  # worker blocks on "first"
        mgr.cleanup("gone")
        mgr.gate.set()
        _resolve(mgr, [_key(1)], _ctx("first"))
        deadline = time.monotonic() + 5
        while _key(2) in mgr._lookup_state:
            assert time.monotonic() < deadline
            mgr.flush()
            time.sleep(0.005)
        assert ("gone", 1) not in mgr.calls
        assert mgr._stats.cancelled_jobs == 1
        assert mgr.stats == {"unresolved": 0, "inflight_keys": 0}
    finally:
        mgr.gate.set()
        mgr.shutdown()


def test_cancelled_key_asked_again_is_probed_again():
    mgr = _Probe(existing={_key(2)}, workers=1, chunk_keys=1, cancel_unwanted=True)
    mgr.gate = threading.Event()
    try:
        mgr.lookup(_key(1), _ctx("first"))
        mgr.lookup(_key(2), _ctx("gone"))
        mgr.flush()
        mgr.cleanup("gone")  # job of key 2 cancelled
        assert mgr.lookup(_key(2), _ctx("again")) is None
        mgr.gate.set()
        assert _resolve(mgr, [_key(2)], _ctx("again")) == [True]
    finally:
        mgr.gate.set()
        mgr.shutdown()


def test_failing_probe_resolves_absent_and_others_continue():
    mgr = _Probe(existing={_key(1), _key(2)}, workers=2, chunk_keys=1)
    mgr.raise_for = {"bad"}
    try:
        mgr.lookup(_key(1), _ctx("bad"))
        mgr.lookup(_key(2), _ctx("good"))
        assert _resolve(mgr, [_key(2)], _ctx("good")) == [True]
        assert _resolve(mgr, [_key(1)], _ctx("bad")) == [False]
        assert mgr._stats.errors == 1
    finally:
        mgr.shutdown()


def test_store_during_a_probe_keeps_the_key_present():
    mgr = _Probe(workers=4, chunk_keys=1)  # the probe will say absent
    mgr.gate = threading.Event()
    try:
        assert mgr.lookup(_key(1), _ctx("r")) is None
        mgr.flush()
        mgr.mark_present([_key(1)])
        mgr.gate.set()
        time.sleep(0.05)
        mgr.flush()
        assert mgr.lookup(_key(1), _ctx("r")) is True
        assert mgr.stats["unresolved"] == 0
    finally:
        mgr.gate.set()
        mgr.shutdown()


def test_stats_line_is_logged_at_most_once_per_interval(monkeypatch):
    from vllm.v1.kv_offload import async_lookup

    lines: list[str] = []
    monkeypatch.setattr(
        async_lookup.logger, "info", lambda fmt, *args: lines.append(fmt % args)
    )
    mgr = _Probe(existing={_key(1)}, workers=2, stats_log_interval_s=0.2)
    try:
        mgr.lookup(_key(1), _ctx("r"))
        _resolve(mgr, [_key(1)], _ctx("r"))
        lines.clear()
        time.sleep(0.25)
        mgr.flush()
        mgr.flush()
        stats = [line for line in lines if "Lookup stats" in line]
        assert len(stats) == 1
        assert "jobs=1 keys=1 hits=1" in stats[0] and "workers=2" in stats[0]
    finally:
        mgr.shutdown()


def test_shutdown_stops_every_worker():
    mgr = _Probe(workers=3)
    mgr.shutdown()
    assert not any(t.is_alive() for t in mgr._threads)


@pytest.mark.parametrize(
    "cfg",
    [
        {"workers": 0},
        {"chunk_keys": -1},
        {"max_pending_keys": -1},
        {"deadline_s": 0},
        {"stats_log_interval_s": -1},
    ],
)
def test_config_validation(cfg):
    with pytest.raises(ValueError):
        LookupConfig(**cfg)


def test_fs_lookup_checks_files_with_parallel_workers(tmp_path):
    from vllm.v1.kv_offload.fs.lookup import FsAsyncLookupManager

    class _Mapper:
        def get_file_name(self, key):
            return str(tmp_path / key.hex())

    keys = [_key(i) for i in range(20)]
    for k in keys[:10]:
        (tmp_path / k.hex()).write_bytes(b"x")
    mgr = FsAsyncLookupManager(
        _Mapper(), "fs-test", config=LookupConfig(workers=4, chunk_keys=3)
    )
    try:
        for k in keys:
            mgr.lookup(k, _ctx("r"))
        assert _resolve(mgr, keys, _ctx("r")) == [True] * 10 + [False] * 10
    finally:
        mgr.shutdown()
