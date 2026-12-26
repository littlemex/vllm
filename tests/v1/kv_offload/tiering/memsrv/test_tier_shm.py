# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RemoteMemoryTierManager against a real memory server process, with the
shared-memory data plane standing in for NIXL."""

import threading
import time

import torch

from tests.v1.kv_offload.tiering.conftest import (
    make_gqa_offloading_spec,
    run_eviction_and_cross_tp_restart_promotion,
)
from tests.v1.kv_offload.tiering.memsrv.conftest import (
    CHUNK,
    CTX,
    ServerProc,
    fill,
    key,
    load_job,
    lookup_all,
    make_tier,
    primary,
    store_job,
    wait_results,
)
from vllm.v1.kv_offload.base import LookupResult
from vllm.v1.kv_offload.tiering.base import ParentContext
from vllm.v1.kv_offload.tiering.memsrv import protocol
from vllm.v1.kv_offload.tiering.memsrv.manager import RemoteMemoryTierManager

HIT, MISS = LookupResult.HIT, LookupResult.MISS


def test_store_then_load_on_another_engine_moves_exact_bytes(server):
    srv = server()
    ta, va = primary(8)
    tb, vb = primary(8)
    fill(ta, range(4), seed=1)
    a = make_tier(srv.endpoint, va)
    b = make_tier(srv.endpoint, vb)
    try:
        keys = [key(i) for i in range(1, 5)]
        a.submit_store(store_job(1, keys, [3, 0, 2, 1]))
        assert wait_results(a, 1)[1].success
        assert lookup_all(b, keys + [key(9)]) == [HIT] * 4 + [MISS]
        b.submit_load(load_job(2, keys, [5, 6, 7, 4]))
        r = wait_results(b, 1)[2]
        assert r.success and r.successful_keys is None
        assert r.transfer_bytes == 4 * CHUNK
        assert torch.equal(tb[[5, 6, 7, 4]], ta[[3, 0, 2, 1]])
    finally:
        a.shutdown()
        b.shutdown()


def test_many_small_requests_and_present_keys(server):
    srv = server(num_slabs=2)
    t, v = primary(16)
    fill(t, range(12), seed=2)
    tier = make_tier(
        srv.endpoint, v, request_bytes=CHUNK, max_descriptor_bytes=CHUNK,
        max_inflight_requests=2,
    )
    try:
        keys = [key(i) for i in range(12)]
        tier.submit_store(store_job(1, keys, list(range(12))))
        assert wait_results(tier, 1)[1].success
        # Second store: every key is already present, nothing is written.
        tier.submit_store(store_job(2, keys, list(range(12))))
        r = wait_results(tier, 1)[2]
        assert r.success and r.transfer_bytes == 0
        expected = t[:12].clone()
        t.zero_()
        tier.submit_load(load_job(3, keys[::-1], list(range(11, -1, -1))))
        assert wait_results(tier, 1)[3].success
        assert torch.equal(t[:12], expected)
    finally:
        tier.shutdown()


def test_partial_load_failure_reports_loaded_keys_and_marks_the_rest_missing(server):
    srv = server()
    t, v = primary(16)
    fill(t, range(6), seed=3)
    writer = make_tier(srv.endpoint, v)
    t2, v2 = primary(16)
    reader = make_tier(
        srv.endpoint, v2, request_bytes=CHUNK, max_descriptor_bytes=CHUNK,
        data_plane_options={"inject_fail_every": 2},
    )
    try:
        keys = [key(i) for i in range(6)]
        writer.submit_store(store_job(1, keys, list(range(6))))
        assert wait_results(writer, 1)[1].success
        assert lookup_all(reader, keys) == [HIT] * 6
        reader.submit_load(load_job(2, keys, list(range(6))))
        r = wait_results(reader, 1)[2]
        assert not r.success
        good = set(r.successful_keys)
        assert 0 < len(good) < 6
        for i, k in enumerate(keys):
            if k in good:
                assert torch.equal(t2[i], t[i])
        assert [reader.lookup(k, CTX) for k in keys] == [
            HIT if k in good else MISS for k in keys
        ]
    finally:
        writer.shutdown()
        reader.shutdown()


def test_out_of_order_completion_keeps_bytes_right(server):
    srv = server(num_slabs=2)
    t, v = primary(16)
    fill(t, range(16), seed=4)
    tier = make_tier(
        srv.endpoint, v, request_bytes=2 * CHUNK, max_inflight_requests=8,
        data_plane_options={"inject_delay_s": 0.02, "inject_reverse": True,
                            "threads": 8},
    )
    try:
        keys = [key(i) for i in range(16)]
        tier.submit_store(store_job(1, keys, list(range(16))))
        assert wait_results(tier, 1)[1].success
        expected = t.clone()
        t.zero_()
        tier.submit_load(load_job(2, keys, list(range(16))))
        assert wait_results(tier, 1)[2].success
        assert torch.equal(t, expected)
    finally:
        tier.shutdown()


def test_server_evicts_to_its_capacity(server):
    srv = server(slab_bytes=8 * CHUNK, num_slabs=2)  # room for 16 chunks
    t, v = primary(4)
    tier = make_tier(srv.endpoint, v)
    try:
        for j in range(10):
            keys = [key(100 + 4 * j + i) for i in range(4)]
            tier.submit_store(store_job(j, keys, [0, 1, 2, 3]))
            assert wait_results(tier, 1)[j].success
            time.sleep(0.03)  # let the server loop run eviction slices
        stats = srv.rpc({"op": protocol.STATS})["stats"]
        assert stats["used_bytes"] <= 16 * CHUNK
        assert stats["evicted_keys"] >= 24
        fresh = make_tier(srv.endpoint, primary(4)[1])
        try:
            assert lookup_all(fresh, [key(100), key(139)]) == [MISS, HIT]
        finally:
            fresh.shutdown()
    finally:
        tier.shutdown()


def test_expired_reservation_is_not_committed(server):
    srv = server(extra=["--max-lease-s", "0.3", "--quarantine-s", "2.0"])
    t, v = primary(4)
    slow = make_tier(
        srv.endpoint, v, lease_margin_s=0.05,
        data_plane_options={"inject_delay_s": 0.6},
    )
    try:
        slow.submit_store(store_job(1, [key(1)], [0]))
        assert not wait_results(slow, 1)[1].success
        fresh = make_tier(srv.endpoint, primary(4)[1])
        try:
            assert lookup_all(fresh, [key(1)]) == [MISS]
        finally:
            fresh.shutdown()
        stats = srv.rpc({"op": protocol.STATS})["stats"]
        assert stats["expired_reservations"] == 1
    finally:
        slow.shutdown()


def test_requests_queued_past_their_lease_are_not_posted(server):
    srv = server(extra=["--max-lease-s", "0.6", "--quarantine-s", "5"])
    t, v = primary(8)
    fill(t, range(4), seed=8)
    tier = make_tier(
        srv.endpoint, v, lease_margin_s=0.05, max_inflight_requests=1,
        request_bytes=CHUNK, max_descriptor_bytes=CHUNK,
        data_plane_options={"inject_delay_s": 0.4},
    )
    try:
        keys = [key(i) for i in range(4)]
        tier.submit_store(store_job(1, keys, [0, 1, 2, 3]))
        assert not wait_results(tier, 1)[1].success
        assert tier.stats()["expired_before_post"] >= 1
        stats = srv.rpc({"op": protocol.STATS})["stats"]
        # The written ones were committed or the lease expired; never more.
        assert stats["committed_keys"] <= 2
    finally:
        tier.shutdown()


def test_server_restart_with_queued_requests_keeps_bytes_right(server, tmp_path):
    srv = server()
    t, v = primary(8)
    fill(t, range(8), seed=9)
    tier = make_tier(
        srv.endpoint, v, rpc_timeout_s=0.5, breaker_threshold=1,
        breaker_cooldown_s=0.3, max_inflight_requests=1, request_bytes=CHUNK,
        max_descriptor_bytes=CHUNK, data_plane_options={"inject_delay_s": 0.2},
    )
    try:
        keys = [key(i) for i in range(8)]
        tier.submit_store(store_job(1, keys, list(range(8))))
        time.sleep(0.3)
        srv.kill(9)
        srv2 = ServerProc(tmp_path, port=srv.port).wait_ready()
        try:
            assert not wait_results(tier, 1, timeout=20)[1].success
            time.sleep(0.4)
            tier.submit_store(store_job(2, keys[:2], [0, 1]))
            assert wait_results(tier, 1, timeout=20)[2].success
            stats = srv2.rpc({"op": protocol.STATS})["stats"]
            # Nothing of the first job reached the new server.
            assert stats["committed_keys"] == 2
            t2, v2 = primary(8)
            reader = make_tier(srv2.endpoint, v2)
            try:
                reader.submit_load(load_job(3, keys[:2], [0, 1]))
                assert wait_results(reader, 1)[3].success
                assert torch.equal(t2[:2], t[:2])
            finally:
                reader.shutdown()
        finally:
            srv2.close()
    finally:
        tier.shutdown()


def test_server_loss_trips_breaker_and_restart_reconnects(server, tmp_path):
    srv = server()
    t, v = primary(4)
    tier = make_tier(
        srv.endpoint, v, rpc_timeout_s=0.3, query_timeout_s=0.2,
        breaker_threshold=1, breaker_cooldown_s=0.5,
    )
    try:
        tier.submit_store(store_job(1, [key(1)], [0]))
        assert wait_results(tier, 1)[1].success
        srv.kill(9)
        start = time.monotonic()
        tier.submit_store(store_job(2, [key(2)], [1]))
        assert not wait_results(tier, 1, timeout=3)[2].success
        assert time.monotonic() - start < 2.0
        assert tier.stats()["breaker_trips"] >= 1
        # While the breaker is open, lookups miss at once.
        assert lookup_all(tier, [key(1)]) == [MISS]
        # A new server on the same address: the tier says HELLO again.
        srv2 = ServerProc(tmp_path, port=srv.port).wait_ready()
        try:
            time.sleep(0.6)
            tier.submit_store(store_job(3, [key(3)], [2]))
            assert wait_results(tier, 1, timeout=10)[3].success
            assert tier.stats()["epoch_resets"] >= 1
        finally:
            srv2.close()
    finally:
        tier.shutdown()


def test_slot_size_mismatch_is_refused(server):
    srv = server()
    a = make_tier(srv.endpoint, primary(4)[1])
    odd = torch.zeros((4, 2 * CHUNK), dtype=torch.uint8)
    b = make_tier(srv.endpoint, memoryview(odd.numpy()), breaker_cooldown_s=5)
    try:
        a.submit_store(store_job(1, [key(1)], [0]))
        assert wait_results(a, 1)[1].success
        b.submit_store(store_job(2, [key(2)], [0]))
        assert not wait_results(b, 1)[2].success
    finally:
        a.shutdown()
        b.shutdown()


def test_drain_jobs_waits_for_running_transfers(server):
    srv = server()
    t, v = primary(4)
    tier = make_tier(srv.endpoint, v, data_plane_options={"inject_delay_s": 0.3})
    try:
        tier.submit_store(store_job(1, [key(1), key(2)], [0, 1]))
        assert tier.has_pending_work()
        tier.drain_jobs()
        results = list(tier.get_finished_jobs())
        assert [r.job_id for r in results] == [1] and results[0].success
        assert not tier.has_pending_work()
    finally:
        tier.shutdown()


def test_with_tiering_manager_eviction_and_restart(server, manager_lock):
    tp1 = make_gqa_offloading_spec(1, canonical=True, total_kv_heads=4)
    tp2 = make_gqa_offloading_spec(2, canonical=True, total_kv_heads=4)
    chunk_bytes = tp1.kv_bytes_per_chunk
    srv = server(slab_bytes=4 * chunk_bytes, num_slabs=2)
    expected = torch.arange(2 * chunk_bytes, dtype=torch.int64).reshape(2, -1)
    expected = ((expected % 241) + 5).to(torch.uint8)
    run_eviction_and_cross_tp_restart_promotion(
        make_tier_fn=lambda s, view, lock: RemoteMemoryTierManager(
            offloading_spec=s,
            parent_ctx=ParentContext(lock, view),
            tier_type="RemoteMemoryTierManager",
            endpoint=srv.endpoint,
            data_plane="shm",
        ),
        alloc_tensor_fn=lambda n, size: torch.zeros((n, size), dtype=torch.uint8),
        tp1_spec=tp1,
        tp2_spec=tp2,
        manager_lock=manager_lock,
        target_keys=[key(30), key(31)],
        evict_keys=[key(32), key(33)],
        expected=expected,
    )
