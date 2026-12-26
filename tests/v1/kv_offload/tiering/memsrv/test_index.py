# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MemoryIndex bookkeeping, driven with a fake clock."""

import pytest

from vllm.v1.kv_offload.tiering.memsrv import protocol
from vllm.v1.kv_offload.tiering.memsrv.index import IndexRefusal, MemoryIndex

SLOT = 100
NS = "ns"
A = b"client-a"
B = b"client-b"


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def k(i: int) -> bytes:
    return i.to_bytes(8, "big")


def make(num_slabs=2, slots_per_slab=4, **kw):
    clock = Clock()
    kw.setdefault("quarantine_s", 50.0)
    kw.setdefault("min_slot_bytes", 1)
    idx = MemoryIndex(SLOT * slots_per_slab, num_slabs, clock=clock, **kw)
    idx.bind_namespace(NS, SLOT)
    return idx, clock


def store(idx, keys, client=A):
    res, status, locs = idx.reserve(client, NS, keys, 10.0)
    written = [key for key, s in zip(keys, status) if s == protocol.RESERVED]
    idx.commit(client, res, written)
    return status, locs


def test_reserve_commit_query_acquire():
    idx, _ = make()
    status, locs = store(idx, [k(1), k(2)])
    assert status == [protocol.RESERVED] * 2
    # Fresh slab: slots are contiguous.
    assert locs[0][0] == locs[1][0] and locs[1][1] - locs[0][1] == SLOT
    assert idx.query(NS, [k(1), k(3)]) == [True, False]
    acq, alocs = idx.acquire(B, NS, [k(3), k(2)], 10.0)
    assert alocs[0] is None and alocs[1] == locs[1]
    idx.release(B, acq)
    assert idx.snapshot()["namespaces"][NS]["pinned"] == 0


def test_present_pending_and_duplicate():
    idx, _ = make()
    store(idx, [k(1)])
    res, status, _ = idx.reserve(A, NS, [k(1), k(2), k(2)], 10.0)
    assert status == [protocol.PRESENT, protocol.RESERVED, protocol.PENDING]
    _, status2, _ = idx.reserve(B, NS, [k(2)], 10.0)
    assert status2 == [protocol.PENDING]
    idx.commit(A, res, [k(2)])
    assert idx.query(NS, [k(2)]) == [True]


def test_commit_subset_frees_rest_and_is_idempotent():
    idx, _ = make()
    res, _, _ = idx.reserve(A, NS, [k(1), k(2)], 10.0)
    assert idx.commit(A, res, [k(2)]) == 1
    assert idx.commit(A, res, [k(2)]) == 1
    assert idx.query(NS, [k(1), k(2)]) == [False, True]
    assert idx.used_bytes() == SLOT


def test_commit_by_other_client_refused():
    idx, _ = make()
    res, _, _ = idx.reserve(A, NS, [k(1)], 10.0)
    with pytest.raises(IndexRefusal):
        idx.commit(B, res, [k(1)])


def test_expired_reservation_is_quarantined_not_freed():
    idx, clock = make(num_slabs=1, slots_per_slab=2)
    res, _, _ = idx.reserve(A, NS, [k(1), k(2)], 10.0)
    clock.t += 11
    idx.tick()
    with pytest.raises(IndexRefusal) as e:
        idx.commit(A, res, [k(1)])
    assert e.value.code == protocol.ERR_EXPIRED
    # Slots stay unusable during quarantine, even for new keys.
    _, status, _ = idx.reserve(A, NS, [k(3)], 10.0)
    assert status == [protocol.FULL]
    clock.t += 51
    idx.tick()
    _, status, _ = idx.reserve(A, NS, [k(3)], 10.0)
    assert status == [protocol.RESERVED]


def test_expired_read_pin_blocks_eviction_until_quarantine_ends():
    idx, clock = make(num_slabs=1, slots_per_slab=1)
    store(idx, [k(1)])
    idx.acquire(B, NS, [k(1)], 5.0)
    clock.t += 6
    idx.tick()
    # Pinned chunk cannot be evicted for the new key.
    _, status, _ = idx.reserve(A, NS, [k(2)], 10.0)
    assert status == [protocol.FULL]
    clock.t += 51
    idx.tick()
    _, status, _ = idx.reserve(A, NS, [k(2)], 10.0)
    assert status == [protocol.RESERVED]
    assert idx.query(NS, [k(1)]) == [False]


def test_inline_eviction_is_lru():
    idx, _ = make(num_slabs=1, slots_per_slab=2)
    store(idx, [k(1)])
    store(idx, [k(2)])
    idx.acquire(B, NS, [k(1)], 1.0)  # touch k1 (and pin it)
    idx.release(B, list(idx._acquisitions)[0])
    store(idx, [k(3)])
    assert idx.query(NS, [k(1), k(2), k(3)]) == [True, False, True]


def test_watermark_eviction_in_slices():
    idx, _ = make(
        num_slabs=1, slots_per_slab=10, high_watermark=0.5, low_watermark=0.2,
        evict_slice=2,
    )
    for i in range(8):
        store(idx, [k(i)])
    assert idx.tick() == 2
    assert idx.tick() == 2
    assert idx.tick() == 2
    assert idx.usage() <= 0.2 + 1e-9
    assert idx.tick() == 0
    assert idx.query(NS, [k(0), k(7)]) == [False, True]


def test_empty_slab_returns_to_pool_for_other_namespace():
    idx, _ = make(num_slabs=1, slots_per_slab=2)
    idx.bind_namespace("other", 2 * SLOT)
    res, _, _ = idx.reserve(A, NS, [k(1)], 10.0)
    _, status, _ = idx.reserve(B, "other", [k(9)], 10.0)
    assert status == [protocol.FULL]
    idx.commit(A, res, [])
    _, status, _ = idx.reserve(B, "other", [k(9)], 10.0)
    assert status == [protocol.RESERVED]


def test_namespace_slot_mismatch():
    idx, _ = make()
    with pytest.raises(IndexRefusal) as e:
        idx.bind_namespace(NS, SLOT + 1)
    assert e.value.code == protocol.ERR_MISMATCH


def test_per_client_quota():
    idx, _ = make(num_slabs=2, slots_per_slab=4, max_reserved_bytes_per_client=2 * SLOT)
    _, status, _ = idx.reserve(A, NS, [k(1), k(2), k(3)], 10.0)
    assert status == [protocol.RESERVED, protocol.RESERVED, protocol.FULL]
    _, status, _ = idx.reserve(B, NS, [k(3)], 10.0)
    assert status == [protocol.RESERVED]


def test_lease_capped_and_validated():
    idx, clock = make(max_lease_s=5.0)
    res, _, _ = idx.reserve(A, NS, [k(1)], 1000.0)
    clock.t += 6
    idx.tick()
    with pytest.raises(IndexRefusal):
        idx.commit(A, res, [k(1)])
    with pytest.raises(IndexRefusal):
        idx.reserve(A, NS, [k(2)], 0.0)


def test_drop_client_quarantines_its_leases():
    idx, clock = make(num_slabs=1, slots_per_slab=1)
    idx.reserve(A, NS, [k(1)], 10.0)
    idx.drop_client(A)
    _, status, _ = idx.reserve(B, NS, [k(2)], 10.0)
    assert status == [protocol.FULL]
    clock.t += 51
    idx.tick()
    _, status, _ = idx.reserve(B, NS, [k(2)], 10.0)
    assert status == [protocol.RESERVED]


def test_failed_posted_writes_are_quarantined_unposted_are_freed():
    idx, clock = make(num_slabs=1, slots_per_slab=3)
    res, _, _ = idx.reserve(A, NS, [k(1), k(2), k(3)], 10.0)
    idx.commit(A, res, [k(1)], unsafe=[k(2)])
    assert idx.query(NS, [k(1), k(2), k(3)]) == [True, False, False]
    # k(3) was never posted: its slot is free now; k(2)'s is not. Pin k(1)
    # so that eviction cannot make room either.
    idx.acquire(B, NS, [k(1)], 1000.0)
    _, status, _ = idx.reserve(A, NS, [k(4), k(5)], 10.0)
    assert status == [protocol.RESERVED, protocol.FULL]
    clock.t += 51
    idx.tick()
    _, status, _ = idx.reserve(A, NS, [k(5)], 10.0)
    assert status == [protocol.RESERVED]


def test_invalid_lease_on_acquire_pins_nothing():
    idx, _ = make(num_slabs=1, slots_per_slab=1)
    store(idx, [k(1)])
    with pytest.raises(IndexRefusal):
        idx.acquire(B, NS, [k(1)], 0.0)
    with pytest.raises(IndexRefusal):
        idx.acquire(B, NS, [k(1)], float("nan"))
    _, status, _ = idx.reserve(A, NS, [k(2)], 10.0)
    assert status == [protocol.RESERVED]


def test_new_namespace_reclaims_a_whole_slab_from_another():
    idx, _ = make(num_slabs=2, slots_per_slab=4)
    for i in range(8):
        store(idx, [k(i)])
    idx.bind_namespace("other", SLOT)
    _, status, _ = idx.reserve(B, "other", [k(100), k(101)], 10.0)
    assert status == [protocol.RESERVED] * 2
    # The slab holding the oldest chunks went, the newer slab stayed.
    assert idx.query(NS, [k(0), k(3), k(4), k(7)]) == [False, False, True, True]


def test_reclaim_skips_slabs_with_pins():
    idx, _ = make(num_slabs=2, slots_per_slab=2)
    for i in range(4):
        store(idx, [k(i)])
    idx.acquire(B, NS, [k(0), k(2)], 10.0)  # one pin in each slab
    idx.bind_namespace("other", SLOT)
    _, status, _ = idx.reserve(B, "other", [k(100)], 10.0)
    assert status == [protocol.FULL]


def test_expired_reservation_stays_charged_until_quarantine_ends():
    idx, clock = make(num_slabs=4, slots_per_slab=4, max_reserved_bytes_per_client=2 * SLOT)
    idx.reserve(A, NS, [k(1), k(2)], 10.0)
    clock.t += 11
    idx.tick()
    _, status, _ = idx.reserve(A, NS, [k(3)], 10.0)
    assert status == [protocol.FULL]
    clock.t += 51
    idx.tick()
    _, status, _ = idx.reserve(A, NS, [k(3)], 10.0)
    assert status == [protocol.RESERVED]


def test_pin_quota():
    idx, _ = make(num_slabs=1, slots_per_slab=4, max_pinned_bytes_per_client=2 * SLOT)
    store(idx, [k(1), k(2), k(3)])
    acq, locs = idx.acquire(B, NS, [k(1), k(2), k(3)], 10.0)
    assert [loc is not None for loc in locs] == [True, True, False]
    idx.release(B, acq)
    _, locs = idx.acquire(B, NS, [k(3)], 10.0)
    assert locs[0] is not None


def test_commit_result_is_private_to_its_owner():
    idx, _ = make()
    res, _, _ = idx.reserve(A, NS, [k(1)], 10.0)
    idx.commit(A, res, [k(1)])
    assert idx.commit(A, res, [k(1)]) == 1
    with pytest.raises(IndexRefusal):
        idx.commit(B, res, [k(1)])
