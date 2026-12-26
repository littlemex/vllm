# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Slot index of the memory server: where each chunk lives, who may touch it.

Pure bookkeeping, no I/O, driven by one thread (the server loop).

Memory is a fixed set of equally sized slabs, preallocated and registered with
the data plane at startup. A namespace (one engine layout, see
`RemoteMemoryTierManager`) borrows whole slabs on demand and cuts them into
slots of its own chunk size, so a slot never crosses a slab and a slab whose
slots are all free goes back to the pool.

A slot is FREE, RESERVED (a client is writing it), READY (readable, in the
namespace's LRU) or QUARANTINED. Clients reach slot memory directly over the
data plane, so the server can never tell whether a transfer is still running.
It therefore never frees memory a client may still be touching: a reservation
or a read pin whose lease ran out is quarantined for ``quarantine_s`` before
the slot can be reused, and only a client's own COMMIT (which asserts its
transfers have finished) frees a reserved slot at once.
"""

from __future__ import annotations

import itertools
import os
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from vllm.v1.kv_offload.tiering.memsrv import protocol

FREE = 0
RESERVED = 1
READY = 2
QUARANTINED = 3

# Remembered outcomes of finished reservations, so a repeated COMMIT gets the
# same answer.
_DONE_RESERVATIONS_KEPT = 65536


class IndexRefusal(Exception):
    """A request the index refuses; ``code`` is a `protocol.ERR_*` value."""

    def __init__(self, code: str, msg: str) -> None:
        super().__init__(msg)
        self.code = code


def _ref(slab: int, slot: int) -> int:
    return (slab << 32) | slot


def _unref(ref: int) -> tuple[int, int]:
    return ref >> 32, ref & 0xFFFFFFFF


@dataclass
class _Namespace:
    name: str
    slot_bytes: int
    slots_per_slab: int
    # slab id -> per-slot state
    slabs: dict[int, np.ndarray] = field(default_factory=dict)
    free_in_slab: dict[int, int] = field(default_factory=dict)
    # READY chunks, least recently used first: key -> (slot ref, last use)
    ready: OrderedDict[bytes, tuple[int, int]] = field(default_factory=OrderedDict)
    # slot ref -> number of live read pins
    pins: dict[int, int] = field(default_factory=dict)
    # key -> id of the reservation writing it
    pending: dict[bytes, int] = field(default_factory=dict)
    used_slots: int = 0


@dataclass
class _Reservation:
    res_id: int
    client: bytes
    ns: _Namespace
    keys: list[bytes]
    refs: list[int]
    deadline: float
    nbytes: int


@dataclass
class _Acquisition:
    acq_id: int
    client: bytes
    ns: _Namespace
    refs: list[int]
    deadline: float


@dataclass
class IndexStats:
    reserved_keys: int = 0
    committed_keys: int = 0
    aborted_keys: int = 0
    acquired_keys: int = 0
    acquire_misses: int = 0
    evicted_keys: int = 0
    expired_reservations: int = 0
    expired_acquisitions: int = 0
    full_keys: int = 0


class MemoryIndex:
    def __init__(
        self,
        slab_bytes: int,
        num_slabs: int,
        *,
        max_lease_s: float = 120.0,
        quarantine_s: float = 600.0,
        high_watermark: float = 0.9,
        low_watermark: float = 0.8,
        evict_slice: int = 256,
        max_reserved_bytes_per_client: int = 16 << 30,
        max_pinned_bytes_per_client: int = 64 << 30,
        max_namespaces: int = 64,
        min_slot_bytes: int = 4096,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if slab_bytes <= 0 or num_slabs <= 0:
            raise ValueError("slab_bytes and num_slabs must be positive")
        if not 0.0 < low_watermark <= high_watermark <= 1.0:
            raise ValueError("need 0 < low_watermark <= high_watermark <= 1")
        if max_lease_s <= 0 or quarantine_s < 0 or evict_slice <= 0:
            raise ValueError("max_lease_s, evict_slice must be > 0, quarantine_s >= 0")
        self.slab_bytes = slab_bytes
        self.num_slabs = num_slabs
        self.capacity_bytes = slab_bytes * num_slabs
        self.max_lease_s = max_lease_s
        self.quarantine_s = quarantine_s
        self.high_watermark = high_watermark
        self.low_watermark = low_watermark
        self.evict_slice = evict_slice
        self.max_reserved_bytes_per_client = max_reserved_bytes_per_client
        self.max_pinned_bytes_per_client = max_pinned_bytes_per_client
        self.max_namespaces = max_namespaces
        self.min_slot_bytes = min_slot_bytes
        self._clock = clock

        self._free_slabs: deque[int] = deque(range(num_slabs))
        self._namespaces: dict[str, _Namespace] = {}
        self._reservations: dict[int, _Reservation] = {}
        self._acquisitions: dict[int, _Acquisition] = {}
        # res id -> (owner, committed count or None if expired)
        self._done: OrderedDict[int, tuple[bytes, int | None]] = OrderedDict()
        # Bytes a client holds through reservations, including expired ones
        # still in quarantine, and through read pins.
        self._client_reserved: dict[bytes, int] = {}
        self._client_pinned: dict[bytes, int] = {}
        # (release time, namespace, slot refs, is a read pin, owner)
        self._quarantine: deque[tuple[float, _Namespace, list[int], bool, bytes]] = (
            deque()
        )
        # Ids start at a random point so ids of an earlier server incarnation
        # are unlikely to name a live reservation of this one.
        self._ids = itertools.count(int.from_bytes(os.urandom(6), "big") + 1)
        self._uses = itertools.count()
        self._evicting = False
        self.stats = IndexStats()

    # ------------------------------------------------------------------
    # Namespaces and accounting
    # ------------------------------------------------------------------

    def bind_namespace(self, name: str, slot_bytes: int) -> None:
        if not name or slot_bytes < self.min_slot_bytes:
            raise IndexRefusal(protocol.ERR_BAD_REQUEST, "bad namespace or slot size")
        ns = self._namespaces.get(name)
        if ns is None:
            if len(self._namespaces) >= self.max_namespaces:
                raise IndexRefusal(protocol.ERR_QUOTA, "too many namespaces")
            slots_per_slab = self.slab_bytes // slot_bytes
            if slots_per_slab == 0:
                raise IndexRefusal(
                    protocol.ERR_BAD_REQUEST,
                    f"slot of {slot_bytes} bytes exceeds the slab size",
                )
            if slots_per_slab > 0xFFFFFFFF:
                raise IndexRefusal(protocol.ERR_BAD_REQUEST, "slot too small")
            self._namespaces[name] = _Namespace(name, slot_bytes, slots_per_slab)
        elif ns.slot_bytes != slot_bytes:
            raise IndexRefusal(
                protocol.ERR_MISMATCH,
                f"namespace {name!r} holds {ns.slot_bytes}-byte slots, "
                f"not {slot_bytes}",
            )

    def _namespace(self, name: str) -> _Namespace:
        ns = self._namespaces.get(name)
        if ns is None:
            raise IndexRefusal(protocol.ERR_EPOCH, f"unknown namespace {name!r}")
        return ns

    def used_bytes(self) -> int:
        return sum(ns.used_slots * ns.slot_bytes for ns in self._namespaces.values())

    def usage(self) -> float:
        return self.used_bytes() / self.capacity_bytes

    def _set_state(self, ns: _Namespace, ref: int, new: int) -> None:
        slab, slot = _unref(ref)
        states = ns.slabs[slab]
        old = int(states[slot])
        states[slot] = new
        if old == FREE and new != FREE:
            ns.used_slots += 1
            ns.free_in_slab[slab] -= 1
        elif old != FREE and new == FREE:
            ns.used_slots -= 1
            ns.free_in_slab[slab] += 1
            if ns.free_in_slab[slab] == ns.slots_per_slab:
                # Whole slab free: give it back so any namespace can use it.
                del ns.slabs[slab]
                del ns.free_in_slab[slab]
                self._free_slabs.append(slab)

    # ------------------------------------------------------------------
    # Requests
    # ------------------------------------------------------------------

    def query(self, name: str, keys: Sequence[bytes]) -> list[bool]:
        ns = self._namespaces.get(name)
        if ns is None:
            return [False] * len(keys)
        return [k in ns.ready for k in keys]

    def reserve(
        self, client: bytes, name: str, keys: Sequence[bytes], lease_s: float
    ) -> tuple[int, list[int], list[tuple[int, int] | None]]:
        ns = self._namespace(name)
        lease_s = self._lease(lease_s)
        status = [protocol.FULL] * len(keys)
        locs: list[tuple[int, int] | None] = [None] * len(keys)
        wanted: list[int] = []
        seen: set[bytes] = set()
        for i, k in enumerate(keys):
            if k in ns.ready:
                self._touch(ns, k)
                status[i] = protocol.PRESENT
            elif k in ns.pending or k in seen:
                status[i] = protocol.PENDING
            else:
                seen.add(k)
                wanted.append(i)
        budget = self.max_reserved_bytes_per_client - self._client_reserved.get(
            client, 0
        )
        wanted = wanted[: max(0, budget // ns.slot_bytes)]
        refs = self._allocate(ns, len(wanted))
        res_id = next(self._ids)
        res_keys = []
        for i, ref in zip(wanted, refs):
            k = keys[i]
            self._set_state(ns, ref, RESERVED)
            ns.pending[k] = res_id
            status[i] = protocol.RESERVED
            slab, slot = _unref(ref)
            locs[i] = (slab, slot * ns.slot_bytes)
            res_keys.append(k)
        self.stats.full_keys += sum(1 for s in status if s == protocol.FULL)
        if refs:
            nbytes = len(refs) * ns.slot_bytes
            self._reservations[res_id] = _Reservation(
                res_id, client, ns, res_keys, refs, self._clock() + lease_s, nbytes
            )
            self._charge(self._client_reserved, client, nbytes)
            self.stats.reserved_keys += len(refs)
        else:
            self._remember(res_id, client, 0)
        return res_id, status, locs

    def commit(
        self,
        client: bytes,
        res_id: int,
        keys: Sequence[bytes],
        unsafe: Sequence[bytes] = (),
    ) -> int:
        """Publish the written keys of a reservation and release the rest.

        ``keys`` were written; ``unsafe`` were posted but failed, so the data
        plane may not have quiesced on them and their slots are quarantined.
        Every other key of the reservation was never posted and is freed at
        once. Idempotent per reservation id.
        """
        res = self._reservations.get(res_id)
        if res is None:
            done = self._done.get(res_id)
            if done is None or done[0] != client:
                raise IndexRefusal(protocol.ERR_EXPIRED, "unknown reservation")
            if done[1] is None:
                raise IndexRefusal(protocol.ERR_EXPIRED, "reservation expired")
            return done[1]
        if res.client != client:
            raise IndexRefusal(protocol.ERR_EXPIRED, "unknown reservation")
        written = set(keys)
        suspect = set(unsafe) - written
        ns = res.ns
        committed = 0
        held: list[int] = []
        for k, ref in zip(res.keys, res.refs):
            del ns.pending[k]
            if k in written:
                self._set_state(ns, ref, READY)
                ns.ready[k] = (ref, next(self._uses))
                committed += 1
            elif k in suspect:
                self._set_state(ns, ref, QUARANTINED)
                held.append(ref)
            else:
                self._set_state(ns, ref, FREE)
        self.stats.committed_keys += committed
        self.stats.aborted_keys += len(res.refs) - committed
        if held:
            self._quarantine.append(
                (self._clock() + self.quarantine_s, ns, held, False, client)
            )
            self._charge(self._client_reserved, client, len(held) * ns.slot_bytes)
        self._finish_reservation(res, committed)
        return committed

    def acquire(
        self, client: bytes, name: str, keys: Sequence[bytes], lease_s: float
    ) -> tuple[int, list[tuple[int, int] | None]]:
        lease_s = self._lease(lease_s)
        ns = self._namespaces.get(name)
        locs: list[tuple[int, int] | None] = [None] * len(keys)
        acq_id = next(self._ids)
        if ns is None:
            self.stats.acquire_misses += len(keys)
            return acq_id, locs
        budget = self.max_pinned_bytes_per_client - self._client_pinned.get(client, 0)
        refs = []
        for i, k in enumerate(keys):
            if k not in ns.ready or (len(refs) + 1) * ns.slot_bytes > budget:
                continue
            ref = self._touch(ns, k)
            ns.pins[ref] = ns.pins.get(ref, 0) + 1
            refs.append(ref)
            slab, slot = _unref(ref)
            locs[i] = (slab, slot * ns.slot_bytes)
        self.stats.acquired_keys += len(refs)
        self.stats.acquire_misses += len(keys) - len(refs)
        if refs:
            self._acquisitions[acq_id] = _Acquisition(
                acq_id, client, ns, refs, self._clock() + lease_s
            )
            self._charge(self._client_pinned, client, len(refs) * ns.slot_bytes)
        return acq_id, locs

    def release(self, client: bytes, acq_id: int) -> None:
        acq = self._acquisitions.get(acq_id)
        if acq is None or acq.client != client:
            # Already released, or expired into quarantine: nothing to do.
            return
        del self._acquisitions[acq_id]
        self._unpin(acq.ns, acq.refs, acq.client)

    def drop_client(self, client: bytes) -> None:
        """Expire every lease of a client that went away (e.g. restarted)."""
        now = self._clock()
        for res in [r for r in self._reservations.values() if r.client == client]:
            self._expire_reservation(res, now)
        for acq in [a for a in self._acquisitions.values() if a.client == client]:
            self._expire_acquisition(acq, now)

    # ------------------------------------------------------------------
    # Background work, called from the server loop between requests
    # ------------------------------------------------------------------

    def tick(self) -> int:
        """Expire leases, end quarantines and evict one slice. Returns the
        number of keys evicted."""
        now = self._clock()
        for res in [r for r in self._reservations.values() if r.deadline <= now]:
            self._expire_reservation(res, now)
        for acq in [a for a in self._acquisitions.values() if a.deadline <= now]:
            self._expire_acquisition(acq, now)
        while self._quarantine and self._quarantine[0][0] <= now:
            _, ns, refs, is_pin, owner = self._quarantine.popleft()
            if is_pin:
                self._unpin(ns, refs, owner)
            else:
                for ref in refs:
                    self._set_state(ns, ref, FREE)
                self._charge(self._client_reserved, owner, -len(refs) * ns.slot_bytes)
        # Hysteresis: start above the high mark, keep going (one slice per
        # tick) until under the low mark.
        target = int(self.low_watermark * self.capacity_bytes)
        if not self._evicting:
            if self.usage() <= self.high_watermark:
                return 0
            self._evicting = True
        evicted = 0
        while evicted < self.evict_slice:
            if self.used_bytes() <= target or not self._evict_one(None):
                self._evicting = False
                break
            evicted += 1
        if self.used_bytes() <= target:
            self._evicting = False
        return evicted

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _lease(self, lease_s: float) -> float:
        if not lease_s > 0:
            raise IndexRefusal(protocol.ERR_BAD_REQUEST, "lease_s must be positive")
        return min(float(lease_s), self.max_lease_s)

    def _free_refs(self, ns: _Namespace, n: int) -> list[int]:
        refs: list[int] = []
        for slab, states in ns.slabs.items():
            if len(refs) >= n:
                break
            if ns.free_in_slab[slab] == 0:
                continue
            # Ascending slot order keeps a batch contiguous where it can be.
            free = np.flatnonzero(states == FREE)[: n - len(refs)]
            refs.extend(_ref(slab, int(s)) for s in free)
        return refs

    def _take_slab(self, ns: _Namespace) -> bool:
        if not self._free_slabs:
            return False
        slab = self._free_slabs.popleft()
        ns.slabs[slab] = np.zeros(ns.slots_per_slab, dtype=np.uint8)
        ns.free_in_slab[slab] = ns.slots_per_slab
        return True

    def _allocate(self, ns: _Namespace, n: int) -> list[int]:
        if n == 0:
            return []
        refs = self._free_refs(ns, n)
        while len(refs) < n and self._take_slab(ns):
            refs = self._free_refs(ns, n)
        if len(refs) == n:
            return refs
        # Out of memory: evict a bounded batch from this namespace's own LRU,
        # then, if that is not enough, take a whole slab from another
        # namespace (scattered slots of another namespace are of no use here).
        need = min(n - len(refs), self.evict_slice)
        for _ in range(need):
            if not self._evict_one(ns):
                break
        refs = self._free_refs(ns, n)
        while len(refs) < n and (self._take_slab(ns) or self._reclaim_slab(ns)):
            refs = self._free_refs(ns, n)
        return refs

    def _reclaim_slab(self, ns: _Namespace) -> bool:
        """Empty one slab of another namespace holding only unpinned READY
        chunks, so it returns to the pool. Picks the slab whose newest chunk
        is the oldest."""
        best: tuple[_Namespace, int] | None = None
        best_use = None
        for other in self._namespaces.values():
            if other is ns or not other.slabs:
                continue
            newest: dict[int, int] = {}
            blocked: set[int] = set()
            for _k, (ref, use) in other.ready.items():
                slab = ref >> 32
                if ref in other.pins:
                    blocked.add(slab)
                newest[slab] = use
            for slab, states in other.slabs.items():
                if slab in blocked or slab not in newest:
                    continue
                busy = np.count_nonzero((states == RESERVED) | (states == QUARANTINED))
                if busy:
                    continue
                if best_use is None or newest[slab] < best_use:
                    best, best_use = (other, slab), newest[slab]
        if best is None:
            return False
        other, slab = best
        victims = [k for k, (ref, _) in other.ready.items() if ref >> 32 == slab]
        for k in victims:
            ref, _ = other.ready.pop(k)
            self._set_state(other, ref, FREE)
        self.stats.evicted_keys += len(victims)
        return True

    def _evict_one(self, only: _Namespace | None) -> bool:
        """Evict the least recently used unpinned READY chunk."""
        candidates = [only] if only is not None else list(self._namespaces.values())
        best: tuple[_Namespace, bytes, int] | None = None
        best_use = -1
        for ns in candidates:
            # Pinned chunks are skipped; the scan is bounded so a long run of
            # pinned heads cannot stall the server loop.
            for scanned, (k, (ref, use)) in enumerate(ns.ready.items()):
                if scanned >= 1024:
                    break
                if ref in ns.pins:
                    continue
                if best is None or use < best_use:
                    best, best_use = (ns, k, ref), use
                break
        if best is None:
            return False
        ns, k, ref = best
        del ns.ready[k]
        self._set_state(ns, ref, FREE)
        self.stats.evicted_keys += 1
        return True

    def _touch(self, ns: _Namespace, key: bytes) -> int:
        ref, _ = ns.ready[key]
        ns.ready[key] = (ref, next(self._uses))
        ns.ready.move_to_end(key)
        return ref

    @staticmethod
    def _charge(table: dict[bytes, int], client: bytes, delta: int) -> None:
        left = table.get(client, 0) + delta
        if left > 0:
            table[client] = left
        else:
            table.pop(client, None)

    def _unpin(self, ns: _Namespace, refs: list[int], owner: bytes) -> None:
        self._charge(self._client_pinned, owner, -len(refs) * ns.slot_bytes)
        for ref in refs:
            count = ns.pins[ref] - 1
            if count:
                ns.pins[ref] = count
            else:
                del ns.pins[ref]

    def _remember(self, res_id: int, client: bytes, committed: int | None) -> None:
        self._done[res_id] = (client, committed)
        while len(self._done) > _DONE_RESERVATIONS_KEPT:
            self._done.popitem(last=False)

    def _finish_reservation(self, res: _Reservation, committed: int | None) -> None:
        del self._reservations[res.res_id]
        self._charge(self._client_reserved, res.client, -res.nbytes)
        self._remember(res.res_id, res.client, committed)

    def _expire_reservation(self, res: _Reservation, now: float) -> None:
        ns = res.ns
        for k, ref in zip(res.keys, res.refs):
            del ns.pending[k]
            self._set_state(ns, ref, QUARANTINED)
        self._quarantine.append((now + self.quarantine_s, ns, res.refs, False, res.client))
        self.stats.expired_reservations += 1
        self._finish_reservation(res, None)
        # Still charged to the client until the quarantine ends.
        self._charge(self._client_reserved, res.client, res.nbytes)

    def _expire_acquisition(self, acq: _Acquisition, now: float) -> None:
        # Keep the pins: a late read may still be running against the slots.
        del self._acquisitions[acq.acq_id]
        self._quarantine.append(
            (now + self.quarantine_s, acq.ns, acq.refs, True, acq.client)
        )
        self.stats.expired_acquisitions += 1

    def snapshot(self) -> dict:
        return {
            "capacity_bytes": self.capacity_bytes,
            "used_bytes": self.used_bytes(),
            "free_slabs": len(self._free_slabs),
            "namespaces": {
                name: {
                    "slot_bytes": ns.slot_bytes,
                    "ready": len(ns.ready),
                    "pending": len(ns.pending),
                    "pinned": len(ns.pins),
                    "slabs": len(ns.slabs),
                }
                for name, ns in self._namespaces.items()
            },
            "reservations": len(self._reservations),
            "acquisitions": len(self._acquisitions),
            "quarantined_batches": len(self._quarantine),
            **vars(self.stats),
        }
