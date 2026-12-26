# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The lookup window: a scan stops asking past its first unresolved key
plus the window the manager allows."""

import random
from types import SimpleNamespace

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
    _LookupProbe,
)
from vllm.v1.kv_offload.base import (
    Locality,
    LookupResult,
    OffloadAccessMode,
    ReqContext,
    TierFilter,
    TierMatcher,
    make_offload_key,
)
from vllm.v1.kv_offload.tiering.base import growing_prefix_window
from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager


def _keys(n):
    return [make_offload_key(str(i).encode(), 0) for i in range(n)]


class _AsyncManager:
    """A manager whose keys are RETRY until the next step() after being
    asked, then HIT or MISS from a fixed presence map."""

    def __init__(self, keys, present, window=None):
        self.present = {k for k, p in zip(keys, present) if p}
        self.window = window
        self.asked: set = set()
        self.resolved: set = set()
        self.scan_asks: list[list] = []
        # The keys resolved when each scan started.
        self.resolved_at_scan: list[set] = []
        self.window_calls: list[int] = []

    def lookup(self, key, req_context, *, record_sync=True):
        self.scan_asks[-1].append(key)
        if key in self.resolved:
            return LookupResult.HIT if key in self.present else LookupResult.MISS
        self.asked.add(key)
        return LookupResult.RETRY

    def prefix_lookup_window(self, num_resolved, req_context):
        self.window_calls.append(num_resolved)
        return None if self.window is None else self.window(num_resolved)

    def step(self):
        self.resolved |= self.asked
        self.asked = set()


def _scan(manager, keys):
    manager.scan_asks.append([])
    manager.resolved_at_scan.append(set(manager.resolved))
    scheduler = SimpleNamespace(manager=manager)
    return OffloadingConnectorScheduler._maximal_prefix_lookup(
        scheduler,
        keys,
        ReqContext(req_id="r"),
        None,
        None,
        0,
        probe=_LookupProbe(scheduling=False),
    )


def _converge(manager, keys, max_rounds=10_000):
    for rounds in range(1, max_rounds):
        result = _scan(manager, keys)
        if result is not None:
            return result, rounds
        manager.step()
    raise AssertionError("scan did not converge")


def _leading(present):
    n = 0
    for p in present:
        if not p:
            break
        n += 1
    return n


def test_no_window_asks_every_key_like_before():
    keys = _keys(20)
    present = [True] * 5 + [False] + [True] * 14
    manager = _AsyncManager(keys, present, window=None)
    assert _scan(manager, keys) is None
    assert manager.scan_asks[0] == keys  # RETRY does not stop the scan
    assert _converge(manager, keys)[0] == 5


def test_empty_tier_asks_only_the_initial_window():
    keys = _keys(1000)
    manager = _AsyncManager(
        keys, [False] * 1000, window=lambda n: growing_prefix_window(n, 16, 256)
    )
    result, rounds = _converge(manager, keys)
    assert result == 0 and rounds == 2
    asked = {k for scan in manager.scan_asks for k in scan}
    assert len(asked) == 16


def test_present_prefix_is_found_in_a_few_scans():
    keys = _keys(1024)
    manager = _AsyncManager(
        keys, [True] * 1024, window=lambda n: growing_prefix_window(n, 16, 256)
    )
    result, rounds = _converge(manager, keys)
    assert result == 1024
    assert rounds <= 8
    # The window grows with the keys found before the unresolved one.
    assert manager.window_calls[:3] == [0, 16, 64]


def test_window_is_asked_once_per_scan_at_the_first_unresolved_key():
    keys = _keys(10)
    manager = _AsyncManager(keys, [True] * 10, window=lambda n: 2)
    manager.resolved = set(keys[:3])
    assert _scan(manager, keys) is None
    assert manager.window_calls == [3]
    assert manager.scan_asks[0] == keys[:5]


def test_a_window_below_one_still_asks_the_unresolved_key():
    keys = _keys(4)
    manager = _AsyncManager(keys, [True] * 4, window=lambda n: 0)
    assert _scan(manager, keys) is None
    assert manager.scan_asks[0] == keys[:1]
    assert _converge(manager, keys)[0] == 4


@pytest.mark.parametrize("seed", range(40))
def test_converged_result_matches_no_window(seed):
    rng = random.Random(seed)
    windows = [
        None,
        lambda n: 1,
        lambda n: 5,
        lambda n: growing_prefix_window(n, 16, 256),
        lambda n: growing_prefix_window(n, 2, 8),
    ]
    checked = {"cut": 0}
    for _ in range(25):
        n = rng.randint(0, 80)
        shape = rng.random()
        if shape < 0.3:
            present = [True] * n
        elif shape < 0.6:
            cut = rng.randint(0, n)
            present = [True] * cut + [False] * (n - cut)
        else:
            present = [rng.random() < 0.8 for _ in range(n)]
        keys = _keys(n)
        expected = _leading(present)
        for window in windows:
            manager = _AsyncManager(keys, present, window=window)
            result, _ = _converge(manager, keys)
            assert result == expected
            for scan, resolved in zip(manager.scan_asks, manager.resolved_at_scan):
                first = next(
                    (i for i, k in enumerate(scan) if k not in resolved), None
                )
                if first is None:
                    continue  # the converged scan
                if window is None:
                    assert scan == keys[: len(scan)]  # every key up to a miss
                else:
                    # No key at or past first unresolved + window is asked.
                    checked["cut"] += 1
                    assert len(scan) <= first + max(1, window(first))
    assert checked["cut"] > 0


def test_long_prefix_rounds_are_bounded_by_the_maximum_window():
    keys = _keys(8192)
    manager = _AsyncManager(
        keys, [True] * 8192, window=lambda n: growing_prefix_window(n, 16, 1024)
    )
    result, rounds = _converge(manager, keys)
    assert result == 8192
    # 16, 64, 256, 1024 found after 4 rounds, then 1024 more per round.
    assert rounds <= 4 + 8192 // 1024 + 1


def _sliding_scan(manager, keys, window_size, initial_window_size=None):
    manager.scan_asks.append([])
    manager.resolved_at_scan.append(set(manager.resolved))
    return OffloadingConnectorScheduler._sliding_window_lookup(
        SimpleNamespace(manager=manager),
        keys,
        window_size,
        ReqContext(req_id="r"),
        initial_window_size,
        probe=_LookupProbe(scheduling=False),
    )


def _sliding_converge(manager, keys, window_size, initial_window_size=None):
    for rounds in range(1, 10_000):
        result = _sliding_scan(manager, keys, window_size, initial_window_size)
        if result is not None:
            return result, rounds
        manager.step()
    raise AssertionError("scan did not converge")


def test_sliding_window_scan_without_a_window_asks_every_key():
    keys = _keys(12)
    manager = _AsyncManager(keys, [True] * 12, window=None)
    assert _sliding_scan(manager, keys, 2) is None
    assert manager.window_calls == [0]  # asked, and it returned None
    assert manager.scan_asks[0] == list(reversed(keys))


def test_sliding_window_scan_stops_at_the_window():
    keys = _keys(12)
    manager = _AsyncManager(keys, [True] * 12, window=lambda n: 3)
    manager.resolved = set(keys[-2:])
    assert _sliding_scan(manager, keys, 4) is None
    # Two resolved keys from the end, then 3 from the unresolved one on.
    assert manager.window_calls == [2]
    assert manager.scan_asks[0] == list(reversed(keys))[:5]


@pytest.mark.parametrize("seed", range(40))
def test_sliding_window_scan_converges_like_no_window(seed):
    rng = random.Random(seed)
    windows = [
        lambda n: 1,
        lambda n: 3,
        lambda n: growing_prefix_window(n, 2, 8),
        lambda n: growing_prefix_window(n, 16, 256),
    ]
    for _ in range(25):
        n = rng.randint(0, 60)
        density = rng.choice([0.0, 0.5, 0.9, 1.0])
        present = [rng.random() < density for _ in range(n)]
        keys = _keys(n)
        size = rng.randint(1, 6)
        initial = rng.choice([None, size, size + 1])
        expected, _ = _sliding_converge(
            _AsyncManager(keys, present), keys, size, initial
        )
        for window in windows:
            result, _ = _sliding_converge(
                _AsyncManager(keys, present, window=window), keys, size, initial
            )
            assert result == expected


def _tier(window, *, readable=True, locality=None):
    return SimpleNamespace(
        access_mode=(
            OffloadAccessMode.READWRITE if readable else OffloadAccessMode.WRITE
        ),
        medium=None,
        locality=locality,
        prefix_lookup_window=lambda n, ctx: window,
    )


def _tiering_window(tiers, req_context=None):
    return TieringOffloadingManager.prefix_lookup_window(
        SimpleNamespace(secondary_tiers=tiers),
        0,
        req_context or ReqContext(req_id="r"),
    )


def test_tiering_uses_the_smallest_window_of_readable_tiers():
    assert _tiering_window([]) is None
    assert _tiering_window([_tier(None), _tier(None)]) is None
    assert _tiering_window([_tier(None), _tier(32), _tier(16)]) == 16
    # A write-only tier never serves loads, so its window does not count.
    assert _tiering_window([_tier(4, readable=False), _tier(32)]) == 32


def test_tiering_skips_tiers_the_request_may_not_read():
    local_only = ReqContext(
        req_id="r",
        load_tier_filter=TierFilter(matchers=(TierMatcher(locality=Locality.LOCAL),)),
    )
    tiers = [
        _tier(4, locality=Locality.REMOTE),
        _tier(64, locality=Locality.LOCAL),
    ]
    assert _tiering_window(tiers, local_only) == 64
    assert _tiering_window(tiers) == 4


def test_growing_prefix_window():
    assert growing_prefix_window(100, 0, 256) is None  # off
    assert growing_prefix_window(0, 16, 256) == 16
    assert growing_prefix_window(16, 16, 256) == 48
    assert growing_prefix_window(1000, 16, 256) == 256
