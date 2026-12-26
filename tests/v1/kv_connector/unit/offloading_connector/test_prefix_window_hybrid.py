# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The lookup window on hybrid models: with or without a window, a lookup
converges to the same hit and the same shared-prefix junction."""

import copy
import functools
import random

import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.test_config import (
    _make_mamba_hybrid_kv_cache_config,
)
from tests.v1.kv_connector.unit.offloading_connector.test_scheduler import (
    _make_partial_tail_request,
    _make_partial_tail_scheduler,
)
from tests.v1.kv_connector.unit.offloading_connector.utils import (
    make_kv_cache_group,
    sliding_window_layer,
)
from tests.v1.kv_connector.unit.utils import (
    as_single_stage,
    create_request,
    create_vllm_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
    _LookupProbe,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.kv_offload.base import LookupResult, make_offload_key
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.tiering.base import growing_prefix_window

BLOCK_SIZE = 16
_ATTENTION = dict(
    block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32
)


def _muse_like_groups(sliding_window=2048):
    """52 layers: 13 full attention, 39 sliding window, grouped as the engine
    groups them (one full group and three sliding groups of 13 layers)."""
    groups = [
        make_kv_cache_group(
            [f"full_{i}" for i in range(13)], AttentionSpec(**_ATTENTION)
        )
    ]
    for g in range(3):
        groups.append(
            make_kv_cache_group(
                [f"sliding_{g}_{i}" for i in range(13)],
                sliding_window_layer(**_ATTENTION, sliding_window=sliding_window),
            )
        )
    return groups


def _small_sliding_groups():
    return [
        make_kv_cache_group(["full"], AttentionSpec(**_ATTENTION)),
        make_kv_cache_group(
            ["window_a"], sliding_window_layer(**_ATTENTION, sliding_window=32)
        ),
        make_kv_cache_group(
            ["window_b"], sliding_window_layer(**_ATTENTION, sliding_window=16)
        ),
    ]


def _two_full_one_sliding_groups():
    return [
        make_kv_cache_group(["full_a"], AttentionSpec(**_ATTENTION)),
        make_kv_cache_group(["full_b"], AttentionSpec(**_ATTENTION)),
        make_kv_cache_group(
            ["window"], sliding_window_layer(**_ATTENTION, sliding_window=48)
        ),
    ]


def _mamba_groups():
    return list(_make_mamba_hybrid_kv_cache_config().kv_cache_groups)


class _Manager:
    """Each key is RETRY until a step() after it is first asked, then answers
    from a fixed verdict map (MISS when absent). `sync` answers every key at
    once. `rng` makes a step resolve only a random part of the asked keys,
    in random order; `preresolved` keys answer at once, as keys another
    request or the primary tier already resolved would."""

    def __init__(self, verdicts, window=None, sync=False, rng=None, preresolved=()):
        self.verdicts = verdicts
        self.window = window
        self.sync = sync
        self.rng = rng
        self.resolved: set = set(preresolved)
        self.asked: list = []
        self.distinct: set = set()

    def lookup(self, key, req_context, *, record_sync=True):
        self.distinct.add(key)
        if self.sync or key in self.resolved:
            return self.verdicts.get(key, LookupResult.MISS)
        if key not in self.asked:
            self.asked.append(key)
        return LookupResult.RETRY

    def prefix_lookup_window(self, num_resolved, req_context):
        return None if self.window is None else self.window(num_resolved)

    def step(self):
        if self.rng is None:
            self.resolved.update(self.asked)
            self.asked = []
            return
        self.rng.shuffle(self.asked)
        k = self.rng.randint(1, max(1, len(self.asked)))
        self.resolved.update(self.asked[:k])
        self.asked = self.asked[k:]


@functools.cache
def _base_vllm_config():
    # Built once: building a config resolves the model's config.
    config = create_vllm_config(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"cpu_bytes_to_use": 1 << 24},
    )
    config.cache_config.prefix_cache_retention_interval = 0
    return config


def _make(groups, num_tokens):
    config = copy.deepcopy(_base_vllm_config())
    kv_config = as_single_stage(
        KVCacheConfig(num_blocks=20, kv_cache_tensors=[], kv_cache_groups=groups)
    )
    spec = CPUOffloadingSpec(build_offloading_config(config, kv_config))
    scheduler = OffloadingConnectorScheduler(spec, config, kv_config)
    request = create_request(
        request_id=7, num_tokens=num_tokens, block_size=BLOCK_SIZE
    )
    request.shared_prefix_boundary = 0
    scheduler.on_new_request(request)
    return scheduler, request, scheduler._req_status[request.request_id]


def _make_partial_tail(num_tokens):
    """Full attention + Mamba with sub-chunk tails (partial-tail lookups)."""
    scheduler = _make_partial_tail_scheduler()
    scheduler.config = scheduler.config._replace(retention_interval=0)
    assert scheduler.config.supports_partial_tail
    request = _make_partial_tail_request(scheduler, num_tokens=num_tokens)
    request.shared_prefix_boundary = 0
    return scheduler, request, scheduler._req_status[request.request_id]


def _all_keys(req_status):
    """Every key a lookup may ask, per group: chunk keys and the
    per-hash keys partial-tail lookups ask."""
    keys = []
    for group_idx, state in enumerate(req_status.group_states):
        group_keys = list(state.offload_keys)
        group_keys += [
            make_offload_key(block_hash, group_idx)
            for block_hash in req_status.req.block_hashes
        ]
        keys.append(list(dict.fromkeys(group_keys)))
    return keys


def _verdicts(req_status, scheduler, rng, shape):
    """Random tier contents: a stored full-attention prefix, sparse groups
    stored around chosen boundaries, holes and pending keys."""
    verdicts = {}
    sparse = set(scheduler._sliding_window_groups)
    keys = _all_keys(req_status)
    n = len(keys[0])
    stored_end = {"empty": 0, "all": n}.get(shape, rng.randint(0, n))
    boundaries = sorted(
        {stored_end, rng.randint(0, n), rng.randint(0, stored_end or 1)}
    )
    for group_idx, group_keys in enumerate(keys):
        window = scheduler.config.kv_group_configs[
            group_idx
        ].sliding_window_size_in_chunks
        for idx, key in enumerate(group_keys):
            if group_idx in sparse:
                present = any(b - (window + 1) <= idx < b for b in boundaries)
                present = present or shape == "all" or rng.random() < 0.15
            else:
                present = idx < stored_end
            if shape == "holes" and rng.random() < 0.05:
                present = not present
            if not present:
                continue
            verdicts[key] = (
                LookupResult.HIT_PENDING
                if shape == "pending" and rng.random() < 0.05
                else LookupResult.HIT
            )
    return verdicts


def _converge(
    make, verdicts_for, window=None, sync=False, stagger=None, sync_tail=False
):
    """A fresh scheduler, looked up again after each manager step until a
    lookup does not defer. Returns the hit, the junctions and the tail.

    `sync_tail` answers the sub-chunk keys of partial-tail lookups at once:
    a partial tail whose keys are unresolved when the complete chunks
    converge is skipped rather than waited for, with or without a window.
    """
    scheduler, request, req_status = make()
    verdicts = verdicts_for(scheduler, req_status)
    rng = None
    preresolved: list = []
    if stagger is not None:
        rng = random.Random(stagger)
        # Keys of some groups were resolved before this request asked.
        groups = [g for g in range(len(req_status.group_states)) if rng.random() < 0.5]
        preresolved += [k for g in groups for k in _all_keys(req_status)[g]]
    if sync_tail:
        chunk_keys = {k for st in req_status.group_states for k in st.offload_keys}
        preresolved += [
            k for keys in _all_keys(req_status) for k in keys if k not in chunk_keys
        ]
    manager = _Manager(verdicts, window, sync, rng, preresolved)
    scheduler.manager = manager
    for rounds in range(1, 100_000):
        probe = _LookupProbe()
        hit = scheduler._lookup(req_status, None, probe=probe)
        if hit is not None:
            outcome = (
                hit,
                req_status.junction_boundary,
                request.shared_prefix_boundary,
                req_status.partial_tail_boundary,
            )
            return outcome, rounds, manager, probe
        manager.step()
    raise AssertionError("lookup did not converge")


_WINDOWS = {
    "one": lambda n: 1,
    "two_to_eight": lambda n: growing_prefix_window(n, 2, 8),
    "sixteen_to_1024": lambda n: growing_prefix_window(n, 16, 1024),
}

_LAYOUTS = {
    "small_sliding": lambda: _make(_small_sliding_groups(), 16 * 40 + 1),
    "two_full_one_sliding": lambda: _make(
        _two_full_one_sliding_groups(), 16 * 30 + 1
    ),
    "mamba": lambda: _make(_mamba_groups(), 16 * 24 + 1),
    "partial_tail": lambda: _make_partial_tail(62),
}

_SHAPES = ("empty", "all", "prefix", "holes", "pending", "random")


def _check_same(make, seed, shape, windows, stagger=False):
    """The windowed lookups converge to what a manager answering every key
    at once gives; so does the unwindowed one when keys resolve together.
    Partial-tail keys answer at once (see _converge()); with them async too,
    the windowed lookups still match the unwindowed one."""

    def verdicts_for(scheduler, req_status):
        return _verdicts(
            req_status, scheduler, random.Random(f"{seed}/{shape}"), shape
        )

    expected = _converge(make, verdicts_for, sync=True)[0]
    if not stagger:
        assert _converge(make, verdicts_for, sync_tail=True)[0] == expected
        plain = _converge(make, verdicts_for)[0]
    for name in windows:
        got = _converge(
            make,
            verdicts_for,
            window=_WINDOWS[name],
            stagger=f"{seed}/{shape}/{name}" if stagger else None,
            sync_tail=True,
        )[0]
        assert got == expected, (name, shape, seed)
        if not stagger:
            got = _converge(make, verdicts_for, window=_WINDOWS[name])[0]
            assert got == plain, (name, shape, seed)
    return expected


@pytest.mark.parametrize("stagger", [False, True], ids=["together", "staggered"])
@pytest.mark.parametrize("layout", sorted(_LAYOUTS))
@pytest.mark.parametrize("seed", range(12))
def test_window_keeps_hit_and_junction(layout, seed, stagger):
    for shape in _SHAPES:
        _check_same(_LAYOUTS[layout], seed, shape, _WINDOWS, stagger)


def test_random_layouts_reach_non_trivial_results():
    """The shapes above are not all trivial misses."""
    hits = junctions = tails = 0
    for make in _LAYOUTS.values():
        for seed in range(12):
            for shape in _SHAPES:
                expected = _check_same(make, seed, shape, ("one",))
                hits += expected[0] > 0
                junctions += bool(expected[1])
                tails += expected[3] is not None
    assert hits >= 20
    assert junctions >= 20
    assert tails >= 3


def _fixed(verdict_of):
    """verdicts_for() from verdict_of(group_idx, chunk_idx) -> bool."""

    def verdicts_for(scheduler, req_status):
        return {
            key: LookupResult.HIT
            for g, state in enumerate(req_status.group_states)
            for idx, key in enumerate(state.offload_keys)
            if verdict_of(g, idx)
        }

    return verdicts_for


def _converge_preresolved(make, verdicts_for, window, preresolved_of):
    """Converge with the keys preresolved_of(group_idx, chunk_idx) already
    resolved, and every other asked key resolving in the next step."""
    scheduler, request, req_status = make()
    manager = _Manager(verdicts_for(scheduler, req_status), window)
    manager.resolved = {
        key
        for g, state in enumerate(req_status.group_states)
        for idx, key in enumerate(state.offload_keys)
        if preresolved_of(g, idx)
    }
    scheduler.manager = manager
    for _ in range(10_000):
        hit = scheduler._lookup(req_status, None, probe=_LookupProbe())
        if hit is not None:
            return hit, req_status.junction_boundary, request.shared_prefix_boundary
        manager.step()
    raise AssertionError("lookup did not converge")


def test_second_full_group_miss_with_the_first_deferred():
    """Two full groups; the second misses at once while the first is still
    confirming its prefix through the window."""
    make = _LAYOUTS["two_full_one_sliding"]
    verdicts_for = _fixed(lambda g, idx: g == 0 and idx < 10)
    expected = _converge(make, verdicts_for, sync=True)[0][:3]
    got = _converge_preresolved(
        make, verdicts_for, _WINDOWS["one"], lambda g, idx: g == 1
    )
    assert got == expected == (0, 0, 0)


def test_sparse_hit_resolved_before_the_prefix():
    """A sparse group resolved early must not pin the junction below the
    stored full-attention prefix while that prefix is still confirming."""
    make = _LAYOUTS["small_sliding"]
    window_a = 2  # 32 tokens in 16-token chunks
    verdicts_for = _fixed(
        lambda g, idx: g == 0 or (g == 1 and 10 - window_a <= idx < 10)
        or (g == 2 and idx == 9)
    )
    expected = _converge(make, verdicts_for, sync=True)[0][:3]
    assert 0 < expected[0] < expected[1]
    for name, window in _WINDOWS.items():
        got = _converge_preresolved(
            make, verdicts_for, window, lambda g, idx: g != 0 or idx < 7
        )
        assert got == expected, name


# A Muse-like prompt: 8192 tokens, 512 chunks per group.
_MUSE_TOKENS = 8192 + 1


@pytest.mark.parametrize("stagger", [False, True], ids=["together", "staggered"])
@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("seed", range(3))
def test_muse_like_layout_keeps_hit_and_junction(shape, seed, stagger):
    _check_same(
        lambda: _make(_muse_like_groups(), _MUSE_TOKENS),
        seed,
        shape,
        ("sixteen_to_1024",),
        stagger,
    )


@pytest.mark.parametrize("stored_tokens", [0, 1024, 4096, 8192])
def test_muse_like_layout_probes_fewer_keys(stored_tokens):
    """A prompt stored up to `stored_tokens`, with the sliding groups'
    windows before that point: the window cuts the distinct keys asked
    (each is one existence check on a slow tier)."""

    def verdicts_for(scheduler, req_status):
        verdicts = {}
        stored_chunks = stored_tokens // BLOCK_SIZE
        for group_idx, state in enumerate(req_status.group_states):
            window = scheduler.config.kv_group_configs[
                group_idx
            ].sliding_window_size_in_chunks
            for idx, key in enumerate(state.offload_keys):
                if idx >= stored_chunks:
                    continue
                if window is None or idx >= stored_chunks - window - 1:
                    verdicts[key] = LookupResult.HIT
        return verdicts

    make = lambda: _make(_muse_like_groups(), _MUSE_TOKENS)  # noqa: E731
    expected = _converge(make, verdicts_for, sync=True)[0]
    plain, _, plain_manager, _ = _converge(make, verdicts_for)
    windowed, rounds, windowed_manager, _ = _converge(
        make, verdicts_for, window=_WINDOWS["sixteen_to_1024"]
    )
    assert plain == windowed == expected
    plain_keys = len(plain_manager.distinct)
    windowed_keys = len(windowed_manager.distinct)
    if stored_tokens < 8192:
        assert windowed_keys < 0.7 * plain_keys, (windowed_keys, plain_keys)
    else:
        assert windowed_keys <= plain_keys
    assert rounds <= 16
    if stored_tokens:
        assert expected[0] > 0


def test_no_window_keeps_the_sparse_groups_in_the_first_round():
    """Without a window the sparse groups scan alongside the deferred
    full-attention groups, as before."""
    scheduler, _, req_status = _LAYOUTS["small_sliding"]()
    manager = _Manager({}, window=None)
    scheduler.manager = manager
    probe = _LookupProbe()
    assert scheduler._lookup(req_status, None, probe=probe) is None
    sparse_keys = {
        key
        for g in scheduler._sliding_window_groups
        for key in req_status.group_states[g].offload_keys
    }
    assert set(manager.asked) & sparse_keys
    assert not probe.lookup_window_active


def test_window_holds_the_sparse_groups_until_the_prefix_converges():
    scheduler, _, req_status = _LAYOUTS["small_sliding"]()
    full_keys = req_status.group_states[0].offload_keys
    manager = _Manager(
        dict.fromkeys(full_keys, LookupResult.HIT), window=_WINDOWS["one"]
    )
    scheduler.manager = manager
    sparse_keys = {
        key
        for g in scheduler._sliding_window_groups
        for key in req_status.group_states[g].offload_keys
    }
    probe = _LookupProbe()
    assert scheduler._lookup(req_status, None, probe=probe) is None
    assert probe.lookup_window_active
    assert not manager.distinct & sparse_keys
