# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Observation of the lookup window: deferred rounds per request and the
window counters. None of it changes what a lookup returns."""

import contextlib
import time
from unittest.mock import patch

from tests.v1.kv_connector.unit.offloading_connector.test_prefix_window_hybrid import (  # noqa: E501
    _LAYOUTS,
    _WINDOWS,
    _Manager,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading import (
    scheduler as scheduler_module,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    _ConnectorMetricName,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    _LookupProbe,
)
from vllm.v1.kv_offload.base import LookupResult


def test_deferred_rounds_are_reported_on_resolve():
    """Each deferred get_num_new_matched_tokens counts one round; the count is
    observed once, when the lookup resolves, over the async-delay span."""
    scheduler, req_status, manager = _windowed(lambda g, i: False, None)
    manager.lock = contextlib.nullcontext()
    deferred = 0
    for _ in range(100):
        hit, _ = scheduler.get_num_new_matched_tokens(req_status.req, 0)
        scheduler._release_step()
        if hit is not None:
            break
        deferred += 1
        manager.step()
    else:
        raise AssertionError("lookup did not converge")
    assert hit == 0 and deferred >= 1
    reduced = scheduler._connector_stats.reduce()
    name = _ConnectorMetricName.LOOKUP_DEFERRED_ROUNDS
    assert reduced[f"{name}_count"] == 1
    assert reduced[f"{name}_sum"] == deferred
    assert reduced[f"{_ConnectorMetricName.LOOKUP_ASYNC_DELAY}_count"] == 1
    assert req_status.deferred_lookup_rounds == 0
    # One gap after each deferred lookup; together they span the async delay.
    gap = _ConnectorMetricName.LOOKUP_ROUND_GAP
    assert reduced[f"{gap}_count"] == deferred
    assert reduced[f"{gap}_sum"] <= reduced[
        f"{_ConnectorMetricName.LOOKUP_ASYNC_DELAY}_sum"
    ] + 1e-6
    assert req_status.last_deferred_lookup_time is None


def _windowed(verdicts_of, window, preresolved_of=lambda g, i: False):
    scheduler, _, req_status = _LAYOUTS["small_sliding"]()
    verdicts = {
        key: LookupResult.HIT
        for g, state in enumerate(req_status.group_states)
        for i, key in enumerate(state.offload_keys)
        if verdicts_of(g, i)
    }
    manager = _Manager(verdicts, window)
    manager.resolved = {
        key
        for g, state in enumerate(req_status.group_states)
        for i, key in enumerate(state.offload_keys)
        if preresolved_of(g, i)
    }
    scheduler.manager = manager
    return scheduler, req_status, manager


def _lookup(scheduler, req_status):
    return scheduler._lookup(req_status, None, probe=_LookupProbe())


def _lost_counter(scheduler):
    values = scheduler._connector_stats._values
    return dict(values.get(_ConnectorMetricName.LOOKUP_PRIMARY_HITS_LOST, {}))


def _converge_after_losing(scheduler, req_status, manager, key):
    del manager.verdicts[key]
    for _ in range(100):
        manager.step()
        if _lookup(scheduler, req_status) is not None:
            return
    raise AssertionError("lookup did not converge")


def test_no_window_counts_lost_hits_only():
    """Without a window no window counter moves and nothing is logged, but
    lost primary hits are still counted: the control for a windowed run."""
    scheduler, req_status, manager = _windowed(
        lambda g, i: True, None, preresolved_of=lambda g, i: g == 0 and i < 6
    )
    stats = scheduler._window_stats
    full_keys = req_status.group_states[0].offload_keys
    with patch.object(scheduler_module.logger, "info") as info:
        assert _lookup(scheduler, req_status) is None
        assert full_keys[0] in stats.seen_hits[req_status.req.request_id]
        stats._last_log = time.monotonic() - stats.LOG_INTERVAL_S - 1
        _converge_after_losing(scheduler, req_status, manager, full_keys[2])
    assert not any(
        call.args and "Lookup window stats" in call.args[0]
        for call in info.call_args_list
    )
    assert not stats.in_use
    assert stats.windows == {"prefix": 0, "sparse": 0}
    assert stats.lost_primary_hits == {"hit_pending": 0, "miss": 1, "retry": 0}
    assert _lost_counter(scheduler) == {("miss",): 1}
    assert stats.seen_hits == {}


def test_window_counters_and_lost_primary_hits():
    # The first 6 full-attention chunks are primary hits from the start.
    scheduler, req_status, manager = _windowed(
        lambda g, i: True,
        _WINDOWS["one"],
        preresolved_of=lambda g, i: g == 0 and i < 6,
    )
    stats = scheduler._window_stats
    req_id = req_status.req.request_id
    full_keys = req_status.group_states[0].offload_keys

    assert _lookup(scheduler, req_status) is None
    assert stats.in_use and stats.windows["prefix"] == 1
    assert stats.cut["prefix"] == 1
    assert stats.sparse_held == 1
    assert full_keys[0] in stats.seen_hits[req_id]

    manager.step()
    assert _lookup(scheduler, req_status) is None

    # Chunk 2 leaves the primary tier before the next lookup.
    _converge_after_losing(scheduler, req_status, manager, full_keys[2])
    assert stats.lost_primary_hits == {"hit_pending": 0, "miss": 1, "retry": 0}
    assert _lost_counter(scheduler) == {("miss",): 1}
    assert req_id not in stats.seen_hits
    assert stats.resolved_requests == 1


def test_window_stats_log_once_a_minute():
    scheduler, req_status, manager = _windowed(lambda g, i: False, _WINDOWS["one"])
    stats = scheduler._window_stats
    with patch.object(scheduler_module.logger, "info") as info:
        assert _lookup(scheduler, req_status) is None
        manager.step()
        _lookup(scheduler, req_status)
        assert not any(
            call.args and "Lookup window stats" in call.args[0]
            for call in info.call_args_list
        )
        stats._last_log = time.monotonic() - stats.LOG_INTERVAL_S - 1
        manager.step()
        _lookup(scheduler, req_status)
        lines = [
            call
            for call in info.call_args_list
            if call.args and "Lookup window stats" in call.args[0]
        ]
    assert len(lines) == 1
    # Counters restart after each line.
    assert stats.windows == {"prefix": 0, "sparse": 0}


def test_finished_request_is_forgotten():
    scheduler, req_status, manager = _windowed(
        lambda g, i: True,
        _WINDOWS["one"],
        preresolved_of=lambda g, i: g == 0 and i < 6,
    )
    req_id = req_status.req.request_id
    _lookup(scheduler, req_status)
    manager.step()
    _lookup(scheduler, req_status)
    assert req_id in scheduler._window_stats.seen_hits
    scheduler._remove_request(req_id)
    assert req_id not in scheduler._window_stats.seen_hits


def test_hit_turning_pending_is_labeled_hit_pending():
    """A key that leaves the primary tier but keeps a secondary copy answers
    HIT_PENDING later; it is counted once, under hit_pending."""
    scheduler, req_status, manager = _windowed(
        lambda g, i: True,
        _WINDOWS["one"],
        preresolved_of=lambda g, i: g == 0 and i < 6,
    )
    stats = scheduler._window_stats
    full_keys = req_status.group_states[0].offload_keys
    _lookup(scheduler, req_status)
    manager.step()
    _lookup(scheduler, req_status)
    manager.verdicts[full_keys[1]] = LookupResult.HIT_PENDING
    for _ in range(3):
        manager.step()
        _lookup(scheduler, req_status)
    assert stats.lost_primary_hits["hit_pending"] == 1
    assert _lost_counter(scheduler).get(("hit_pending",)) == 1
