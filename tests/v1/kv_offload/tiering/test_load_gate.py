# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the load-or-recompute gate."""

import pytest

from tests.v1.kv_offload.tiering.test_tiering_offloading import (
    _MOCK_OFFLOADING_SPEC,
    _mock_mmap_region,
    _parent_ctx,
    to_keys,
)
from vllm.v1.kv_offload.base import LookupResult, ReqContext, ScheduleEndContext
from vllm.v1.kv_offload.tiering.example.manager import ExampleSecondaryTierManager
from vllm.v1.kv_offload.tiering.load_gate import (
    DecayingMean,
    LoadGate,
    LoadGateConfig,
)
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)


class _Clock:
    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


def _gate(clock, num_tiers=2, tokens_per_chunk=128, **cfg) -> LoadGate:
    base = dict(enabled=True, min_load_samples=1, min_step_samples=1)
    base.update(cfg)
    return LoadGate(num_tiers, tokens_per_chunk, LoadGateConfig(**base), clock=clock)


def _feed_steps(gate, clock, tokens, step_s, n=5):
    for _ in range(n):
        gate.on_step(tokens)
        clock.t += step_s
    gate.on_step(tokens)


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


def test_decaying_mean_halves_old_weight():
    m = DecayingMean(half_life_s=10.0)
    m.add(0.0, now=0.0)
    m.add(1.0, now=10.0)  # the first sample now weighs 0.5
    assert m.value == pytest.approx(1.0 / 1.5)


def test_recompute_rate_from_busy_steps_only():
    clock = _Clock()
    gate = _gate(clock, min_step_tokens=256, max_step_gap_s=2.0)
    # 8192 tokens per 0.25 s step = 32768 tokens/s.
    _feed_steps(gate, clock, 8192, 0.25)
    assert gate.recompute_s_per_chunk() == pytest.approx(128 / 32768)
    # An idle gap and a near-empty step are not samples.
    clock.t += 30.0
    gate.on_step(8192)
    clock.t += 0.25
    gate.on_step(10)
    clock.t += 0.25
    gate.on_step(8192)
    assert gate.recompute_s_per_chunk() == pytest.approx(128 / 32768)


def test_load_time_per_chunk_is_wall_over_chunks():
    clock = _Clock()
    gate = _gate(clock)
    gate.on_load_finished(0, num_chunks=100, wall_s=4.0, success=True)
    assert gate.load_s_per_chunk(0) == pytest.approx(0.04)
    assert gate.load_s_per_chunk(1) is None


# ---------------------------------------------------------------------------
# Decisions
# ---------------------------------------------------------------------------


def _measured_gate(clock, load_s_per_chunk, **cfg):
    gate = _gate(clock, **cfg)
    _feed_steps(gate, clock, 8192, 0.25)  # recompute 0.0039 s/chunk
    gate.on_load_finished(0, 10, 10 * load_s_per_chunk, True)
    return gate


def test_loads_until_both_speeds_are_measured():
    clock = _Clock()
    gate = _gate(clock)
    assert gate.should_load(0, "r1")
    gate.on_load_finished(0, 10, 100.0, True)  # very slow, but no step rate
    assert gate.should_load(0, "r2")


def test_fast_tier_is_loaded_slow_tier_is_recomputed():
    clock = _Clock()
    gate = _measured_gate(clock, load_s_per_chunk=0.001, probe_interval_s=1e9)
    assert gate.should_load(0, "fast")
    gate.on_load_finished(0, 1000, 1000 * 0.5, True)  # tier now slow
    gate._tiers[0].last_probe = clock.t  # no probe due
    assert not gate.should_load(0, "slow")


def test_margin_is_the_only_threshold():
    clock = _Clock()
    recompute = 128 / 32768
    gate = _measured_gate(clock, load_s_per_chunk=recompute * 0.8, margin=1.0)
    assert gate.should_load(0, "a")
    gate = _measured_gate(
        clock, load_s_per_chunk=recompute * 0.8, margin=1.5, probe_interval_s=1e9
    )
    gate._tiers[0].last_probe = clock.t
    assert not gate.should_load(0, "b")


def test_decision_is_sticky_per_request_and_forgotten_at_finish():
    clock = _Clock()
    gate = _measured_gate(clock, load_s_per_chunk=0.001, probe_interval_s=1e9)
    assert gate.should_load(0, "r")
    gate.on_load_finished(0, 1000, 500.0, True)  # now slow
    gate._tiers[0].last_probe = clock.t
    assert gate.should_load(0, "r")  # same request keeps its decision
    gate.forget("r")
    assert not gate.should_load(0, "r")


def test_skipped_tier_is_probed_once_per_interval():
    clock = _Clock()
    gate = _measured_gate(clock, load_s_per_chunk=1.0, probe_interval_s=10.0)
    assert gate.should_load(0, "p1")  # first one probes
    assert not gate.should_load(0, "p2")
    clock.t += 10.0
    assert gate.should_load(0, "p3")
    assert not gate.should_load(0, "p4")
    stats = gate.stats
    assert stats["load_gate_tier0_probes"] == 2
    assert stats["load_gate_tier0_skips"] == 2


def test_shadow_counts_but_always_loads():
    clock = _Clock()
    gate = _measured_gate(
        clock, load_s_per_chunk=1.0, shadow=True, probe_interval_s=1e9
    )
    gate._tiers[0].last_probe = clock.t
    assert gate.should_load(0, "s")
    assert gate.stats["load_gate_tier0_skips"] == 1


def test_disabled_gate_always_loads():
    clock = _Clock()
    gate = _measured_gate(clock, load_s_per_chunk=1.0, enabled=False)
    assert gate.should_load(0, "d")


def test_verdict_changes_are_logged(caplog):
    import logging

    clock = _Clock()
    gate = _measured_gate(clock, load_s_per_chunk=1.0, probe_interval_s=1e9)
    gate._tiers[0].last_probe = clock.t
    with caplog.at_level(logging.INFO, logger="vllm.v1.kv_offload.tiering.load_gate"):
        gate.should_load(0, "x")
        gate.should_load(0, "y")  # same verdict: not logged again
    lines = [r.getMessage() for r in caplog.records if "Load gate" in r.getMessage()]
    assert len(lines) == 1
    assert "RECOMPUTE" in lines[0] and "s/chunk" in lines[0]


def test_stats_summary_is_logged_at_most_once_per_interval(caplog):
    import logging

    clock = _Clock()
    gate = _measured_gate(
        clock, load_s_per_chunk=1.0, probe_interval_s=1e9, stats_log_interval_s=60.0
    )
    gate._tiers[0].last_probe = clock.t
    gate.should_load(0, "x")  # one skip
    with caplog.at_level(logging.INFO, logger="vllm.v1.kv_offload.tiering.load_gate"):
        clock.t += 60.0
        gate.on_step(0)
        clock.t += 1.0
        gate.on_step(0)  # within the interval: not logged again
    lines = [r.getMessage() for r in caplog.records if "Load gate stats" in r.getMessage()]
    assert len(lines) == 1
    assert "load_gate_tier0_skips=1" in lines[0]


def test_stats_summary_can_be_disabled(caplog):
    import logging

    clock = _Clock()
    gate = _measured_gate(clock, load_s_per_chunk=1.0, stats_log_interval_s=0)
    gate.should_load(0, "x")
    with caplog.at_level(logging.INFO, logger="vllm.v1.kv_offload.tiering.load_gate"):
        clock.t += 1e6
        gate.on_step(0)
    assert not [r for r in caplog.records if "Load gate stats" in r.getMessage()]


@pytest.mark.parametrize(
    "cfg", [{"margin": 0}, {"probe_interval_s": 0}, {"no_such_key": 1}, {"stats_log_interval_s": -1}]
)
def test_config_validation(cfg):
    with pytest.raises((ValueError, TypeError)):
        LoadGateConfig.from_dict(cfg)


def test_config_defaults_to_disabled():
    assert LoadGateConfig.from_dict(None).enabled is False


# ---------------------------------------------------------------------------
# Wiring into TieringOffloadingManager
# ---------------------------------------------------------------------------


@pytest.fixture
def gated(manager_lock):
    region = _mock_mmap_region(8)
    primary = CPUPrimaryTierOffloadingManager(num_chunks=8, mmap_region=region)
    parent_ctx = _parent_ctx(region.create_kv_memoryview(), manager_lock)
    slow = ExampleSecondaryTierManager(
        offloading_spec=_MOCK_OFFLOADING_SPEC, parent_ctx=parent_ctx, tier_type="slow"
    )
    fast = ExampleSecondaryTierManager(
        offloading_spec=_MOCK_OFFLOADING_SPEC, parent_ctx=parent_ctx, tier_type="fast"
    )
    clock = _Clock()
    gate = _gate(clock, num_tiers=2, probe_interval_s=1e9)
    manager = TieringOffloadingManager(
        lock=manager_lock,
        primary_tier=primary,
        secondary_tiers=[slow, fast],
        load_gate=gate,
    )
    yield manager, gate, clock, slow, fast
    manager.shutdown()


def _measure(gate, clock, slow_s, fast_s):
    _feed_steps(gate, clock, 8192, 0.25)
    gate.on_load_finished(0, 10, 10 * slow_s, True)
    gate.on_load_finished(1, 10, 10 * fast_s, True)
    for st in gate._tiers:
        st.last_probe = clock.t


def test_lookup_skips_a_slow_tier_and_uses_the_next(gated):
    manager, gate, clock, slow, fast = gated
    _measure(gate, clock, slow_s=1.0, fast_s=0.0001)
    keys = to_keys(range(2))
    slow.chunks[keys[0]] = True  # only in the slow tier
    slow.chunks[keys[1]] = True
    fast.chunks[keys[1]] = True  # also in the fast tier
    ctx = ReqContext(req_id="g1")
    manager.on_new_request(ctx)
    assert manager.lookup(keys[0], ctx) is LookupResult.MISS
    assert manager.lookup(keys[1], ctx) is LookupResult.HIT_PENDING


def test_lookup_without_measurements_behaves_as_before(gated):
    manager, gate, clock, slow, fast = gated
    key = to_keys([7])[0]
    slow.chunks[key] = True
    ctx = ReqContext(req_id="g2")
    manager.on_new_request(ctx)
    assert manager.lookup(key, ctx) is LookupResult.HIT_PENDING


def test_schedule_end_feeds_the_recompute_rate(gated):
    manager, gate, clock, slow, fast = gated
    for _ in range(3):
        manager.on_schedule_end(
            ScheduleEndContext(
                new_req_ids=[],
                preempted_req_ids=(),
                live_plan_req_ids=(),
                num_scheduled_tokens=4096,
            )
        )
        clock.t += 0.5
    assert gate.recompute_s_per_chunk() == pytest.approx(128 / 8192)


def test_finished_request_forgets_its_decisions(gated):
    manager, gate, clock, slow, fast = gated
    _measure(gate, clock, slow_s=1.0, fast_s=0.0001)
    key = to_keys([3])[0]
    slow.chunks[key] = True
    ctx = ReqContext(req_id="g3")
    manager.on_new_request(ctx)
    manager.lookup(key, ctx)
    assert "g3" in gate._decisions
    manager.on_request_finished(ctx)
    assert "g3" not in gate._decisions


def test_completed_promotion_records_its_load_time(gated):
    manager, gate, clock, slow, fast = gated
    keys = to_keys(range(3))
    for k in keys:
        slow.chunks[k] = True
    ctx = ReqContext(req_id="g4")
    manager.on_new_request(ctx)
    from tests.v1.kv_offload.conftest import positions_for

    for k in keys:
        assert manager.lookup(k, ctx) is LookupResult.HIT_PENDING
    assert manager.commit_hits(keys, positions_for(keys), ctx) is not None
    end = ScheduleEndContext(new_req_ids=[], preempted_req_ids=(), live_plan_req_ids=())
    manager.on_schedule_end(end)
    manager.on_schedule_end(end)
    assert gate._tiers[0].load_s_per_chunk.count == 1
