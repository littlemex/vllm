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


def _finish(gate, clock, tier, chunks, wait_s, req_id="m"):
    """A request plans `chunks` from `tier`, waits `wait_s`, gets them."""
    gate.on_plan(tier, req_id, chunks * gate.tokens_per_chunk)
    clock.t += wait_s
    gate.on_ready(tier, req_id)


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


def test_wait_runs_from_decision_until_the_chunks_are_readable():
    clock = _Clock()
    gate = _gate(clock)
    assert gate.should_load(0, "r")  # the request starts waiting here
    clock.t += 40.0  # waits for primary room
    gate.on_plan(0, "r", 100 * 128)
    clock.t += 6.0
    gate.on_load_submitted(0, "r", 100)
    assert gate.stats["load_gate_tier0_jobs_in_flight"] == 1
    clock.t += 4.0  # queued in the tier, then read
    gate.on_load_finished(0, "r", 100, wall_s=4.0, success=True)
    gate.on_ready(0, "r")
    assert gate.wait_s_per_request(0) == pytest.approx(50.0)
    stats = gate.stats
    assert stats["load_gate_tier0_tokens_per_request"] == pytest.approx(12800)
    assert stats["load_gate_tier0_chunks_per_job"] == pytest.approx(100)
    # The job's own wall time per chunk is logged but not decided on.
    assert stats["load_gate_tier0_job_s_per_chunk"] == pytest.approx(0.04)
    assert stats["load_gate_tier0_jobs_in_flight"] == 0
    assert stats["load_gate_tier0_open_waits"] == 0
    assert gate.wait_s_per_request(1) is None
    assert not gate._waits


def test_a_decision_without_a_plan_is_not_a_wait():
    clock = _Clock()
    gate = _gate(clock)
    assert gate.should_load(0, "r")
    assert gate.waiting_tiers("r") == []
    assert gate.stats["load_gate_tier0_open_waits"] == 0
    clock.t += 100.0
    gate.forget("r")  # the request never planned from the tier
    assert gate.wait_s_per_request(0) is None
    assert not gate._waits


def test_each_tier_has_its_own_wait():
    clock = _Clock()
    gate = _gate(clock)
    assert gate.should_load(0, "r")
    assert gate.should_load(1, "r")
    gate.on_plan(0, "r", 5 * 128)
    gate.on_plan(1, "r", 100 * 128)
    clock.t += 0.1
    gate.on_ready(0, "r")
    clock.t += 49.9
    gate.on_ready(1, "r")
    assert gate.wait_s_per_request(0) == pytest.approx(0.1)
    assert gate.wait_s_per_request(1) == pytest.approx(50.0)
    assert gate.stats["load_gate_tier0_tokens_per_request"] == pytest.approx(640)


def test_failed_promotion_counts_the_wait_with_nothing_loaded():
    clock = _Clock()
    gate = _gate(clock)
    assert gate.should_load(0, "r")
    gate.on_plan(0, "r", 10 * 128)
    clock.t += 7.0
    gate.on_abandoned(0, "r")
    assert gate.wait_s_per_request(0) == pytest.approx(7.0)
    stats = gate.stats
    assert stats["load_gate_tier0_tokens_per_request"] == 0
    assert stats["load_gate_tier0_abandoned"] == 1
    assert stats["load_gate_tier0_open_waits"] == 0


def test_request_finishing_while_waiting_is_abandoned():
    clock = _Clock()
    gate = _gate(clock)
    assert gate.should_load(0, "r")
    gate.on_plan(0, "r", 10 * 128)
    clock.t += 45.0  # e.g. the client gave up
    gate.forget("r")
    assert gate.wait_s_per_request(0) == pytest.approx(45.0)
    assert gate.stats["load_gate_tier0_abandoned"] == 1
    assert not gate._waits
    gate.on_ready(0, "r")  # late: ignored
    assert gate._tiers[0].wait_s.count == 1


def test_a_dropped_plan_pauses_the_wait_and_a_new_plan_resumes_it():
    clock = _Clock()
    gate = _gate(clock)
    assert gate.should_load(0, "r")
    gate.on_plan(0, "r", 10 * 128)
    clock.t += 2.0
    gate.on_plan_dropped("r")  # e.g. refused, retried smaller
    assert gate.stats["load_gate_tier0_open_waits"] == 0
    gate.on_ready(0, "r")  # no plan: cannot be ready
    assert gate.wait_s_per_request(0) is None
    gate.on_plan(0, "r", 6 * 128)
    clock.t += 3.0
    gate.on_ready(0, "r")
    assert gate.wait_s_per_request(0) == pytest.approx(5.0)
    assert gate.stats["load_gate_tier0_tokens_per_request"] == pytest.approx(768)


def test_a_dropped_plan_not_resumed_ends_when_dropped():
    """The request gave up and recomputed; its later lifetime is not a wait."""
    clock = _Clock()
    gate = _gate(clock)
    assert gate.should_load(0, "r")
    gate.on_plan(0, "r", 10 * 128)
    clock.t += 2.0
    gate.on_plan_dropped("r")
    clock.t += 600.0  # prefill and decode
    gate.forget("r")
    assert gate.wait_s_per_request(0) == pytest.approx(2.0)
    assert gate.stats["load_gate_tier0_abandoned"] == 1


def test_cancelled_jobs_are_not_counted_as_loads():
    clock = _Clock()
    gate = _gate(clock)
    gate.on_load_submitted(0, "r", 4)
    gate.on_load_finished(0, "r", 4, 1.0, True, materialized=False)
    stats = gate.stats
    assert "load_gate_tier0_job_s_per_chunk" not in stats
    assert stats["load_gate_tier0_jobs_in_flight"] == 0


def test_parallel_reads_do_not_hide_the_wait():
    """The flaw of dividing a job's wall time by its chunks: each job reads
    its 100 chunks in parallel in 0.14 s (0.0014 s/chunk), yet the requests
    wait 50 s for them. Recomputing 100 chunks takes 0.39 s, so the tier
    must be skipped."""
    clock = _Clock()
    gate = _gate(clock, probe_interval_s=1e9)
    _feed_steps(gate, clock, 8192, 0.25)  # 0.0039 s/chunk to recompute
    for i in range(16):
        assert gate.should_load(0, f"q{i}")
        gate.on_plan(0, f"q{i}", 100 * 128)
    clock.t += 49.86
    for i in range(16):
        gate.on_load_submitted(0, f"q{i}", 100)
    clock.t += 0.14
    for i in range(16):
        gate.on_load_finished(0, f"q{i}", 100, 0.14, True)
        gate.on_ready(0, f"q{i}")
    assert gate.stats["load_gate_tier0_job_s_per_chunk"] == pytest.approx(0.0014)
    assert gate.wait_s_per_request(0) == pytest.approx(50.0)
    assert gate.recompute_s_per_request(0) == pytest.approx(100 * 128 / 32768)
    gate._tiers[0].last_probe = clock.t
    assert not gate.should_load(0, "next")


def test_requests_still_waiting_count_before_they_finish():
    clock = _Clock()
    gate = _gate(clock, probe_interval_s=1e9)
    _feed_steps(gate, clock, 8192, 0.25)
    _finish(gate, clock, 0, chunks=10, wait_s=0.001, req_id="fast")
    assert gate.should_load(0, "a")
    gate.on_plan(0, "a", 10 * 128)  # never ready in this test
    clock.t += 10.0  # a's wait is already far above 10 chunks of recompute
    gate._tiers[0].last_probe = clock.t
    assert gate.wait_s_per_request(0) == pytest.approx(10.0)
    assert not gate.should_load(0, "b")
    assert gate.stats["load_gate_tier0_open_wait_age_s"] == pytest.approx(10.0)


def test_recompute_rate_is_total_tokens_over_total_time():
    clock = _Clock()
    gate = _gate(clock, half_life_s=1e9)
    # 8192 tokens in 0.25 s, then 8192 tokens in 1.75 s: 16384 / 2 s.
    gate.on_step(8192)
    clock.t += 0.25
    gate.on_step(8192)
    clock.t += 1.75
    gate.on_step(0)
    assert gate.recompute_s_per_token() == pytest.approx(2.0 / 16384)


def test_each_load_is_logged_when_asked(caplog):
    import logging

    clock = _Clock()
    gate = _gate(clock, log_each_load=True)
    with caplog.at_level(logging.INFO, logger="vllm.v1.kv_offload.tiering.load_gate"):
        assert gate.should_load(0, "r")
        gate.on_plan(0, "r", 8 * 128)
        gate.on_load_submitted(0, "r", 4)
        gate.on_load_submitted(0, "r", 4)
        clock.t += 2.0
        gate.on_load_finished(0, "r", 4, 2.0, True)
        gate.on_load_finished(0, "r", 4, 2.0, False)
        gate.on_ready(0, "r")
    lines = [r.getMessage() for r in caplog.records]
    jobs = [m for m in lines if m.startswith("Load gate job:")]
    waits = [m for m in lines if m.startswith("Load gate wait:")]
    assert len(jobs) == 2 and "chunks 4 wall 2.0000 s" in jobs[0]
    assert jobs[1].endswith("failed")
    assert len(waits) == 1
    assert "req r ready wait 2.0000 s, 1024 tokens past the cut" in waits[0]


def test_each_load_is_not_logged_by_default(caplog):
    import logging

    clock = _Clock()
    gate = _gate(clock)
    with caplog.at_level(logging.INFO, logger="vllm.v1.kv_offload.tiering.load_gate"):
        gate.on_load_submitted(0, "m", 8)
        gate.on_load_finished(0, "m", 8, 2.0, True)
        _finish(gate, clock, 0, chunks=8, wait_s=2.0)
    assert not caplog.records


def test_window_counters_reset_with_each_summary():
    clock = _Clock()
    gate = _gate(clock, stats_log_interval_s=60.0)
    _finish(gate, clock, 0, chunks=8, wait_s=5.0)
    gate.on_load_submitted(0, "m", 8)
    gate.on_load_finished(0, "m", 8, 1.0, True)
    stats = gate.stats
    assert stats["load_gate_tier0_window_requests"] == 1
    assert stats["load_gate_tier0_window_max_wait_s"] == pytest.approx(5.0)
    assert stats["load_gate_tier0_window_max_chunks_per_job"] == 8
    clock.t += 60.0
    gate.on_step(0)
    stats = gate.stats
    assert stats["load_gate_tier0_window_requests"] == 0
    assert stats["load_gate_tier0_window_jobs"] == 0


# ---------------------------------------------------------------------------
# Decisions
# ---------------------------------------------------------------------------


def _measured_gate(clock, load_s_per_chunk, **cfg):
    """Requests of 10 chunks that wait 10 x `load_s_per_chunk`."""
    gate = _gate(clock, **cfg)
    _feed_steps(gate, clock, 8192, 0.25)  # recompute 0.0039 s/chunk
    _finish(gate, clock, 0, 10, 10 * load_s_per_chunk)
    return gate


def test_loads_until_both_speeds_are_measured():
    clock = _Clock()
    gate = _gate(clock)
    assert gate.should_load(0, "r1")
    _finish(gate, clock, 0, 10, 100.0)  # very slow, but no step rate
    assert gate.should_load(0, "r2")


def test_fast_tier_is_loaded_slow_tier_is_recomputed():
    clock = _Clock()
    gate = _measured_gate(clock, load_s_per_chunk=0.001, probe_interval_s=1e9)
    assert gate.should_load(0, "fast")
    _finish(gate, clock, 0, 1000, 1000 * 0.5)  # tier now slow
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
    _finish(gate, clock, 0, 1000, 500.0)  # now slow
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
    assert "RECOMPUTE" in lines[0] and "s/request" in lines[0]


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
    # The test chunks are 16 tokens (positions_for).
    gate = _gate(clock, num_tiers=2, tokens_per_chunk=16, probe_interval_s=1e9)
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
    _finish(gate, clock, 0, 10, 10 * slow_s)
    _finish(gate, clock, 1, 10, 10 * fast_s)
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
    assert gate.recompute_s_per_chunk() == pytest.approx(16 / 8192)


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
    st = gate._tiers[0]
    assert gate.waiting_tiers("g4") == [0]
    assert st.open_count == 1
    clock.t += 2.5  # the request waits from its first lookup
    manager.on_schedule_end(end)
    manager.on_schedule_end(end)
    assert st.chunks_per_job.value == pytest.approx(3)
    assert st.jobs_in_flight == 0
    assert st.wait_s.count == 1
    assert st.wait_s.value == pytest.approx(2.5)
    # From the first promoted chunk to the end of the plan.
    assert st.tokens_per_request.value == pytest.approx(3 * 16)
    assert st.open_count == 0
    assert "g4" not in gate._waits


def test_tokens_past_the_cut_skip_the_resident_prefix(gated):
    manager, gate, clock, slow, fast = gated
    from tests.v1.kv_offload.conftest import positions_for

    keys = to_keys(range(4))
    ctx = ReqContext(req_id="g6")
    manager.on_new_request(ctx)
    positions = positions_for(keys)
    manager._gate_on_plan(
        "g6", [(0, keys[2]), (0, keys[3])], dict(zip(keys, positions))
    )
    # From the start of keys[2]'s chunk to the end of keys[3].
    expected = positions[3] - positions[2] + gate.tokens_per_chunk
    assert gate._waits["g6"][0].tokens_past_cut == expected


def test_refused_commit_pauses_the_wait(gated):
    manager, gate, clock, slow, fast = gated
    from tests.v1.kv_offload.conftest import positions_for

    keys = to_keys(range(2))
    for k in keys:
        slow.chunks[k] = True
    ctx = ReqContext(req_id="g7")
    manager.on_new_request(ctx)
    for k in keys:
        assert manager.lookup(k, ctx) is LookupResult.HIT_PENDING
    assert manager.commit_hits(keys, positions_for(keys), ctx) is not None
    assert gate.waiting_tiers("g7") == [0]
    clock.t += 1.0
    assert manager.commit_hits((), (), ctx) is None  # plan released
    assert gate.waiting_tiers("g7") == []
    manager.on_request_finished(ctx)
    assert gate._tiers[0].wait_s.value == pytest.approx(1.0)
    assert gate._tiers[0].abandoned == 1


def test_failed_submit_is_not_left_in_flight(gated):
    manager, gate, clock, slow, fast = gated
    keys = to_keys(range(2))
    for k in keys:
        slow.chunks[k] = True
    ctx = ReqContext(req_id="g5")
    manager.on_new_request(ctx)
    from tests.v1.kv_offload.conftest import positions_for

    for k in keys:
        assert manager.lookup(k, ctx) is LookupResult.HIT_PENDING
    assert manager.commit_hits(keys, positions_for(keys), ctx) is not None

    def boom(job):
        raise RuntimeError("submit failed")

    slow.submit_load = boom
    end = ScheduleEndContext(new_req_ids=[], preempted_req_ids=(), live_plan_req_ids=())
    with pytest.raises(RuntimeError):
        manager.on_schedule_end(end)
    st = gate._tiers[0]
    assert st.jobs_in_flight == 0
    assert st.abandoned == 1  # the request will not get these chunks
    assert "g5" not in gate._waits
