# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for splitting one fs-tier job into parallel I/O tasks
(`blocks_per_io_task`).

The existing data-integrity and partial-failure tests from test_fs_tier.py are
re-run here against a tier that splits every job into slices of two blocks, so
the split path must keep exactly the same observable behaviour.
"""

import threading
import time

import pytest

import vllm.v1.kv_offload.tiering.fs.manager as manager_mod
from tests.v1.kv_offload.tiering.test_fs_tier import (
    _BLOCK_ELEMENTS,
    _MOCK_OFFLOADING_SPEC,
    _NUM_BLOCKS,
    _page_aligned_rand_tensor,
    _page_aligned_zero_tensor,
    _parent_ctx,
    drain,
    key,
    make_job,
)
from tests.v1.kv_offload.tiering.test_fs_tier import (
    test_batched_load_first_block_fails_marks_whole_batch as _t_first_fail,
)
from tests.v1.kv_offload.tiering.test_fs_tier import (
    test_batched_partial_load_failure_keeps_loaded_blocks as _t_partial,
)
from tests.v1.kv_offload.tiering.test_fs_tier import (
    test_failed_load_missing_file as _t_missing,
)
from tests.v1.kv_offload.tiering.test_fs_tier import (
    test_multi_block_job_partial_failure as _t_multi_partial,
)
from tests.v1.kv_offload.tiering.test_fs_tier import (
    test_store_load_data_integrity as _t_integrity,
)
from tests.v1.kv_offload.tiering.test_fs_tier import (
    test_store_reports_only_newly_written_blocks as _t_newly_written,
)
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
from vllm.v1.kv_offload.tiering.fs.manager import (
    FileSystemTierManager,
    _loaded_prefix,
    _split,
)

# Re-run the existing behavioural tests with the splitting `fs_tier` fixture
# defined below (pytest resolves fixtures from the collecting module).
test_split_store_load_data_integrity = _t_integrity
test_split_store_reports_only_newly_written_blocks = _t_newly_written
test_split_failed_load_missing_file = _t_missing
test_split_multi_block_job_partial_failure = _t_multi_partial
test_split_batched_partial_load_failure_keeps_loaded_blocks = _t_partial
test_split_batched_load_first_block_fails_marks_whole_batch = _t_first_fail


def _make_tier(tmp_path, per_task, n_threads=4, num_blocks=_NUM_BLOCKS, n_write=None):
    tensor = _page_aligned_zero_tensor(num_blocks, _BLOCK_ELEMENTS)
    tier = FileSystemTierManager(
        offloading_spec=_MOCK_OFFLOADING_SPEC,
        parent_ctx=_parent_ctx(memoryview(tensor.numpy())),
        tier_type="fs",
        root_dir=str(tmp_path),
        n_read_threads=n_threads,
        n_write_threads=n_threads if n_write is None else n_write,
        blocks_per_io_task=per_task,
    )
    return tier, tensor


@pytest.fixture
def fs_tier(tmp_path):
    tier, tensor = _make_tier(tmp_path, per_task=2)
    yield tier, tensor
    tier.shutdown()


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def test_split():
    assert _split(5, None) == [range(5)]
    assert _split(5, 5) == [range(5)]
    assert _split(5, 2) == [range(0, 2), range(2, 4), range(4, 5)]
    assert _split(0, 2) == [range(0)]


def test_loaded_prefix_stops_at_first_short_slice():
    slices = [range(0, 2), range(2, 4), range(4, 6)]
    assert _loaded_prefix([2, 2, 2], slices) == 6
    # Slice 1 failed after one block; slice 2 loaded fully but is not a prefix.
    assert _loaded_prefix([2, 1, 2], slices) == 3
    assert _loaded_prefix([0, 2, 2], slices) == 0
    # Empty slices (fewer keys than tasks) never cut the prefix.
    assert _loaded_prefix([1, 0, 0], [range(0, 1), range(1, 1), range(1, 1)]) == 1


@pytest.mark.parametrize("per_task", [0, -1])
def test_invalid_blocks_per_io_task_raises(tmp_path, per_task):
    with pytest.raises(ValueError, match="blocks_per_io_task"):
        _make_tier(tmp_path, per_task=per_task)


def test_factory_forwards_blocks_per_io_task(tmp_path):
    tensor = _page_aligned_zero_tensor(4, _BLOCK_ELEMENTS)
    tier = SecondaryTierFactory.create_secondary_tier(
        {
            "type": "fs",
            "root_dir": str(tmp_path),
            "n_read_threads": 1,
            "n_write_threads": 1,
            "blocks_per_io_task": 3,
        },
        _parent_ctx(memoryview(tensor.numpy())),
        _MOCK_OFFLOADING_SPEC,
    )
    try:
        assert isinstance(tier, FileSystemTierManager)
        assert tier._blocks_per_io_task == 3
    finally:
        tier.shutdown()


# ---------------------------------------------------------------------------
# Parallelism and materialization
# ---------------------------------------------------------------------------


def _store_all(tier, n):
    keys = [key(i) for i in range(n)]
    tier.submit_store(make_job(1, keys, list(range(n))))
    results = drain(tier)
    assert len(results) == 1 and results[0].success
    assert results[0].transfer_bytes == n * tier._block_size
    return keys


def test_one_load_job_runs_slices_on_several_threads(tmp_path, monkeypatch):
    """A single 8-block load with 2 blocks per task must overlap its slices on
    several I/O threads, not run them one after another."""
    tier, _ = _make_tier(tmp_path, per_task=2, n_threads=4)
    try:
        keys = _store_all(tier, _NUM_BLOCKS)

        real_load = manager_mod.batch_load_block
        lock = threading.Lock()
        active = 0
        peak = 0
        threads = set()

        def slow_load(paths, *args, **kwargs):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
                threads.add(threading.get_ident())
            try:
                time.sleep(0.2)
                return real_load(paths, *args, **kwargs)
            finally:
                with lock:
                    active -= 1

        monkeypatch.setattr(manager_mod, "batch_load_block", slow_load)
        start = time.monotonic()
        tier.submit_load(make_job(2, keys, list(range(_NUM_BLOCKS)), is_promotion=True))
        results = drain(tier)
        elapsed = time.monotonic() - start

        assert len(results) == 1 and results[0].success
        assert results[0].transfer_bytes == _NUM_BLOCKS * tier._block_size
        assert peak >= 2 and len(threads) >= 2
        # Four slices of 0.2 s each on four threads: well under the 0.8 s a
        # single thread would take.
        assert elapsed < 0.6
    finally:
        tier.shutdown()


def test_load_materializes_once_across_tasks(tmp_path, monkeypatch):
    tier, _ = _make_tier(tmp_path, per_task=1, n_threads=4)
    try:
        keys = _store_all(tier, 4)
        real = tier._materialize_under_lock
        calls = []

        def counting(job):
            calls.append(job.job_id)
            time.sleep(0.05)  # let the other tasks arrive and wait
            return real(job)

        monkeypatch.setattr(tier, "_materialize_under_lock", counting)
        tier.submit_load(make_job(2, keys, [0, 1, 2, 3], is_promotion=True))
        results = drain(tier)
        assert len(results) == 1 and results[0].success
        assert calls == [2]
    finally:
        tier.shutdown()


def test_unmaterialized_load_does_no_io(tmp_path, monkeypatch):
    """When materialization fails (e.g. the claim was cancelled), every task
    returns without reading, exactly like the single-task path."""
    tier, _ = _make_tier(tmp_path, per_task=1, n_threads=4)
    try:
        keys = _store_all(tier, 4)
        monkeypatch.setattr(tier, "_materialize_under_lock", lambda job: False)
        reads = []
        monkeypatch.setattr(
            manager_mod, "batch_load_block", lambda paths, *a, **k: reads.append(paths)
        )
        tier.submit_load(make_job(2, keys, [0, 1, 2, 3], is_promotion=True))
        results = drain(tier)
        assert len(results) == 1
        assert results[0].transfer_bytes is None
        assert reads == []
    finally:
        tier.shutdown()


def test_materialization_error_propagates_once(tmp_path, monkeypatch):
    tier, _ = _make_tier(tmp_path, per_task=1, n_threads=4)
    try:
        keys = _store_all(tier, 4)

        def boom(job):
            raise RuntimeError("alloc failed")

        monkeypatch.setattr(tier, "_materialize_under_lock", boom)
        tier.submit_load(make_job(2, keys, [0, 1, 2, 3], is_promotion=True))
        tier._pool.wait_idle()
        with pytest.raises(RuntimeError, match="alloc failed"):
            tier.get_finished_jobs()
    finally:
        tier.shutdown()


def test_load_with_more_tasks_than_materialized_keys(tmp_path, monkeypatch):
    """Materialization may return fewer keys than were requested; the extra
    tasks get empty slices and the job still loads every materialized key."""
    tier, tensor = _make_tier(tmp_path, per_task=1, n_threads=4)
    try:
        tensor[:] = _page_aligned_rand_tensor(_NUM_BLOCKS, _BLOCK_ELEMENTS)
        expected = tensor[:2].clone()
        keys = _store_all(tier, 4)
        tensor[:] = 0.0

        job = make_job(2, keys, [4, 5, 6, 7], is_promotion=True)
        real_alloc = job._alloc_fn

        def alloc_first_two(requested, positions, ctx):
            ks, cids = real_alloc(requested, positions, ctx)
            return list(ks)[:2], cids[:2]

        job._alloc_fn = alloc_first_two
        tier.submit_load(job)
        results = drain(tier)
        assert len(results) == 1 and results[0].success
        assert results[0].transfer_bytes == 2 * tier._block_size
        assert (tensor[4] == expected[0]).all() and (tensor[5] == expected[1]).all()
    finally:
        tier.shutdown()


def test_partial_failure_in_middle_slice_keeps_only_prefix(tmp_path):
    """Slices after a failed one may load fine, but only the unbroken prefix is
    reported as loaded (the contract of successful_keys is a prefix)."""
    tier, _ = _make_tier(tmp_path, per_task=2, n_threads=4)
    try:
        keys = _store_all(tier, 6)
        # Key index 3 is the second block of slice [2, 4).
        with open(tier.file_mapper.get_file_name(keys[3]), "wb") as f:
            f.write(b"x" * 10)
        tier.submit_load(make_job(2, keys, list(range(6)), is_promotion=True))
        results = drain(tier)
        assert len(results) == 1 and not results[0].success
        assert tuple(results[0].successful_keys) == tuple(keys[:3])
        assert results[0].transfer_bytes == 3 * tier._block_size
    finally:
        tier.shutdown()


def _spy_added(tier, monkeypatch):
    added = []
    real = tier._pool.add_tasks_to_current_job

    def spy(tasks):
        added.append(len(tasks))
        return real(tasks)

    monkeypatch.setattr(tier._pool, "add_tasks_to_current_job", spy)
    return added


def test_default_runs_each_job_as_one_task(tmp_path, monkeypatch):
    tier, _ = _make_tier(tmp_path, per_task=None, n_threads=4)
    try:
        keys = _store_all(tier, 4)
        added = _spy_added(tier, monkeypatch)
        tier.submit_load(make_job(2, keys, [0, 1, 2, 3], is_promotion=True))
        assert all(r.success for r in drain(tier))
        assert added == []
    finally:
        tier.shutdown()


def test_load_is_split_after_materialization(tmp_path, monkeypatch):
    tier, _ = _make_tier(tmp_path, per_task=2, n_threads=4)
    try:
        keys = _store_all(tier, 7)
        added = _spy_added(tier, monkeypatch)
        tier.submit_load(make_job(2, keys, list(range(7)), is_promotion=True))
        results = drain(tier)
        assert len(results) == 1 and results[0].success
        assert results[0].transfer_bytes == 7 * tier._block_size
        # Slices [0,2) [2,4) [4,6) [6,7): the first runs in the materializing
        # task, the other three are added to the job.
        assert added == [3]
    finally:
        tier.shutdown()


def test_waiting_materialization_holds_one_thread_only(tmp_path, monkeypatch):
    """A job blocked on materialization must not park the other I/O threads:
    an unrelated load still completes meanwhile."""
    tier, _ = _make_tier(tmp_path, per_task=1, n_threads=2)
    try:
        keys = _store_all(tier, 6)
        gate = threading.Event()
        real = tier._materialize_under_lock

        def blocked(job):
            if job.job_id == 2:
                gate.wait(10.0)
            return real(job)

        monkeypatch.setattr(tier, "_materialize_under_lock", blocked)
        tier.submit_load(make_job(2, keys[:4], [0, 1, 2, 3], is_promotion=True))
        tier.submit_load(make_job(3, keys[4:], [4, 5], is_promotion=True))
        deadline = time.monotonic() + 5.0
        done = []
        while time.monotonic() < deadline and 3 not in done:
            done += [r.job_id for r in tier.get_finished_jobs()]
            time.sleep(0.01)
        assert 3 in done and 2 not in done
        gate.set()
        done += [r.job_id for r in drain(tier)]
        assert 2 in done
    finally:
        gate.set()
        tier.shutdown()


def test_slices_after_a_failure_skip_their_io(tmp_path, monkeypatch):
    tier, _ = _make_tier(tmp_path, per_task=2, n_threads=1, n_write=0)
    try:
        keys = _store_all(tier, 8)
        with open(tier.file_mapper.get_file_name(keys[1]), "wb") as f:
            f.write(b"x" * 10)
        calls = []
        real_load = manager_mod.batch_load_block

        def spy(paths, *a, **k):
            calls.append(len(paths))
            return real_load(paths, *a, **k)

        monkeypatch.setattr(manager_mod, "batch_load_block", spy)
        tier.submit_load(make_job(2, keys, list(range(8)), is_promotion=True))
        results = drain(tier)
        assert len(results) == 1 and not results[0].success
        assert tuple(results[0].successful_keys) == (keys[0],)
        # One thread: slice 0 runs and fails first, the three queued slices
        # after it skip their reads.
        assert calls == [2]
    finally:
        tier.shutdown()


def test_failed_split_store_reports_no_count(tmp_path, monkeypatch):
    tier, _ = _make_tier(tmp_path, per_task=2, n_threads=1)
    try:
        real_store = manager_mod.batch_store_block
        n = {"calls": 0}

        def flaky(paths, *a, **k):
            n["calls"] += 1
            if n["calls"] == 1:
                raise OSError(28, "No space left on device")
            return real_store(paths, *a, **k)

        monkeypatch.setattr(manager_mod, "batch_store_block", flaky)
        keys = [key(i) for i in range(4)]
        tier.submit_store(make_job(1, keys, [0, 1, 2, 3]))
        results = drain(tier)
        assert len(results) == 1 and not results[0].success
        assert results[0].transfer_bytes is None
    finally:
        tier.shutdown()
