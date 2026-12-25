# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the fs tier's capacity guard and out-of-engine evictor."""

import os
import time

import pytest

from vllm.v1.kv_offload.tiering.backpressure import (
    CapacityBackpressureDetector,
    DropStorePolicy,
)
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
from vllm.v1.kv_offload.tiering.fs import evictor

# ---------------------------------------------------------------------------
# CapacityBackpressureDetector
# ---------------------------------------------------------------------------


class _Usage:
    def __init__(self, value: float):
        self.value = value
        self.calls = 0

    def __call__(self, path: str) -> float:
        self.calls += 1
        return self.value


def _detector(usage: _Usage, **kw) -> CapacityBackpressureDetector:
    return CapacityBackpressureDetector(
        path="/nonexistent/tier/root", usage_fn=usage, start=False, **kw
    )


def test_pressure_turns_on_at_high_and_off_below_low():
    usage = _Usage(0.5)
    det = _detector(usage, high_usage=0.9, low_usage=0.8)
    det.sample()
    assert not det.is_under_pressure()
    assert det.should_store(4)

    usage.value = 0.9
    det.sample()
    assert det.is_under_pressure()
    assert not det.should_store(4)

    # Between the watermarks the state holds (hysteresis).
    usage.value = 0.85
    det.sample()
    assert det.is_under_pressure()

    usage.value = 0.79
    det.sample()
    assert not det.is_under_pressure()
    assert det.should_store(4)


def test_dropped_stores_are_counted():
    usage = _Usage(0.95)
    det = _detector(usage)
    det.sample()
    assert not det.should_store(3)
    assert not det.should_store(5)
    assert det.policy.pop_stores_dropped() == (2, 8)


def test_default_policy_is_drop_store():
    det = _detector(_Usage(0.0))
    assert isinstance(det.policy, DropStorePolicy)


def test_stat_failure_keeps_last_state():
    usage = _Usage(0.95)
    det = _detector(usage)
    det.sample()
    assert det.is_under_pressure()

    def boom(path):
        raise OSError("stale handle")

    det._usage_fn = boom
    det.sample()
    assert det.is_under_pressure()
    assert det.stats["capacity_sample_errors"] == 1


@pytest.mark.parametrize(
    "high,low", [(0.8, 0.9), (0.0, 0.0), (1.1, 0.5), (0.9, -0.1)]
)
def test_rejects_bad_watermarks(high, low):
    with pytest.raises(ValueError):
        _detector(_Usage(0.0), high_usage=high, low_usage=low)


def test_store_failure_triggers_immediate_sample(tmp_path):
    usage = _Usage(0.1)
    det = CapacityBackpressureDetector(
        path=str(tmp_path), usage_fn=usage, poll_interval_s=60.0
    )
    try:
        assert not det.is_under_pressure()
        usage.value = 0.99
        det.on_store_failed()
        deadline = time.monotonic() + 5.0
        while not det.is_under_pressure() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert det.is_under_pressure()
    finally:
        det.close()


def test_sampling_thread_uses_nearest_existing_path(tmp_path):
    seen = []

    def usage_fn(path):
        seen.append(path)
        return 0.0

    det = CapacityBackpressureDetector(
        path=str(tmp_path / "not" / "yet" / "created"),
        usage_fn=usage_fn,
        poll_interval_s=60.0,
    )
    det.close()
    assert seen and seen[0] == str(tmp_path)


def test_factory_builds_capacity_detector(tmp_path, monkeypatch):
    captured = {}

    class _Tier:
        def __init__(self, backpressure_detector=None, **kwargs):
            captured["detector"] = backpressure_detector

    monkeypatch.setattr(
        SecondaryTierFactory, "get_tier_class", classmethod(lambda cls, cfg: _Tier)
    )
    SecondaryTierFactory.create_secondary_tier(
        {
            "type": "fs",
            "root_dir": str(tmp_path),
            "backpressure": {
                "backpressure_cls": "CapacityBackpressureDetector",
                "path": str(tmp_path),
                "high_usage": 0.95,
                "low_usage": 0.9,
                "poll_interval_s": 60.0,
            },
        },
        parent_ctx=None,
        offloading_spec=None,
    )
    det = captured["detector"]
    try:
        assert isinstance(det, CapacityBackpressureDetector)
        assert isinstance(det.policy, DropStorePolicy)
    finally:
        det.close()


# ---------------------------------------------------------------------------
# evictor
# ---------------------------------------------------------------------------


def _block(root, name, size, recency):
    d = root / "base_r0" / name[:3] / f"{name[3:5]}_g0"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{name}.bin"
    path.write_bytes(b"x" * size)
    os.utime(path, (recency, recency))
    return path


def test_scan_finds_blocks_and_stale_tmps_only(tmp_path):
    now = 10_000.0
    b = _block(tmp_path, "aaaaaa", 10, now - 5)
    fresh_tmp = b.parent / ("aaaaab.bin_" + "0" * 32 + ".tmp")
    fresh_tmp.write_bytes(b"t")
    os.utime(fresh_tmp, (now - 1, now - 1))
    stale_tmp = b.parent / ("aaaaac.bin_" + "1" * 32 + ".tmp")
    stale_tmp.write_bytes(b"t")
    os.utime(stale_tmp, (now - 1000, now - 1000))
    other = tmp_path / "base_r0" / "config.json"
    other.write_text("{}")

    blocks, tmps = evictor.scan([str(tmp_path)], tmp_grace_s=600, now=now)
    assert [e.path for e in blocks] == [str(b)]
    assert tmps == [str(stale_tmp)]


def test_select_victims_takes_least_recent_first():
    entries = [
        evictor.FileEntry("new", 10, 300.0),
        evictor.FileEntry("old", 10, 100.0),
        evictor.FileEntry("mid", 10, 200.0),
    ]
    assert [e.path for e in evictor.select_victims(entries, 15)] == ["old", "mid"]
    assert evictor.select_victims(entries, 0) == []


def test_run_cycle_evicts_down_to_low_watermark(tmp_path):
    now = time.time()
    paths = [_block(tmp_path, f"{i:06x}", 100, now - 100 + i) for i in range(10)]
    # 10 blocks of 100 bytes on a 1000-byte filesystem.
    state = {"used": 1000}

    def usage_fn(path):
        return state["used"] / 1000

    def remove_fn(path):
        size = os.path.getsize(path)
        os.remove(path)
        state["used"] -= size

    report = evictor.run_cycle(
        [str(tmp_path)],
        high_usage=0.9,
        low_usage=0.6,
        tmp_grace_s=600,
        usage_fn=usage_fn,
        size_fn=lambda p: 1000,
        remove_fn=remove_fn,
    )
    assert report.evicted_files == 4
    assert report.usage_after == pytest.approx(0.6)
    # The four oldest are gone, the rest remain.
    assert [p.exists() for p in paths] == [False] * 4 + [True] * 6


def test_run_cycle_below_high_watermark_keeps_blocks(tmp_path):
    p = _block(tmp_path, "abcdef", 10, time.time())
    report = evictor.run_cycle(
        [str(tmp_path)],
        high_usage=0.9,
        low_usage=0.8,
        tmp_grace_s=600,
        usage_fn=lambda path: 0.5,
        size_fn=lambda path: 1000,
    )
    assert report.evicted_files == 0
    assert p.exists()


def test_run_cycle_dry_run_deletes_nothing(tmp_path):
    p = _block(tmp_path, "abcdef", 10, time.time() - 50)
    report = evictor.run_cycle(
        [str(tmp_path)],
        high_usage=0.5,
        low_usage=0.1,
        tmp_grace_s=600,
        dry_run=True,
        usage_fn=lambda path: 0.99,
        size_fn=lambda path: 1000,
    )
    assert report.evicted_files == 1
    assert p.exists()


def test_cli_rejects_missing_root(tmp_path):
    with pytest.raises(SystemExit):
        evictor.main(["--root-dir", str(tmp_path / "missing"), "--once"])


def test_cli_once(tmp_path):
    _block(tmp_path, "abcdef", 10, time.time())
    status = tmp_path / "status.json"
    assert (
        evictor.main(
            [
                "--root-dir",
                str(tmp_path),
                "--once",
                "--high-usage",
                "1.0",
                "--low-usage",
                "1.0",
                "--status-file",
                str(status),
            ]
        )
        == 0
    )
    assert status.exists()


# ---------------------------------------------------------------------------
# Review follow-ups
# ---------------------------------------------------------------------------


def test_filesystem_usage_counts_inodes(monkeypatch):
    from vllm.v1.kv_offload.tiering import backpressure

    class _St:
        f_blocks, f_bavail, f_files, f_favail = 100, 90, 100, 2

    monkeypatch.setattr(backpressure.os, "statvfs", lambda p: _St())
    assert backpressure.filesystem_usage("/x") == pytest.approx(0.98)
    monkeypatch.setattr(evictor.os, "statvfs", lambda p: _St())
    assert evictor.filesystem_usage("/x") == pytest.approx(0.98)


def test_constructor_does_not_sample_synchronously(tmp_path):
    import threading

    gate = threading.Event()
    calls = []

    def slow_usage(path):
        calls.append(path)
        gate.wait(5.0)
        return 0.99

    det = CapacityBackpressureDetector(
        path=str(tmp_path), usage_fn=slow_usage, poll_interval_s=60.0
    )
    try:
        # Construction returned while the first sample is still blocked.
        assert not det.is_under_pressure()
    finally:
        gate.set()
        det.close()


def test_device_change_is_a_sample_error(tmp_path, monkeypatch):
    det = CapacityBackpressureDetector(
        path=str(tmp_path), usage_fn=lambda p: 0.95, start=False
    )
    det.sample()
    assert det.is_under_pressure()
    real_stat = os.stat

    class _Moved:
        def __init__(self, st):
            self.st_dev = st.st_dev + 1

    monkeypatch.setattr(
        "vllm.v1.kv_offload.tiering.backpressure.os.stat",
        lambda p, *a, **k: _Moved(real_stat(p)),
    )
    det._usage_fn = lambda p: 0.10  # would clear pressure if it were read
    det.sample()
    assert det.is_under_pressure()
    assert det.stats["capacity_sample_errors"] == 1


def test_scan_ignores_files_outside_the_tier_layout(tmp_path):
    good = _block(tmp_path, "abcdef01", 10, 100.0)
    (tmp_path / "cafe.bin").write_bytes(b"x")
    wrong = tmp_path / "base_r0" / "abc" / "de_g0" / "ffffff.bin"
    wrong.write_bytes(b"x")  # hash does not start with the directory prefix
    other_dir = tmp_path / "data" / "0.bin"
    other_dir.parent.mkdir()
    other_dir.write_bytes(b"x")
    blocks, _ = evictor.scan([str(tmp_path)], tmp_grace_s=600, now=1000.0)
    assert [e.path for e in blocks] == [str(good)]


def test_undeletable_files_are_skipped_not_retried(tmp_path):
    now = time.time()
    paths = [_block(tmp_path, f"{i:06x}", 100, now - 100 + i) for i in range(6)]
    state = {"used": 600}
    stuck = {str(paths[0]), str(paths[1])}

    def remove_fn(path):
        if path in stuck:
            raise PermissionError(1, "Operation not permitted", path)
        state["used"] -= os.path.getsize(path)
        os.remove(path)

    report = evictor.run_cycle(
        [str(tmp_path)],
        high_usage=0.5,
        low_usage=0.4,
        tmp_grace_s=600,
        usage_fn=lambda p: state["used"] / 1000,
        size_fn=lambda p: 1000,
        remove_fn=remove_fn,
    )
    # 200 bytes had to go; the two oldest cannot be deleted, so the next two
    # are removed instead.
    assert report.evicted_files == 2
    assert [p.exists() for p in paths] == [True, True, False, False, True, True]
    assert not report.target_unreachable


def test_unreachable_target_is_reported(tmp_path):
    _block(tmp_path, "abcdef", 100, time.time())
    report = evictor.run_cycle(
        [str(tmp_path)],
        high_usage=0.8,
        low_usage=0.7,
        tmp_grace_s=600,
        usage_fn=lambda p: 0.95,  # foreign data keeps it full
        size_fn=lambda p: 1000,
    )
    assert report.evicted_files == 1
    assert report.target_unreachable


def test_below_high_lists_nothing_unless_sweeping(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        evictor, "scan", lambda *a, **k: (calls.append(1), ([], []))[1]
    )
    kw = dict(high_usage=0.9, low_usage=0.8, tmp_grace_s=600,
              usage_fn=lambda p: 0.1, size_fn=lambda p: 1000)
    evictor.run_cycle([str(tmp_path)], **kw)
    assert calls == []
    evictor.run_cycle([str(tmp_path)], sweep_tmps=True, **kw)
    assert calls == [1]


def test_stale_tmps_are_removed_before_measuring(tmp_path):
    now = time.time()
    b = _block(tmp_path, "abcdef", 100, now)
    tmp = b.parent / ("abcdee.bin_" + "2" * 32 + ".tmp")
    tmp.write_bytes(b"t" * 300)
    os.utime(tmp, (now - 10_000, now - 10_000))
    state = {"used": 950}

    def remove_fn(path):
        state["used"] -= os.path.getsize(path)
        os.remove(path)

    report = evictor.run_cycle(
        [str(tmp_path)],
        high_usage=0.9,
        low_usage=0.7,
        tmp_grace_s=600,
        usage_fn=lambda p: state["used"] / 1000,
        size_fn=lambda p: 1000,
        remove_fn=remove_fn,
    )
    assert report.removed_tmp_files == 1
    assert report.evicted_files == 0  # the temporary alone brought it to 0.65
    assert b.exists()


def test_status_write_failure_does_not_stop_the_evictor(tmp_path):
    _block(tmp_path, "abcdef", 10, time.time())
    bad_status = tmp_path / "no" / "such" / "dir" / "status.json"
    assert (
        evictor.main(
            ["--root-dir", str(tmp_path), "--once", "--high-usage", "1.0",
             "--low-usage", "1.0", "--status-file", str(bad_status)]
        )
        == 0
    )


def test_cli_once_returns_nonzero_on_failed_cycle(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise OSError("gone")

    monkeypatch.setattr(evictor, "run_cycle", boom)
    assert evictor.main(["--root-dir", str(tmp_path), "--once"]) == 1


@pytest.mark.parametrize("flag,value", [("--interval-s", "0"),
                                        ("--tmp-sweep-every", "0")])
def test_cli_rejects_bad_intervals(tmp_path, flag, value):
    with pytest.raises(SystemExit):
        evictor.main(["--root-dir", str(tmp_path), "--once", flag, value])
