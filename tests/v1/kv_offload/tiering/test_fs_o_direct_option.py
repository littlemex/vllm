# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the fs tier's `use_o_direct` option."""

import pytest
import torch

import vllm.v1.kv_offload.tiering.fs.io as io_mod
from tests.v1.kv_offload.tiering.test_fs_tier import (
    _BLOCK_ELEMENTS,
    _MOCK_OFFLOADING_SPEC,
    _page_aligned_rand_tensor,
    _parent_ctx,
    drain,
    key,
    make_job,
)
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager

_PROBE = "vllm.v1.kv_offload.tiering.fs.manager.probe_o_direct"


def _tier(tmp_path, tensor, **kwargs):
    return FileSystemTierManager(
        offloading_spec=_MOCK_OFFLOADING_SPEC,
        parent_ctx=_parent_ctx(memoryview(tensor.numpy())),
        tier_type="fs",
        root_dir=str(tmp_path),
        n_read_threads=2,
        n_write_threads=2,
        **kwargs,
    )


@pytest.mark.parametrize("probe_result", [True, False])
def test_default_follows_probe(tmp_path, monkeypatch, probe_result):
    monkeypatch.setattr(_PROBE, lambda _dir: probe_result)
    tier = _tier(tmp_path, _page_aligned_rand_tensor(2, _BLOCK_ELEMENTS))
    try:
        assert tier._use_o_direct is probe_result
    finally:
        tier.shutdown()


def test_false_skips_probe_and_uses_buffered_io(tmp_path, monkeypatch):
    def no_probe(_dir):
        raise AssertionError("probe must not run when use_o_direct=False")

    monkeypatch.setattr(_PROBE, no_probe)
    seen = []
    real_load = io_mod.batch_load_block

    def spy_load(paths, view, offsets, block_size, use_o_direct=True):
        seen.append(use_o_direct)
        return real_load(paths, view, offsets, block_size, use_o_direct)

    monkeypatch.setattr(
        "vllm.v1.kv_offload.tiering.fs.manager.batch_load_block", spy_load
    )
    tensor = _page_aligned_rand_tensor(4, _BLOCK_ELEMENTS)
    tier = _tier(tmp_path, tensor, use_o_direct=False)
    try:
        assert tier._use_o_direct is False
        keys = [key(0), key(1)]
        expected = tensor[:2].clone()
        tier.submit_store(make_job(1, keys, [0, 1]))
        assert all(r.success for r in drain(tier))
        tensor[:2] = 0.0
        tier.submit_load(make_job(2, keys, [2, 3], is_promotion=True))
        assert all(r.success for r in drain(tier))
        assert seen == [False]
        for i, bid in enumerate([2, 3]):
            assert torch.allclose(tensor[bid], expected[i])
    finally:
        tier.shutdown()


def test_true_raises_when_unsupported(tmp_path, monkeypatch):
    monkeypatch.setattr(_PROBE, lambda _dir: False)
    with pytest.raises(ValueError, match="use_o_direct=True but"):
        _tier(tmp_path, _page_aligned_rand_tensor(2, _BLOCK_ELEMENTS), use_o_direct=True)


def test_true_when_supported(tmp_path, monkeypatch):
    monkeypatch.setattr(_PROBE, lambda _dir: True)
    tier = _tier(
        tmp_path, _page_aligned_rand_tensor(2, _BLOCK_ELEMENTS), use_o_direct=True
    )
    try:
        assert tier._use_o_direct is True
    finally:
        tier.shutdown()


def test_factory_forwards_use_o_direct(tmp_path, monkeypatch):
    monkeypatch.setattr(_PROBE, lambda _dir: True)
    tensor = _page_aligned_rand_tensor(2, _BLOCK_ELEMENTS)
    tier = SecondaryTierFactory.create_secondary_tier(
        {
            "type": "fs",
            "root_dir": str(tmp_path),
            "n_read_threads": 1,
            "n_write_threads": 1,
            "use_o_direct": False,
        },
        _parent_ctx(memoryview(tensor.numpy())),
        _MOCK_OFFLOADING_SPEC,
    )
    try:
        assert tier._use_o_direct is False
    finally:
        tier.shutdown()


@pytest.mark.parametrize("value", ["false", "true", 0, 1])
def test_non_boolean_values_are_rejected(tmp_path, monkeypatch, value):
    monkeypatch.setattr(_PROBE, lambda _dir: True)
    with pytest.raises(ValueError, match="must be None, True or False"):
        _tier(tmp_path, _page_aligned_rand_tensor(2, _BLOCK_ELEMENTS), use_o_direct=value)
