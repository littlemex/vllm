# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fs tier's prefix lookup window settings."""

import pytest

from tests.v1.kv_offload.tiering.test_fs_tier import (
    _BLOCK_ELEMENTS,
    _MOCK_OFFLOADING_SPEC,
    _page_aligned_zero_tensor,
    _parent_ctx,
)
from vllm.v1.kv_offload.base import ReqContext
from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager


def _tier(tmp_path, **kwargs):
    tensor = _page_aligned_zero_tensor(4, _BLOCK_ELEMENTS)
    return FileSystemTierManager(
        offloading_spec=_MOCK_OFFLOADING_SPEC,
        parent_ctx=_parent_ctx(memoryview(tensor.numpy())),
        tier_type="fs",
        root_dir=str(tmp_path),
        n_read_threads=1,
        n_write_threads=1,
        **kwargs,
    )


def test_window_is_off_by_default(tmp_path):
    tier = _tier(tmp_path)
    try:
        assert tier.prefix_lookup_window(0, ReqContext(req_id="r")) is None
        assert tier.prefix_lookup_window(500, ReqContext(req_id="r")) is None
    finally:
        tier.shutdown()


def test_window_grows_with_found_keys_up_to_the_maximum(tmp_path):
    tier = _tier(tmp_path, prefix_window_initial=16, prefix_window_max=128)
    try:
        ctx = ReqContext(req_id="r")
        assert tier.prefix_lookup_window(0, ctx) == 16
        assert tier.prefix_lookup_window(20, ctx) == 60
        assert tier.prefix_lookup_window(1000, ctx) == 128
    finally:
        tier.shutdown()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"prefix_window_initial": -1},
        {"prefix_window_initial": 64, "prefix_window_max": 32},
    ],
)
def test_invalid_window_settings_raise(tmp_path, kwargs):
    with pytest.raises(ValueError, match="prefix_window"):
        _tier(tmp_path, **kwargs)
