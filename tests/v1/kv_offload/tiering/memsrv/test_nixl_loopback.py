# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The NIXL data plane on one host (UCX over loopback): checks the real
agent calls the tier makes. EFA and bandwidth are tested on the cluster."""

import pytest
import torch

from tests.v1.kv_offload.tiering.memsrv.conftest import (
    CHUNK,
    fill,
    key,
    load_job,
    lookup_all,
    make_tier,
    primary,
    store_job,
    wait_results,
)
from vllm.v1.kv_offload.base import LookupResult

nixl = pytest.importorskip("nixl._api")

NIXL_UCX = ["--data-plane", "nixl", "--backend", "UCX", "--hugepages", "none"]


def test_nixl_roundtrip_exact_bytes(server):
    srv = server(data_plane=NIXL_UCX, num_slabs=2)
    ta, va = primary(16)
    tb, vb = primary(16)
    fill(ta, range(10), seed=7)
    a = make_tier(srv.endpoint, va, data_plane="nixl", backend="UCX",
                  max_descriptor_bytes=2 * CHUNK, request_bytes=4 * CHUNK)
    b = make_tier(srv.endpoint, vb, data_plane="nixl", backend="UCX")
    try:
        keys = [key(i) for i in range(10)]
        a.submit_store(store_job(1, keys, [9, 0, 1, 2, 3, 8, 7, 4, 5, 6]))
        assert wait_results(a, 1, timeout=30)[1].success
        assert lookup_all(b, keys) == [LookupResult.HIT] * 10
        b.submit_load(load_job(2, keys, list(range(10))))
        assert wait_results(b, 1, timeout=30)[2].success
        assert torch.equal(tb[:10], ta[[9, 0, 1, 2, 3, 8, 7, 4, 5, 6]])
    finally:
        a.shutdown()
        b.shutdown()
