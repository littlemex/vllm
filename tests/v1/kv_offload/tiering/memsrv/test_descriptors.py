# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import numpy as np

from vllm.v1.kv_offload.tiering.memsrv.descriptors import build_requests

S = 10


def build(local_slots, slabs, remote_slots, **kw):
    kw.setdefault("segment_bytes", 1 << 30)
    kw.setdefault("max_descriptor_bytes", 1 << 30)
    kw.setdefault("request_bytes", 1 << 30)
    n = len(local_slots)
    return build_requests(
        np.arange(n),
        np.asarray(local_slots) * S,
        np.asarray(slabs),
        np.asarray(remote_slots) * S,
        S,
        **kw,
    )


def test_merges_runs_contiguous_on_both_sides():
    (r,) = build([0, 1, 2, 7], [0, 0, 0, 0], [5, 6, 7, 8])
    assert r.length.tolist() == [30, 10]
    assert r.local_off.tolist() == [0, 70]
    assert r.remote_off.tolist() == [50, 80]
    assert r.key_idx.tolist() == [0, 1, 2, 3]


def test_breaks_at_slab_and_segment_and_cap():
    (r,) = build([0, 1, 2, 3], [0, 1, 1, 1], [0, 0, 1, 2])
    assert r.length.tolist() == [10, 30]
    (r,) = build([0, 1, 2, 3], [0] * 4, [0, 1, 2, 3], segment_bytes=2 * S)
    assert r.length.tolist() == [20, 20]
    (r,) = build([0, 1, 2, 3, 4], [0] * 5, [0, 1, 2, 3, 4], max_descriptor_bytes=2 * S)
    assert r.length.tolist() == [20, 20, 10]


def test_requests_split_by_size_and_cover_all_keys():
    reqs = build(list(range(0, 20, 2)), [0] * 10, list(range(10)), request_bytes=3 * S)
    assert [r.nbytes for r in reqs] == [30, 30, 30, 10]
    assert np.concatenate([r.key_idx for r in reqs]).tolist() == list(range(10))


def test_empty():
    assert build([], [], []) == []
