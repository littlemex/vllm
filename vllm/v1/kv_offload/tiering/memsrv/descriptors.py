# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Turn per-chunk (local, remote) slot pairs into transfer requests.

Neighbouring chunks are merged into one descriptor when they are contiguous
on both sides, in the same remote slab and the same local registration
segment, up to ``max_descriptor_bytes``. Descriptors are then grouped into
requests of about ``request_bytes`` each; a request succeeds or fails as a
whole.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Request:
    # Indices into the job's key list covered by this request.
    key_idx: np.ndarray
    local_off: np.ndarray
    slab: np.ndarray
    remote_off: np.ndarray
    length: np.ndarray

    @property
    def nbytes(self) -> int:
        return int(self.length.sum())


def build_requests(
    key_idx: np.ndarray,
    local_off: np.ndarray,
    slab: np.ndarray,
    remote_off: np.ndarray,
    slot_bytes: int,
    *,
    segment_bytes: int,
    max_descriptor_bytes: int,
    request_bytes: int,
) -> list[Request]:
    n = len(key_idx)
    if n == 0:
        return []
    local_off = np.asarray(local_off, dtype=np.int64)
    slab = np.asarray(slab, dtype=np.int64)
    remote_off = np.asarray(remote_off, dtype=np.int64)
    key_idx = np.asarray(key_idx, dtype=np.int64)
    per_desc = max(1, max_descriptor_bytes // slot_bytes)

    brk = np.ones(n, dtype=bool)
    if n > 1:
        brk[1:] = (
            (np.diff(local_off) != slot_bytes)
            | (np.diff(remote_off) != slot_bytes)
            | (np.diff(slab) != 0)
            | (np.diff(local_off // segment_bytes) != 0)
        )
    run_start = np.flatnonzero(brk)
    run_id = np.cumsum(brk) - 1
    pos = np.arange(n) - run_start[run_id]
    starts = np.flatnonzero(brk | (pos % per_desc == 0))
    counts = np.diff(np.append(starts, n))

    d_local = local_off[starts]
    d_slab = slab[starts]
    d_remote = remote_off[starts]
    d_len = counts * slot_bytes

    requests = []
    per_req = max(1, request_bytes // slot_bytes)
    d = 0
    num_desc = len(starts)
    while d < num_desc:
        first = d
        chunks = 0
        while d < num_desc and (d == first or chunks + counts[d] <= per_req):
            chunks += counts[d]
            d += 1
        k0 = starts[first]
        k1 = starts[d] if d < num_desc else n
        requests.append(
            Request(
                key_idx=key_idx[k0:k1],
                local_off=d_local[first:d],
                slab=d_slab[first:d],
                remote_off=d_remote[first:d],
                length=d_len[first:d],
            )
        )
    return requests
