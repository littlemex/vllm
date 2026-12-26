# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bandwidth sweep of the remote memory tier's client, without an engine.

Runs the tier's own I/O thread and data plane against a running memory
server: stores then loads ``--keys`` chunks of ``--chunk-bytes`` per job, for
every combination of in-flight request count, descriptor size and request
size given, and prints one JSON line per combination.

    python -m vllm.v1.kv_offload.tiering.memsrv.bench \
        --endpoint tcp://<server ip>:17950 --chunk-bytes 436224 \
        --inflight 4,8,16,32 --descriptor-bytes 436224,2097152,8388608 \
        --request-bytes 8388608,33554432
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from vllm.v1.kv_offload.tiering.memsrv.client import ClientConfig, IoLoop, JobSpec
from vllm.v1.kv_offload.tiering.memsrv.dataplane import (
    NixlClientDataPlane,
    ShmClientDataPlane,
    preload_libcuda,
)


def _ints(value: str) -> list[int]:
    return [int(v) for v in value.split(",") if v]


def _run_jobs(io: IoLoop, specs: list[JobSpec]) -> tuple[float, int, int]:
    start = time.monotonic()
    for spec in specs:
        io.submit(spec)
    ok = 0
    nbytes = 0
    for _ in specs:
        out = io.results.get(timeout=600)
        ok += int(out.ok.sum())
        nbytes += out.transfer_bytes
    return time.monotonic() - start, ok, nbytes


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--endpoint", required=True)
    p.add_argument("--namespace", default=f"bench-{os.getpid()}")
    p.add_argument("--data-plane", choices=("nixl", "shm"), default="nixl")
    p.add_argument("--backend", default="LIBFABRIC")
    p.add_argument("--preload-libcuda")
    p.add_argument("--chunk-bytes", type=int, required=True)
    p.add_argument("--primary-chunks", type=int, default=8192)
    p.add_argument("--keys", type=int, default=256, help="chunks per job")
    p.add_argument("--jobs", type=int, default=16, help="jobs per measurement")
    p.add_argument("--inflight", type=_ints, default=[16])
    p.add_argument("--descriptor-bytes", type=_ints, default=[8 << 20])
    p.add_argument("--request-bytes", type=_ints, default=[32 << 20])
    p.add_argument(
        "--scatter",
        action="store_true",
        help="use non-contiguous primary chunks (no local merging)",
    )
    args = p.parse_args()

    primary = np.zeros((args.primary_chunks, args.chunk_bytes), dtype=np.uint8)
    primary[:] = (np.arange(args.chunk_bytes) % 251).astype(np.uint8)
    view = memoryview(primary)
    if args.data_plane == "nixl":
        preload_libcuda(args.preload_libcuda)
        dp = NixlClientDataPlane(
            view, agent_name=f"memsrv-bench-{os.getpid()}", backend=args.backend
        )
        segment = dp.segment_bytes
    else:
        dp = ShmClientDataPlane(view)
        segment = view.nbytes
    rng = np.random.default_rng(0)
    job_id = 0
    try:
        for inflight in args.inflight:
            for desc in args.descriptor_bytes:
                for req in args.request_bytes:
                    cfg = ClientConfig(
                        endpoint=args.endpoint,
                        namespace=f"{args.namespace}-{inflight}-{desc}-{req}",
                        slot_bytes=args.chunk_bytes,
                        max_inflight_requests=inflight,
                        request_bytes=req,
                        max_descriptor_bytes=desc,
                        lease_s=60.0,
                        rpc_timeout_s=30.0,
                    )
                    io = IoLoop(cfg, dp, segment_bytes=segment)
                    try:
                        specs = {}
                        for op in ("store", "load"):
                            specs[op] = []
                            for j in range(args.jobs):
                                job_id += 1
                                if args.scatter:
                                    chunks = rng.choice(
                                        args.primary_chunks, args.keys, replace=False
                                    )
                                else:
                                    base = (j * args.keys) % max(
                                        1, args.primary_chunks - args.keys
                                    )
                                    chunks = np.arange(base, base + args.keys)
                                keys = [
                                    f"{j}-{i}".encode() for i in range(args.keys)
                                ]
                                specs[op].append(
                                    JobSpec(job_id, op == "load", keys, chunks)
                                )
                        row = {
                            "inflight": inflight,
                            "descriptor_bytes": desc,
                            "request_bytes": req,
                            "chunk_bytes": args.chunk_bytes,
                            "keys_per_job": args.keys,
                            "jobs": args.jobs,
                            "scatter": args.scatter,
                        }
                        for op in ("store", "load"):
                            secs, ok, nbytes = _run_jobs(io, specs[op])
                            row[f"{op}_ok_keys"] = ok
                            row[f"{op}_gbps"] = round(nbytes * 8 / secs / 1e9, 2)
                            row[f"{op}_s"] = round(secs, 3)
                        print(json.dumps(row), flush=True)
                    finally:
                        io.stop()
    finally:
        dp.close()


if __name__ == "__main__":
    main()
