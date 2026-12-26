# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A real memory server process plus tier builders, for the memsrv tests."""

import socket
import subprocess
import sys
import threading
import time
import uuid
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import zmq

from tests.v1.kv_offload.conftest import make_offloading_config
from vllm.v1.kv_offload.base import (
    LookupResult,
    OffloadingKVEventsConfig,
    OffloadKey,
    ReqContext,
    ScheduleEndContext,
    make_offload_key,
)
from vllm.v1.kv_offload.tiering.base import ParentContext
from vllm.v1.kv_offload.tiering.manager import TieringTransferJob
from vllm.v1.kv_offload.tiering.memsrv import protocol
from vllm.v1.kv_offload.tiering.memsrv.manager import RemoteMemoryTierManager

CHUNK = 4096  # bytes per primary chunk
CTX = ReqContext(req_id="req")
SCHED_END = ScheduleEndContext(
    new_req_ids=[], preempted_req_ids=(), live_plan_req_ids=()
)


def key(n: int) -> OffloadKey:
    return make_offload_key(n.to_bytes(8, "big"), 0)


def spec(**kw) -> SimpleNamespace:
    return SimpleNamespace(
        config=make_offloading_config(**kw),
        async_init=False,
        blocks_per_chunk=1,
        kv_events_config=OffloadingKVEventsConfig(
            enable_kv_cache_events=False, self_describing_kv_events=False
        ),
    )


def free_port(host: str = "127.0.0.1") -> int:
    with socket.socket() as s:
        s.bind((host, 0))
        return s.getsockname()[1]


class ServerProc:
    def __init__(self, tmp_path, *, bind_ip="127.0.0.1", allow=("127.0.0.1",),
                 slab_bytes=16 * CHUNK, num_slabs=4, extra=(), port=None, data_plane=None):
        self.bind_ip = bind_ip
        self.port = port or free_port(bind_ip)
        self.endpoint = f"tcp://{bind_ip}:{self.port}"
        self.shm_dir = str(tmp_path / f"slabs-{self.port}-{uuid.uuid4().hex[:8]}")
        gib = 1 << 30
        args = [
            sys.executable, "-m", "vllm.v1.kv_offload.tiering.memsrv.server",
            "--bind-ip", bind_ip, "--port", str(self.port),
            "--capacity-gib", repr(slab_bytes * num_slabs / gib),
            "--slab-gib", repr(slab_bytes / gib),
            "--stats-interval-s", "0",
            *(data_plane or ["--data-plane", "shm", "--shm-dir", self.shm_dir]),
            *extra,
        ]
        for ip in allow:
            args += ["--allow-ip", ip]
        self.log = open(tmp_path / f"server-{self.port}-{uuid.uuid4().hex[:8]}.log", "w+")
        self.proc = subprocess.Popen(args, stdout=self.log, stderr=subprocess.STDOUT)

    def rpc(self, msg, timeout=20.0):
        ctx = zmq.Context.instance()
        sock = ctx.socket(zmq.DEALER)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(self.endpoint)
        try:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"server exited: {self.output()}")
                sock.send(protocol.encode({"rid": 1, **msg}))
                if sock.poll(500):
                    return protocol.decode(sock.recv())
            return None
        finally:
            sock.close(linger=0)

    def wait_ready(self):
        reply = self.rpc({"op": protocol.STATS})
        assert reply is not None and reply["ok"], self.output()
        return self

    def wait_listening(self, timeout=60.0):
        deadline = time.monotonic() + timeout
        while "memsrv listening" not in self.output():
            assert self.proc.poll() is None, self.output()
            assert time.monotonic() < deadline, self.output()
            time.sleep(0.2)
        return self

    def output(self):
        self.log.flush()
        self.log.seek(0)
        return self.log.read()

    def kill(self, sig=9):
        if self.proc.poll() is None:
            self.proc.send_signal(sig)
            self.proc.wait(timeout=20)

    def close(self):
        self.kill(15)
        self.log.close()


@pytest.fixture
def server(tmp_path):
    servers = []

    def start(ready=True, **kw):
        s = ServerProc(tmp_path, **kw)
        s = s.wait_ready() if ready else s.wait_listening()
        servers.append(s)
        return s

    yield start
    for s in servers:
        s.close()


def primary(num_chunks: int) -> tuple[torch.Tensor, memoryview]:
    t = torch.zeros((num_chunks, CHUNK), dtype=torch.uint8)
    return t, memoryview(t.numpy())


def make_tier(endpoint, view, *, lock=None, offloading_spec=None, **kw):
    kw.setdefault("data_plane", "shm")
    kw.setdefault("rpc_timeout_s", 2.0)
    kw.setdefault("query_timeout_s", 1.0)
    return RemoteMemoryTierManager(
        offloading_spec=offloading_spec or spec(),
        parent_ctx=ParentContext(lock or threading.Lock(), view),
        tier_type="RemoteMemoryTierManager",
        endpoint=endpoint,
        **kw,
    )


def store_job(job_id, keys, chunk_ids):
    return TieringTransferJob(
        job_id=job_id,
        req_context=CTX,
        keys=keys,
        is_promotion=False,
        chunk_ids=np.asarray(chunk_ids, dtype=np.int32),
    )


def load_job(job_id, keys, chunk_ids):
    def alloc(requested, positions, ctx):
        return list(requested), np.asarray(chunk_ids, dtype=np.int32)

    return TieringTransferJob(
        job_id=job_id,
        req_context=CTX,
        keys=keys,
        is_promotion=True,
        alloc_fn=alloc,
    )


def wait_results(tier, n, timeout=10.0):
    out = []
    deadline = time.monotonic() + timeout
    while len(out) < n and time.monotonic() < deadline:
        out.extend(tier.get_finished_jobs())
        time.sleep(0.005)
    assert len(out) == n, f"got {len(out)} of {n} results"
    return {r.job_id: r for r in out}


def lookup_all(tier, keys, ctx=CTX, timeout=5.0):
    deadline = time.monotonic() + timeout
    while True:
        res = [tier.lookup(k, ctx) for k in keys]
        if LookupResult.RETRY not in res or time.monotonic() > deadline:
            return res
        tier.on_schedule_end(SCHED_END)
        time.sleep(0.01)


def fill(t: torch.Tensor, rows, seed: int):
    for r in rows:
        t[r] = torch.arange(CHUNK, dtype=torch.int64).add(seed * 31 + r).remainder(251).to(torch.uint8)
