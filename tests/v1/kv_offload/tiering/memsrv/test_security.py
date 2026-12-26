# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The memory server's network boundary: private bind, exact allow list."""

import subprocess
import sys

import pytest
import zmq

from vllm.v1.kv_offload.tiering.memsrv import protocol
from vllm.v1.kv_offload.tiering.memsrv.server import check_allow_ips, check_bind_ip


@pytest.mark.parametrize(
    "ip", ["0.0.0.0", "::", "", "8.8.8.8", "localhost", "10.0.0.0/8", "*"]
)
def test_bind_ip_rejects_wildcards_public_and_names(ip):
    with pytest.raises(ValueError):
        check_bind_ip(ip)


@pytest.mark.parametrize("ip", ["127.0.0.1", "10.20.30.40", "172.16.0.5", "fd00::1"])
def test_bind_ip_accepts_private(ip):
    assert check_bind_ip(ip)


@pytest.mark.parametrize(
    "ips", [[], ["10.0.0.0/8"], ["0.0.0.0"], ["10.1.1.1", "*"], ["224.0.0.1"]]
)
def test_allow_ips_need_exact_host_addresses(ips):
    with pytest.raises(ValueError):
        check_allow_ips(ips)


def test_cli_refuses_wildcard_bind_before_allocating():
    out = subprocess.run(
        [sys.executable, "-m", "vllm.v1.kv_offload.tiering.memsrv.server",
         "--bind-ip", "0.0.0.0", "--port", "1", "--allow-ip", "127.0.0.1",
         "--capacity-gib", "1024", "--data-plane", "shm", "--shm-dir", "/nonexistent"],
        capture_output=True, text=True, timeout=120,
    )
    assert out.returncode != 0
    assert "wildcard" in out.stderr


def _listening_addrs(port: int) -> list[str]:
    addrs = []
    for path in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            lines = open(path).read().splitlines()[1:]
        except FileNotFoundError:
            continue
        for line in lines:
            f = line.split()
            local, state = f[1], f[3]
            addr, p = local.rsplit(":", 1)
            if state == "0A" and int(p, 16) == port:
                addrs.append(addr)
    return addrs


def test_listener_is_on_the_bind_address_only(server):
    srv = server()
    addrs = _listening_addrs(srv.port)
    # 127.0.0.1 in /proc/net/tcp little-endian hex.
    assert addrs == ["0100007F"], addrs


def test_peer_outside_allow_list_gets_no_answer(server):
    srv = server(ready=False, allow=("127.0.0.2",))
    sock = zmq.Context.instance().socket(zmq.DEALER)
    sock.setsockopt(zmq.LINGER, 0)
    sock.connect(srv.endpoint)
    try:
        sock.send(protocol.encode({"op": protocol.STATS, "rid": 1}))
        assert sock.poll(1500) == 0
    finally:
        sock.close(linger=0)
    assert srv.proc.poll() is None


def test_malformed_messages_are_refused_and_server_survives(server):
    srv = server()
    sock = zmq.Context.instance().socket(zmq.DEALER)
    sock.setsockopt(zmq.LINGER, 0)
    sock.connect(srv.endpoint)
    try:
        for payload in [
            b"\xff\x00garbage",
            protocol.encode({"op": "NOPE", "rid": 1}),
            protocol.encode({"op": protocol.QUERY, "rid": 2, "ns": "x", "keys": [1]}),
            protocol.encode({"op": protocol.RESERVE, "rid": 3, "inc": b"i",
                             "epoch": 1, "keys": [], "lease_s": 1}),
        ]:
            sock.send(payload)
            assert sock.poll(5000)
            reply = protocol.decode(sock.recv())
            assert reply["ok"] is False
            assert reply["err"] in (protocol.ERR_BAD_REQUEST, protocol.ERR_EPOCH)
    finally:
        sock.close(linger=0)
    assert srv.rpc({"op": protocol.STATS})["ok"]
