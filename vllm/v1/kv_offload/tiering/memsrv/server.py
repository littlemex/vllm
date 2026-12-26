# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Memory server of the remote memory tier.

Run on the memory node:

    python -m vllm.v1.kv_offload.tiering.memsrv.server \
        --bind-ip <private ip of this node> --port 17950 \
        --allow-ip <engine node ip> [--allow-ip <engine node ip> ...] \
        --capacity-gib 1024 --slab-gib 16

The control socket has no cryptographic authentication. It is bound to one
private address only (wildcard and public addresses are refused) and accepts
connections only from the listed peer addresses (exact addresses, no
ranges), enforced through ZMQ's ZAP handler. The data plane is reachable
only by a peer that holds the agent metadata handed out on this socket.
"""

from __future__ import annotations

import argparse
import ipaddress
import logging
import os
import signal
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import msgspec
import zmq
from zmq.auth.thread import ThreadAuthenticator

from vllm.v1.kv_offload.tiering.memsrv import protocol
from vllm.v1.kv_offload.tiering.memsrv.dataplane import (
    NixlServerMemory,
    ServerMemory,
    ShmServerMemory,
    preload_libcuda,
)
from vllm.v1.kv_offload.tiering.memsrv.index import IndexRefusal, MemoryIndex

logger = logging.getLogger("vllm.memsrv")

_ZAP_DOMAIN = b"memsrv"
# Most messages handled before the loop runs background work again.
_MESSAGES_PER_ROUND = 256
_TICK_S = 0.01


def check_bind_ip(value: str) -> str:
    """A single private (or loopback) address; never a wildcard."""
    try:
        addr = ipaddress.ip_address(value)
    except ValueError as exc:
        raise ValueError(f"--bind-ip must be one IP address, got {value!r}") from exc
    if getattr(addr, "ipv4_mapped", None) is not None:
        raise ValueError("--bind-ip must not be an IPv4-mapped IPv6 address")
    if addr.is_unspecified:
        raise ValueError("--bind-ip must not be a wildcard address")
    if not (addr.is_private or addr.is_loopback):
        raise ValueError(f"--bind-ip {value} is not a private address")
    return str(addr)


def check_allow_ips(values: Sequence[str]) -> list[str]:
    """Exact peer addresses; ranges and wildcards are refused."""
    if not values:
        raise ValueError("at least one --allow-ip is required")
    out = []
    for value in values:
        if "/" in value:
            raise ValueError(f"--allow-ip takes exact addresses, not ranges: {value}")
        try:
            addr = ipaddress.ip_address(value)
        except ValueError as exc:
            raise ValueError(f"--allow-ip {value!r} is not an IP address") from exc
        if (
            addr.is_unspecified
            or addr.is_multicast
            or getattr(addr, "ipv4_mapped", None) is not None
        ):
            raise ValueError(f"--allow-ip {value} is not a host address")
        out.append(str(addr))
    return out


@dataclass
class _Session:
    ns: str
    info: dict[str, Any]
    last_seen: float = field(default_factory=time.monotonic)


class MemoryServer:
    def __init__(
        self,
        *,
        bind_ip: str,
        port: int,
        allow_ips: Sequence[str],
        index: MemoryIndex,
        memory: ServerMemory,
        session_idle_s: float = 3600.0,
        stats_interval_s: float = 60.0,
        max_sessions: int = 1024,
    ) -> None:
        self.bind_ip = check_bind_ip(bind_ip)
        self.allow_ips = check_allow_ips(allow_ips)
        if not 0 <= port <= 65535:
            raise ValueError("bad port")
        self.index = index
        self.memory = memory
        self.epoch = int.from_bytes(os.urandom(8), "big") >> 1
        self._session_idle_s = session_idle_s
        self._stats_interval_s = stats_interval_s
        self._sessions: dict[bytes, _Session] = {}
        self._max_sessions = max_sessions
        self._stop = threading.Event()

        self._ctx = zmq.Context()
        self._auth = ThreadAuthenticator(self._ctx)
        self._auth.start()
        self._auth.allow(*self.allow_ips)
        self._sock = self._ctx.socket(zmq.ROUTER)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.setsockopt(zmq.MAXMSGSIZE, protocol.MAX_MESSAGE_BYTES)
        set_heartbeat(self._sock)
        # NULL mechanism plus a ZAP domain: every connection goes through the
        # authenticator's address allow list. Enforce the domain so that a
        # missing handler rejects connections instead of admitting them.
        if not hasattr(zmq, "ZAP_ENFORCE_DOMAIN"):
            raise RuntimeError("libzmq without ZAP_ENFORCE_DOMAIN; refusing to start")
        self._sock.setsockopt(zmq.ZAP_ENFORCE_DOMAIN, 1)
        self._sock.zap_domain = _ZAP_DOMAIN
        host = self.bind_ip
        if ipaddress.ip_address(host).version == 6:
            self._sock.setsockopt(zmq.IPV6, 1)
            host = f"[{host}]"
        if port == 0:
            self.port = self._sock.bind_to_random_port(f"tcp://{host}")
        else:
            self._sock.bind(f"tcp://{host}:{port}")
            self.port = port
        self.endpoint = f"tcp://{host}:{self.port}"
        logger.info(
            "memsrv listening on %s (allow %s), %d slabs x %d bytes, data plane %s",
            self.endpoint,
            ",".join(self.allow_ips),
            index.num_slabs,
            index.slab_bytes,
            memory.kind,
        )

    # ------------------------------------------------------------------

    def stop(self) -> None:
        self._stop.set()

    def serve_forever(self) -> None:
        poller = zmq.Poller()
        poller.register(self._sock, zmq.POLLIN)
        next_tick = 0.0
        next_stats = time.monotonic() + self._stats_interval_s
        try:
            while not self._stop.is_set():
                if not self._auth.is_alive():
                    logger.error("memsrv authenticator stopped; shutting down")
                    break
                poller.poll(timeout=int(_TICK_S * 1000))
                for _ in range(_MESSAGES_PER_ROUND):
                    try:
                        frames = self._sock.recv_multipart(zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    if len(frames) != 2:
                        continue
                    reply = self.handle(frames[0], frames[1])
                    try:
                        self._sock.send_multipart(
                            [frames[0], protocol.encode(reply)], zmq.NOBLOCK
                        )
                    except Exception as exc:
                        logger.warning("memsrv reply dropped: %r", exc)
                now = time.monotonic()
                if now >= next_tick:
                    self.index.tick()
                    self._reap_sessions(now)
                    next_tick = now + _TICK_S
                if self._stats_interval_s > 0 and now >= next_stats:
                    logger.info("memsrv stats %s", self.index.snapshot())
                    next_stats = now + self._stats_interval_s
        finally:
            self.close()

    def close(self) -> None:
        self._sock.close(linger=0)
        self._auth.stop()
        self._ctx.term()
        for session in self._sessions.values():
            self.memory.remove_client(session.info)
        self._sessions.clear()

    # ------------------------------------------------------------------

    def handle(self, routing_id: bytes, payload: bytes) -> dict[str, Any]:
        rid = None
        try:
            msg = protocol.decode(payload)
            rid = msg.get("rid")
            if not isinstance(rid, int) or isinstance(rid, bool) or rid >> 63:
                rid = None
                raise ValueError("bad rid")
            reply = self._dispatch(msg)
        except IndexRefusal as exc:
            reply = {"ok": False, "err": exc.code, "msg": str(exc)}
        except (
            msgspec.DecodeError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
        ) as exc:
            reply = {"ok": False, "err": protocol.ERR_BAD_REQUEST, "msg": repr(exc)}
        except Exception as exc:
            logger.exception("memsrv request failed")
            reply = {"ok": False, "err": protocol.ERR_INTERNAL, "msg": repr(exc)}
        reply["rid"] = rid
        return reply

    def _dispatch(self, msg: dict[str, Any]) -> dict[str, Any]:
        op = msg["op"]
        if op not in protocol.OPS:
            raise ValueError(f"unknown op {op!r}")
        if op == protocol.QUERY:
            return {"ok": True, "present": self.index.query(_ns(msg), _keys(msg))}
        if op == protocol.STATS:
            return {"ok": True, "stats": self.index.snapshot()}
        inc = msg["inc"]
        if not isinstance(inc, bytes) or not inc:
            raise ValueError("bad client incarnation")
        if op == protocol.HELLO:
            return self._hello(inc, msg)
        session = self._sessions.get(inc)
        if session is None or msg.get("epoch") != self.epoch:
            raise IndexRefusal(protocol.ERR_EPOCH, "no session for this epoch")
        session.last_seen = time.monotonic()
        if op == protocol.RESERVE:
            res, status, locs = self.index.reserve(
                inc, session.ns, _keys(msg), float(msg["lease_s"])
            )
            return {"ok": True, "res": res, "status": status, "loc": locs}
        if op == protocol.COMMIT:
            committed = self.index.commit(
                inc, _int(msg["res"]), _keys(msg), _keys(msg, "unsafe")
            )
            return {"ok": True, "committed": committed}
        if op == protocol.ACQUIRE:
            acq, locs = self.index.acquire(
                inc, session.ns, _keys(msg), float(msg["lease_s"])
            )
            return {"ok": True, "acq": acq, "loc": locs}
        assert op == protocol.RELEASE
        self.index.release(inc, _int(msg["acq"]))
        return {"ok": True}

    def _hello(self, inc: bytes, msg: dict[str, Any]) -> dict[str, Any]:
        ns = _ns(msg)
        slot_bytes = _int(msg["slot_bytes"])
        if msg.get("dp") != self.memory.kind:
            raise IndexRefusal(
                protocol.ERR_MISMATCH,
                f"server data plane is {self.memory.kind}, client uses {msg.get('dp')}",
            )
        info = msg.get("info") or {}
        if not isinstance(info, dict):
            raise ValueError("bad client info")
        if len(protocol.encode(info)) > protocol.MAX_CLIENT_INFO_BYTES:
            raise ValueError("client info too large")
        if inc not in self._sessions and len(self._sessions) >= self._max_sessions:
            raise IndexRefusal(protocol.ERR_QUOTA, "too many sessions")
        self.index.bind_namespace(ns, slot_bytes)
        old = self._sessions.get(inc)
        if old is not None and old.info != info:
            self.memory.remove_client(old.info)
        self.memory.add_client(info)
        self._sessions[inc] = _Session(ns=ns, info=info)
        return {
            "ok": True,
            "epoch": self.epoch,
            "dp": self.memory.kind,
            "info": self.memory.info(),
            "max_lease_s": self.index.max_lease_s,
            "quarantine_s": self.index.quarantine_s,
        }

    def _reap_sessions(self, now: float) -> None:
        idle = [
            inc
            for inc, s in self._sessions.items()
            if now - s.last_seen > self._session_idle_s
        ]
        for inc in idle:
            session = self._sessions.pop(inc)
            self.index.drop_client(inc)
            self.memory.remove_client(session.info)


def _ns(msg: dict[str, Any]) -> str:
    ns = msg["ns"]
    if not isinstance(ns, str) or not ns or len(ns) > 4096:
        raise ValueError("bad namespace")
    return ns


def _keys(msg: dict[str, Any], field: str = "keys") -> list[bytes]:
    keys = msg.get(field, []) if field != "keys" else msg["keys"]
    if not isinstance(keys, list) or len(keys) > protocol.MAX_KEYS_PER_MESSAGE:
        raise ValueError("bad key list")
    if not all(
        isinstance(k, bytes) and 0 < len(k) <= protocol.MAX_KEY_BYTES for k in keys
    ):
        raise ValueError("keys must be non-empty bytes of bounded length")
    return keys


def set_heartbeat(sock: zmq.Socket) -> None:
    """Detect half-open TCP connections so a peer can reconnect."""
    sock.setsockopt(zmq.HEARTBEAT_IVL, 2000)
    sock.setsockopt(zmq.HEARTBEAT_TIMEOUT, 10000)
    sock.setsockopt(zmq.HEARTBEAT_TTL, 10000)


def _int(value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError("expected an integer")
    return value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bind-ip", required=True, help="private address to bind")
    p.add_argument("--port", type=int, required=True)
    p.add_argument(
        "--allow-ip",
        action="append",
        required=True,
        help="peer address allowed to connect (repeat for each engine node)",
    )
    p.add_argument("--capacity-gib", type=float, required=True)
    p.add_argument("--slab-gib", type=float, default=16.0)
    p.add_argument("--data-plane", choices=("nixl", "shm"), default="nixl")
    p.add_argument("--backend", default="LIBFABRIC")
    p.add_argument("--hugepages", choices=("thp", "none"), default="thp")
    p.add_argument("--shm-dir", help="slab directory for --data-plane shm")
    p.add_argument(
        "--preload-libcuda",
        help="libcuda to load before NIXL on a host without a GPU driver",
    )
    p.add_argument("--max-lease-s", type=float, default=120.0)
    p.add_argument("--quarantine-s", type=float, default=600.0)
    p.add_argument("--high-watermark", type=float, default=0.9)
    p.add_argument("--low-watermark", type=float, default=0.8)
    p.add_argument("--evict-slice", type=int, default=256)
    p.add_argument("--max-reserved-gib-per-client", type=float, default=16.0)
    p.add_argument("--max-pinned-gib-per-client", type=float, default=64.0)
    p.add_argument("--min-slot-bytes", type=int, default=4096)
    p.add_argument("--max-namespaces", type=int, default=64)
    p.add_argument("--max-sessions", type=int, default=1024)
    p.add_argument("--session-idle-s", type=float, default=3600.0)
    p.add_argument("--stats-interval-s", type=float, default=60.0)
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    # Validate the network boundary before allocating anything.
    check_bind_ip(args.bind_ip)
    check_allow_ips(args.allow_ip)
    gib = 1 << 30
    slab_bytes = int(args.slab_gib * gib)
    num_slabs = int(args.capacity_gib * gib) // slab_bytes
    if num_slabs < 1:
        raise SystemExit("--capacity-gib must hold at least one slab")
    index = MemoryIndex(
        slab_bytes,
        num_slabs,
        max_lease_s=args.max_lease_s,
        quarantine_s=args.quarantine_s,
        high_watermark=args.high_watermark,
        low_watermark=args.low_watermark,
        evict_slice=args.evict_slice,
        max_reserved_bytes_per_client=int(args.max_reserved_gib_per_client * gib),
        max_pinned_bytes_per_client=int(args.max_pinned_gib_per_client * gib),
        max_namespaces=args.max_namespaces,
        min_slot_bytes=args.min_slot_bytes,
    )
    memory: ServerMemory
    if args.data_plane == "shm":
        if not args.shm_dir:
            raise SystemExit("--shm-dir is required with --data-plane shm")
        memory = ShmServerMemory(slab_bytes, num_slabs, shm_dir=args.shm_dir)
    else:
        preload_libcuda(args.preload_libcuda)
        memory = NixlServerMemory(
            slab_bytes,
            num_slabs,
            agent_name=f"memsrv-{os.getpid()}-{os.urandom(4).hex()}",
            backend=args.backend,
            hugepages=args.hugepages,
        )
    try:
        server = MemoryServer(
            bind_ip=args.bind_ip,
            port=args.port,
            allow_ips=args.allow_ip,
            index=index,
            memory=memory,
            session_idle_s=args.session_idle_s,
            stats_interval_s=args.stats_interval_s,
            max_sessions=args.max_sessions,
        )
    except BaseException:
        memory.close()
        raise
    signal.signal(signal.SIGTERM, lambda *_: server.stop())
    signal.signal(signal.SIGINT, lambda *_: server.stop())
    try:
        server.serve_forever()
    finally:
        memory.close()


if __name__ == "__main__":
    main()
